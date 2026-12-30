//! Fused Metal rule for partial-RoPE tails.

use tessera_composites::rope_tail::{RopeTailCore, RopeTailMatch, match_rope_tail};
use tessera_graph::{Order, Stage};
use tessera_lower::form::{Load as Stored, bf16_flag};
use tessera_lower::module::{Module, included_text};
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term,
    Tree, load_key, plan_target,
};

const THREADS: usize = 256;
const RMS_THREADS: usize = 128;
const LACKS: &[Backend] = Backend::Metal.others();

tessera_lower::knob_table! {
    kernel "metal_rope_tail" as RopeTailTune;
    rms_fuse = 1, knob 0..=1;
}

static ROPE_TAIL_MODULE: Module = Module {
    krate: "metal-ds41",
    file: "rope_tail_metal.metal",
    rule: "metal_rope_tail",
    raw: include_str!("rope_tail_metal.metal"),
    flat: included_text,
    needs: Needs::NONE,
    defines: &[],
    entries: [&[], &[]],
};

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_rope_tail_inplace",
    sizes = self.0.sizes(),
    work = self.0.work(false),
    accepts = MetalRopeTailInPlace::accepts,
    emits = MetalRopeTailInPlace::emits,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = Source::metal(ROPE_TAIL_MODULE.text(), "rope_tail_inplace"),
    launches = MetalRopeTailInPlace::launches,
    load = MetalRopeTailInPlace::load,
    load_key = load_key(self.0.key()),
    overwrites,
    unproven,
)]
struct MetalRopeTailInPlace(RopeTailCore);

impl MetalRopeTailInPlace {
    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        self.0.accepts(input, form)
    }
    fn emits(&self, form: &dyn Stored) -> bool {
        bf16_flag(form) == Some(self.0.x_bf16)
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        self.0.grid_launch(step, None, THREADS)
    }
    fn load(&self, _: usize) -> Option<Load> {
        Some(self.0.load(None, THREADS))
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_rope_tail_copy",
    sizes = self.core.sizes(),
    work = self.core.work(true),
    accepts = MetalRopeTailCopy::accepts,
    emits = MetalRopeTailCopy::emits,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = Source::metal(ROPE_TAIL_MODULE.text(), "rope_tail_copy"),
    launches = MetalRopeTailCopy::launches,
    load = MetalRopeTailCopy::load,
    load_key = load_key((self.core.key(), self.out_bf16)),
    unproven,
)]
struct MetalRopeTailCopy {
    core: RopeTailCore,
    out_bf16: bool,
}

impl MetalRopeTailCopy {
    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        self.core.accepts(input, form)
    }
    fn emits(&self, form: &dyn Stored) -> bool {
        bf16_flag(form) == Some(self.out_bf16)
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        self.core.grid_launch(step, Some(self.out_bf16), THREADS)
    }
    fn load(&self, _: usize) -> Option<Load> {
        Some(self.core.load(Some(self.out_bf16), THREADS))
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_rms_rope_tail",
    sizes = self.core.sizes(),
    work = self.core.work(true),
    accepts = MetalRmsRopeTail::accepts,
    emits = MetalRmsRopeTail::emits,
    needs = Needs::metal(RMS_THREADS, 16),
    order = Order::PerConfig,
    source = Source::metal(ROPE_TAIL_MODULE.text(), "rms_rope_tail"),
    launches = MetalRmsRopeTail::launches,
    load = MetalRmsRopeTail::load,
    load_key = load_key((self.core.key(), self.eps_bits, self.flags)),
    unproven,
)]
struct MetalRmsRopeTail {
    core: RopeTailCore,
    eps_bits: u32,
    flags: u32,
}

impl MetalRmsRopeTail {
    fn flag(&self, bit: u32) -> bool {
        ((self.flags >> bit) & 1) != 0
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        let bit = match input {
            0..=3 => input as u32,
            _ => return false,
        };
        bf16_flag(form) == Some(self.flag(bit))
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        bf16_flag(form) == Some(self.flag(5))
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let sign = if self.core.inv { 1.0f32 } else { -1.0f32 };
        let eps = f32::from_bits(self.eps_bits);
        let args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            Arg::size(self.core.rows),
            Arg::count(self.core.heads),
            Arg::count(self.core.nope),
            Arg::count(self.core.half),
            Arg::count(self.core.cos_off),
            Arg::value(&sign),
            Arg::value(&eps),
            Arg::count(self.flags as usize),
        ];
        vec![Launch {
            args,
            shape: Shape::grid(
                ((self.core.rows.most() * self.core.heads).max(1), 1),
                RMS_THREADS,
            ),
        }]
    }

    fn load(&self, _: usize) -> Option<Load> {
        let rows = self.core.rows.most().max(1);
        let dim = self.core.nope + self.core.half * 2;
        let elems = rows * self.core.heads * dim;
        let cs = rows * self.core.half;
        let wb = |bit| if self.flag(bit) { 2 } else { 4 };
        Some(Load {
            threads: rows * self.core.heads * RMS_THREADS,
            group: RMS_THREADS,
            group_bytes: 16.0,
            trips: (dim / 2).div_ceil(RMS_THREADS) as f64,
            trip: Ops::default(),
            reads: vec![
                (elems * wb(0)) as f64,
                (dim * wb(1)) as f64,
                (cs * wb(2)) as f64,
                (cs * wb(3)) as f64,
            ],
            written: (elems * wb(5)) as f64,
            flight: RMS_THREADS as f64,
        })
    }
}

fn match_rms_source(tree: &Tree, t: T) -> Option<(T, T, f32)> {
    let n = tree.node(t);
    match n.term {
        Term::Stage(Stage::RmsNorm { eps }) => {
            let [src, w] = n.args[..] else { return None };
            Some((src, w, eps))
        }
        Term::Stage(Stage::Mul) if n.args.len() == 2 => {
            [(n.args[0], n.args[1]), (n.args[1], n.args[0])]
                .into_iter()
                .find_map(|(r, w)| {
                    if tree.root(r) {
                        return None;
                    }
                    let rn = tree.node(r);
                    let Term::Stage(Stage::Rms { eps }) = rn.term else {
                        return None;
                    };
                    Some((*rn.args.first()?, w, eps))
                })
        }
        _ => None,
    }
}

fn try_rms_fuse(
    tree: &Tree,
    m: &RopeTailMatch,
    core: RopeTailCore,
    out_elems: usize,
) -> Option<Draft> {
    if !m.base_unshared || tree.leaf(m.x_t) {
        return None;
    }
    let (src, w, eps) = match_rms_source(tree, m.x_t)?;
    let dim = m.nope + m.half * 2;
    if !eps.is_finite()
        || eps < 0.0
        || tree.node(src).shape.last() != Some(&dim)
        || tree.elements(src) != out_elems
        || tree.node(w).shape.last() != Some(&dim)
        || tree.elements(w) != dim
    {
        return None;
    }
    let x_bf16 = bf16_flag(tree.node(src).form)?;
    let w_bf16 = bf16_flag(tree.node(w).form)?;
    let flags = u32::from(x_bf16)
        | (u32::from(w_bf16) << 1)
        | (u32::from(m.c_bf16) << 2)
        | (u32::from(m.s_bf16) << 3)
        | (u32::from(m.x_bf16) << 4)
        | (u32::from(m.out_bf16) << 5);
    let kernel = MetalRmsRopeTail {
        core: RopeTailCore { x_bf16, ..core },
        eps_bits: eps.to_bits(),
        flags,
    };
    Some(Draft::new(
        kernel,
        [
            Read::Node(src),
            Read::Node(w),
            Read::Node(m.cos),
            Read::Node(m.sin),
        ],
        out_elems,
    ))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_rope_tail(tree, at)?;
    let out_elems = m.rows.most() * m.heads * (m.nope + m.half * 2);
    let core = RopeTailCore {
        rows: m.rows,
        heads: m.heads,
        nope: m.nope,
        half: m.half,
        cos_off: m.cos_off,
        inv: m.inv,
        x_bf16: m.x_bf16,
        c_bf16: m.c_bf16,
        s_bf16: m.s_bf16,
    };
    let rms_fuse = RopeTailTune::at(&tree.knobs, plan_target(tree, m.rows.most())).rms_fuse() != 0;
    if rms_fuse && let Some(draft) = try_rms_fuse(tree, &m, core, out_elems) {
        return Some(vec![draft]);
    }
    let draft = m.into_draft(tree, MetalRopeTailInPlace, |core, out_bf16| {
        MetalRopeTailCopy { core, out_bf16 }
    });
    Some(vec![draft])
}

tessera_lower::rule!("metal_rope_tail", propose, lacks = LACKS);
