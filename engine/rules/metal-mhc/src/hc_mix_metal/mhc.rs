//! Fused Metal 4-stream manifold Hyper-Connections (mHC) lowering.

use super::{DI_THREADS, LACKS, PORT, THREADS, base, is_bf16, m4_source, why};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::bf16_flag;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key, plan_target,
};

const WIDE_RMS_PROJ_ROWS: usize = 16;
const NAX_RMS_PROJ_ROWS: usize = 64;
const NAX_RMS_SMEM: usize = 2 * 32 * 72 * 2 + 32 * 4;

tessera_lower::knob_table! {
    kernel "metal_mhc" as MhcTune;
    nax_rms_rows = NAX_RMS_PROJ_ROWS, knob 1..=4096;
}

fn is_form(bf16: bool, f: &dyn Stored) -> bool {
    bf16_flag(f) == Some(bf16)
}

fn bit_form(mask: u32, bit: u32, f: &dyn Stored) -> bool {
    is_form(((mask >> bit) & 1) != 0, f)
}

fn swaps_tail(order: &[u32], rank: usize) -> bool {
    rank >= 2
        && order.len() == rank
        && order[rank - 2] as usize == rank - 1
        && order[rank - 1] as usize == rank - 2
        && order[..rank - 2]
            .iter()
            .enumerate()
            .all(|(i, &ax)| ax as usize == i)
}

fn peel_views(tree: &Tree, mut id: T, allow_expand: bool) -> T {
    while !tree.root(id) {
        match tree.node(id).term {
            Term::Op(Op::View(View::Reshape(_))) => id = tree.node(id).args[0],
            Term::Op(Op::View(View::Expand { .. })) if allow_expand => id = tree.node(id).args[0],
            _ => break,
        }
    }
    id
}

fn peel_last_slice(tree: &Tree, id: T, rows: usize, width: usize) -> (T, usize, usize) {
    if tree.root(id) {
        return (id, width, 0);
    }
    let n = tree.node(id);
    let Term::Op(Op::View(View::Slice {
        axis, ref start, ..
    })) = n.term
    else {
        return (id, width, 0);
    };
    let Some(off) = tree.eval(start).and_then(|v| usize::try_from(v).ok()) else {
        return (id, width, 0);
    };
    let parent = n.args[0];
    let ps = &tree.node(parent).shape;
    if n.shape.len() == ps.len()
        && axis as usize + 1 == ps.len()
        && n.shape[axis as usize] == width
        && let Some(&stride) = ps.last()
        && off.checked_add(width).is_some_and(|e| e <= stride)
        && tree.elements(parent) == rows * stride
        && u32::try_from(stride).is_ok()
        && u32::try_from(off).is_ok()
    {
        return (parent, stride, off);
    }
    (id, width, 0)
}

fn pack_bf16(tree: &Tree, inputs: &[T], out: T) -> Option<u32> {
    let mut mask = 0u32;
    for (idx, &t) in inputs.iter().enumerate() {
        if bf16_flag(tree.node(t).form)? {
            mask |= 1u32 << idx;
        }
    }
    if bf16_flag(writable(tree.node(out).form))? {
        mask |= 1u32 << inputs.len();
    }
    Some(mask)
}

#[derive(Clone, Copy, Debug)]
enum MhcOp {
    RmsProj {
        k: usize,
        eps: f32,
        nax: bool,
    },
    PreMix {
        dim: usize,
        stride: usize,
        off: usize,
        eps: f32,
    },
    Sinkhorn {
        iters: usize,
        stride: usize,
        off: usize,
        eps: f32,
    },
    PostMix {
        dim: usize,
        stride: usize,
        off: usize,
        scale: f32,
        sig: bool,
    },
    ScaleBias,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.name(),
    sizes = self.sizes(),
    work = self.work(),
    guess = self.guess(),
    order = Order::PerConfig,
    accepts = mhc_accepts,
    emits = mhc_emits,
    needs = self.needs(),
    source = self.source(),
    launches = mhc_launches,
    load = mhc_load,
    load_key = load_key((self.rows, self.key_tag(), self.mask, self.tune)),
)]
struct MetalMhc {
    rows: usize,
    op: MhcOp,
    mask: u32,
    tune: base::Tune,
}

impl MetalMhc {
    fn is_nax_rms(&self) -> bool {
        matches!(self.op, MhcOp::RmsProj { nax: true, .. })
    }

    fn is_wide_rms(&self) -> bool {
        matches!(self.op, MhcOp::RmsProj { nax: false, .. }) && self.rows > WIDE_RMS_PROJ_ROWS
    }

    fn name(&self) -> &'static str {
        match self.op {
            MhcOp::RmsProj { nax: true, .. } => "metal_mhc_rms_nax",
            MhcOp::RmsProj { .. } if self.rows > WIDE_RMS_PROJ_ROWS => "metal_mhc_rms_wide",
            MhcOp::RmsProj { .. } => "metal_mhc_rms_proj",
            MhcOp::PreMix { .. } => "metal_mhc_pre_mix",
            MhcOp::Sinkhorn { .. } => "metal_mhc_sinkhorn",
            MhcOp::PostMix { .. } => "metal_mhc_post_mix",
            MhcOp::ScaleBias => "metal_mhc_scale_bias",
        }
    }

    fn source(&self) -> Source {
        if self.is_nax_rms() {
            m4_source(self.tune, self.name())
        } else {
            PORT.source(self.tune, self.name())
        }
    }

    fn sizes(&self) -> [usize; 2] {
        match self.op {
            MhcOp::RmsProj { k, .. } => [self.rows, k],
            MhcOp::PreMix { dim, .. } | MhcOp::PostMix { dim, .. } => [self.rows, dim],
            MhcOp::Sinkhorn { iters, .. } => [self.rows, iters],
            MhcOp::ScaleBias => [self.rows, 24],
        }
    }

    fn work(&self) -> usize {
        match self.op {
            MhcOp::RmsProj { k, .. } => self.rows * 24 * k,
            MhcOp::PreMix { dim, .. } | MhcOp::PostMix { dim, .. } => self.rows * 4 * dim,
            MhcOp::Sinkhorn { iters, .. } => self.rows * 16 * iters,
            MhcOp::ScaleBias => self.rows * 48,
        }
    }

    fn guess(&self) -> f64 {
        match self.op {
            MhcOp::RmsProj { .. } | MhcOp::PreMix { .. } => GUESS * 0.05,
            _ => GUESS * 0.1,
        }
    }

    fn needs(&self) -> Needs {
        match self.op {
            MhcOp::RmsProj { nax: true, .. } => Needs {
                msl_bfloat: true,
                tensor_ops: true,
                ..Needs::metal(THREADS, NAX_RMS_SMEM)
            },
            MhcOp::RmsProj { .. } if self.is_wide_rms() => Needs::metal(THREADS, 0),
            MhcOp::RmsProj { .. } => Needs::metal(DI_THREADS, 64),
            MhcOp::PreMix { .. } => Needs::metal(DI_THREADS, 16),
            MhcOp::PostMix { .. } => Needs::metal(DI_THREADS, 80),
            MhcOp::Sinkhorn { .. } => Needs::metal(THREADS, 0),
            MhcOp::ScaleBias => Needs::metal(DI_THREADS, 0),
        }
    }

    fn key_tag(&self) -> (u8, usize, usize, usize) {
        match self.op {
            MhcOp::RmsProj { k, nax, .. } => (u8::from(nax) * 6, k, 0, 0),
            MhcOp::PreMix {
                dim, stride, off, ..
            } => (1, dim, stride, off),
            MhcOp::Sinkhorn {
                iters, stride, off, ..
            } => (2, iters, stride, off),
            MhcOp::PostMix {
                dim,
                stride,
                off,
                sig,
                ..
            } => (3 + u8::from(sig), dim, stride, off),
            MhcOp::ScaleBias => (5, 24, 0, 0),
        }
    }
}

fn mhc_accepts(k: &MetalMhc, i: usize, f: &dyn Stored) -> bool {
    match k.op {
        MhcOp::RmsProj { .. } => match i {
            0 => bit_form(k.mask, 0, f),
            1 => is_bf16(f),
            2 => bit_form(k.mask, 1, f),
            3 => bit_form(k.mask, 2, f),
            _ => false,
        },
        MhcOp::PreMix { .. } => i < 2 && bit_form(k.mask, i as u32, f),
        MhcOp::Sinkhorn { .. } => i == 0 && bit_form(k.mask, 0, f),
        MhcOp::PostMix { .. } => i < 4 && bit_form(k.mask, i as u32, f),
        MhcOp::ScaleBias => i < 3 && bit_form(k.mask, i as u32, f),
    }
}

fn mhc_emits(k: &MetalMhc, f: &dyn Stored) -> bool {
    let bit = match k.op {
        MhcOp::RmsProj { .. } | MhcOp::ScaleBias => 3,
        MhcOp::PreMix { .. } => 2,
        MhcOp::Sinkhorn { .. } => 1,
        MhcOp::PostMix { .. } => 4,
    };
    bit_form(k.mask, bit, f)
}

fn mhc_load(k: &MetalMhc, _: usize) -> Option<Load> {
    let b = |bit: u32| if ((k.mask >> bit) & 1) != 0 { 2.0 } else { 4.0 };
    Some(match k.op {
        MhcOp::RmsProj {
            k: depth,
            nax: true,
            ..
        } => {
            let mut load = Load {
                threads: k.rows.div_ceil(32) * THREADS,
                group: THREADS,
                trips: depth.div_ceil(64) as f64,
                reads: vec![(k.rows * depth) as f64 * b(0), (2 * 24 * depth) as f64],
                written: (k.rows * 24) as f64 * b(3),
                flight: 512.0,
                group_bytes: NAX_RMS_SMEM as f64,
                ..Load::default()
            };
            load.trip.tensor_flops = (2 * 32 * 24 * 64 / THREADS) as f64;
            load
        }
        MhcOp::RmsProj { k: depth, .. } if k.is_wide_rms() => Load {
            threads: 2 * k.rows * THREADS,
            group: THREADS,
            trips: depth.div_ceil(256) as f64,
            reads: vec![(k.rows * depth) as f64 * b(0), (2 * 24 * depth) as f64],
            written: (k.rows * 24) as f64 * b(3),
            flight: 256.0,
            ..Load::default()
        },
        MhcOp::RmsProj { k: depth, .. } => Load {
            threads: 24 * k.rows * DI_THREADS,
            group: DI_THREADS,
            trips: depth.div_ceil(DI_THREADS * 8) as f64,
            reads: vec![(k.rows * depth) as f64 * b(0), (2 * 24 * depth) as f64],
            written: (k.rows * 24) as f64 * b(3),
            flight: 512.0,
            group_bytes: 64.0,
            ..Load::default()
        },
        MhcOp::PreMix { dim, .. } => Load {
            threads: k.rows * DI_THREADS,
            group: DI_THREADS,
            trips: (dim / 4).div_ceil(DI_THREADS).max(1) as f64,
            trip: Ops {
                loads: 4.0,
                stores: 1.0,
                float: 7.0,
                width: 16.0,
                ..Ops::default()
            },
            reads: vec![(k.rows * 4 * dim) as f64 * b(0)],
            written: (k.rows * dim) as f64 * b(2),
            flight: 512.0,
            ..Load::default()
        },
        MhcOp::Sinkhorn { iters, .. } => {
            let elems = (k.rows * 16) as f64;
            Load {
                threads: k.rows.div_ceil(8) * THREADS,
                group: THREADS,
                trips: iters as f64,
                trip: Ops {
                    float: 8.0,
                    special: 2.0,
                    ..Ops::default()
                },
                reads: vec![elems * b(0)],
                written: elems * b(1),
                flight: 16.0,
                ..Load::default()
            }
        }
        MhcOp::PostMix { dim, .. } => Load {
            threads: k.rows * DI_THREADS,
            group: DI_THREADS,
            trips: (dim / 4).div_ceil(DI_THREADS).max(1) as f64,
            trip: Ops {
                loads: 5.0,
                stores: 4.0,
                float: 28.0,
                width: 16.0,
                ..Ops::default()
            },
            reads: vec![(k.rows * 4 * dim) as f64 * b(0) + (k.rows * dim) as f64 * b(1)],
            written: (k.rows * 4 * dim) as f64 * b(4),
            flight: 512.0,
            ..Load::default()
        },
        MhcOp::ScaleBias => {
            let total = (k.rows * 24).max(1);
            let bytes = (total * 2) as f64;
            Load {
                threads: total.div_ceil(DI_THREADS) * DI_THREADS,
                group: DI_THREADS,
                trips: 1.0,
                trip: Ops {
                    float: 2.0,
                    ..Ops::default()
                },
                reads: vec![bytes],
                written: bytes,
                flight: 8.0,
                ..Load::default()
            }
        }
    })
}

fn mhc_launches(k: &MetalMhc, step: &Step) -> Vec<Launch> {
    let (args, shape) = match k.op {
        MhcOp::RmsProj { k: depth, eps, nax } => (
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.out(),
                Arg::count(k.rows),
                Arg::count(depth),
                Arg::value(&eps),
                Arg::count(k.mask as usize),
            ],
            if nax {
                Shape::Grid {
                    across: 1,
                    down: k.rows.div_ceil(32).max(1),
                    threads: THREADS,
                }
            } else if k.is_wide_rms() {
                Shape::Grid {
                    across: 2,
                    down: k.rows,
                    threads: THREADS,
                }
            } else {
                Shape::Grid {
                    across: 24,
                    down: k.rows,
                    threads: DI_THREADS,
                }
            },
        ),
        MhcOp::PreMix {
            dim,
            stride,
            off,
            eps,
        } => (
            vec![
                step.read(0),
                step.read(1),
                step.out(),
                Arg::count(k.rows),
                Arg::count(dim),
                Arg::count(stride),
                Arg::count(off),
                Arg::value(&eps),
                Arg::count(k.mask as usize),
            ],
            Shape::Grid {
                across: 1,
                down: k.rows.max(1),
                threads: DI_THREADS,
            },
        ),
        MhcOp::Sinkhorn {
            iters,
            stride,
            off,
            eps,
        } => (
            vec![
                step.read(0),
                step.out(),
                Arg::count(k.rows),
                Arg::count(iters),
                Arg::value(&eps),
                Arg::count((k.mask & 1) as usize),
                Arg::count(((k.mask >> 1) & 1) as usize),
                Arg::count(stride),
                Arg::count(off),
            ],
            Shape::Grid {
                across: k.rows.div_ceil(8).max(1),
                down: 1,
                threads: THREADS,
            },
        ),
        MhcOp::PostMix {
            dim,
            stride,
            off,
            scale,
            sig,
        } => (
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.out(),
                Arg::count(k.rows),
                Arg::count(dim),
                Arg::count(k.mask as usize),
                Arg::count(stride),
                Arg::count(off),
                Arg::value(&scale),
                Arg::count(usize::from(sig)),
            ],
            Shape::Grid {
                across: 1,
                down: k.rows.max(1),
                threads: DI_THREADS,
            },
        ),
        MhcOp::ScaleBias => (
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.out(),
                Arg::count(k.rows),
                Arg::count(k.mask as usize),
            ],
            Shape::Grid {
                across: (k.rows * 24).max(1).div_ceil(DI_THREADS),
                down: 1,
                threads: DI_THREADS,
            },
        ),
    };
    vec![Launch { args, shape }]
}

fn propose_pre_mix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let Term::Op(Op::Mix(axis)) = end.term else {
        return None;
    };
    let [hyper_id, w_id] = end.args[..] else {
        return None;
    };
    let hs = &tree.node(hyper_id).shape;
    let rank = hs.len();
    if rank < 2 || axis as usize != rank - 2 || hs[rank - 2] != 4 {
        return None;
    }
    let dim = hs[rank - 1];
    if dim == 0 || !dim.is_multiple_of(4) {
        return None;
    }
    let rows: usize = hs[..rank - 2].iter().product();
    if rows == 0
        || tree.elements(hyper_id) != rows * 4 * dim
        || tree.elements(at) != rows * dim
        || tree.elements(w_id) != rows * 4
    {
        return None;
    }
    let (sig_id, eps) = if !tree.root(w_id)
        && let Term::Stage(Stage::Shift(e)) = tree.node(w_id).term
    {
        (tree.node(w_id).args[0], e)
    } else {
        (w_id, 0.0)
    };
    if tree.root(sig_id) || tree.node(sig_id).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let (src, stride, off) = peel_last_slice(tree, tree.node(sig_id).args[0], rows, 4);
    let mask = pack_bf16(tree, &[hyper_id, src], at)?;
    let k = MetalMhc {
        rows,
        op: MhcOp::PreMix {
            dim,
            stride,
            off,
            eps,
        },
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(k, [hyper_id, src], rows * dim)])
}

fn propose_sinkhorn(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::UnitSum) || rank < 2 || end.shape[rank - 2..] != [4, 4] {
        return None;
    }
    let (mut cur, mut steps) = (at, 0usize);
    while tree.node(cur).term == Term::Stage(Stage::UnitSum) {
        if cur != at && tree.root(cur) {
            return None;
        }
        let perm_id = tree.node(cur).args[0];
        let perm = tree.node(perm_id);
        let Term::Op(Op::View(View::Permute(ref order))) = perm.term else {
            return None;
        };
        if tree.root(perm_id) || !swaps_tail(order, rank) {
            return None;
        }
        cur = perm.args[0];
        steps += 1;
    }
    if steps == 0 || steps.is_multiple_of(2) || tree.root(cur) {
        return None;
    }
    let Term::Stage(Stage::Shift(eps)) = tree.node(cur).term else {
        return None;
    };
    let sm = tree.node(cur).args[0];
    if tree.root(sm) || tree.node(sm).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    let rows: usize = end.shape[..rank - 2].iter().product();
    let raw = peel_views(tree, tree.node(sm).args[0], false);
    let (src, stride, off) = peel_last_slice(tree, raw, rows, 16);
    let mask = pack_bf16(tree, &[src], at)?;
    let k = MetalMhc {
        rows,
        op: MhcOp::Sinkhorn {
            iters: steps.div_ceil(2),
            stride,
            off,
            eps,
        },
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(k, [src], rows * 16)])
}

fn expand_along(tree: &Tree, id: T, axis_want: usize) -> Option<T> {
    let n = (!tree.root(id)).then(|| tree.node(id))?;
    match n.term {
        Term::Op(Op::View(View::Expand { axis, .. })) if axis as usize == axis_want => {
            Some(peel_views(tree, n.args[0], false))
        }
        _ => None,
    }
}

fn peel_post_gate(tree: &Tree, post: T, rows: usize) -> (T, usize, usize, f32, bool) {
    let (sig_id, sc) = if !tree.root(post)
        && let Term::Stage(Stage::Scale(s)) = tree.node(post).term
    {
        (tree.node(post).args[0], s)
    } else {
        (post, 1.0)
    };
    if !tree.root(sig_id) && tree.node(sig_id).term == Term::Stage(Stage::Act(Act::Sigmoid)) {
        let (src, stride, off) = peel_last_slice(tree, tree.node(sig_id).args[0], rows, 4);
        return (src, stride, off, sc, true);
    }
    let (src, stride, off) = peel_last_slice(tree, post, rows, 4);
    (src, stride, off, 1.0, false)
}

fn propose_post_mix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 2] != 4 {
        return None;
    }
    let dim = end.shape[rank - 1];
    if dim == 0 || !dim.is_multiple_of(4) {
        return None;
    }
    let rows: usize = end.shape[..rank - 2].iter().product();
    let [a, b] = end.args[..] else { return None };
    let (hyper, comb_t, y, post) = [(a, b), (b, a)].into_iter().find_map(|(m_id, s_id)| {
        let mn = (!tree.root(m_id)).then(|| tree.node(m_id))?;
        let sn = (!tree.root(s_id)).then(|| tree.node(s_id))?;
        if mn.term != Term::Op(Op::Matmul) || sn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [comb_t, h_id] = mn.args[..] else {
            return None;
        };
        let cs = &tree.node(comb_t).shape;
        if cs.len() != rank || cs[rank - 2..] != [4, 4] || tree.elements(comb_t) != rows * 16 {
            return None;
        }
        let hn = (!tree.root(h_id)).then(|| tree.node(h_id))?;
        let Term::Op(Op::View(View::Permute(ref order))) = hn.term else {
            return None;
        };
        if !swaps_tail(order, rank) {
            return None;
        }
        let hyper = hn.args[0];
        let hs = &tree.node(hyper).shape;
        if hs.len() != rank || hs[rank - 2..] != [4, dim] || tree.elements(hyper) != rows * 4 * dim
        {
            return None;
        }
        let [sa, sb] = sn.args[..] else { return None };
        let (y, post) = [(sa, sb), (sb, sa)].into_iter().find_map(|(yc, pc)| {
            let y = expand_along(tree, yc, rank - 2)?;
            let p = expand_along(tree, pc, rank - 1)?;
            (tree.elements(y) == rows * dim && tree.elements(p) == rows * 4).then_some((y, p))
        })?;
        Some((hyper, comb_t, y, post))
    })?;
    let (post_src, stride, off, scale, sig) = peel_post_gate(tree, post, rows);
    let mask = pack_bf16(tree, &[hyper, y, post_src, comb_t], at)?;
    let k = MetalMhc {
        rows,
        op: MhcOp::PostMix {
            dim,
            stride,
            off,
            scale,
            sig,
        },
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(
        k,
        [hyper, y, post_src, comb_t],
        rows * 4 * dim,
    )])
}

fn slice_expanded_scale(tree: &Tree, id: T, want_idx: u64, want_len: usize) -> Option<T> {
    let exp = tree.node(id);
    if !matches!(exp.term, Term::Op(Op::View(View::Expand { axis: 0, .. })))
        || exp.shape != [want_len]
    {
        return None;
    }
    let sl = tree.node(exp.args[0]);
    let Term::Op(Op::View(View::Slice {
        axis: 0, ref start, ..
    })) = sl.term
    else {
        return None;
    };
    let sc = sl.args[0];
    if tree.eval(start) != Some(want_idx) || sl.shape != [1] || tree.node(sc).shape != [3] {
        return None;
    }
    let root = match tree.node(sc).term {
        Term::Stage(Stage::Scale(v)) if (v - 1.0).abs() < 1e-6 => tree.node(sc).args[0],
        _ => sc,
    };
    (tree.node(root).shape == [3]).then_some(root)
}

fn try_rms_proj(tree: &Tree, at: T, proj: T, scale: T, base: T, rows: usize) -> Option<Vec<Draft>> {
    if rows == 0 || u32::try_from(rows).is_err() || tree.root(proj) {
        return None;
    }
    let mm = tree.node(proj);
    if mm.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [rms_id, w_id] = mm.args[..] else {
        return None;
    };
    if !tree.leaf(w_id) || !is_bf16(tree.node(w_id).form) {
        return None;
    }
    let [24, depth] = tree.node(w_id).shape[..] else {
        return None;
    };
    if depth == 0 || !depth.is_multiple_of(8) || u32::try_from(depth).is_err() || tree.root(rms_id)
    {
        return None;
    }
    let Term::Stage(Stage::Rms { eps }) = tree.node(rms_id).term else {
        return None;
    };
    let x_id = peel_views(tree, tree.node(rms_id).args[0], false);
    if tree.elements(x_id) != rows * depth {
        return None;
    }
    let mask = pack_bf16(tree, &[x_id, scale, base], at)?;
    let target = plan_target(tree, rows);
    let nax = rows >= MhcTune::at(&tree.knobs, target).nax_rms_rows()
        && depth.is_multiple_of(64)
        && i32::try_from(depth.saturating_mul(24)).is_ok()
        && tree.tensor_ops
        && tree.msl_bfloat;
    let kernel = MetalMhc {
        rows,
        op: MhcOp::RmsProj { k: depth, eps, nax },
        mask,
        tune: PORT.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(
        kernel,
        [x_id, w_id, scale, base],
        rows * 24,
    )])
}

fn propose_scale_bias(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 1] != 24 {
        return None;
    }
    let rows: usize = end.shape[..rank - 1].iter().product();
    let [a, b] = end.args[..] else { return None };
    let (proj, scale, base) = [(a, b), (b, a)].into_iter().find_map(|(mul_id, bias_id)| {
        let base = peel_views(tree, bias_id, true);
        let mn = tree.node(mul_id);
        if tree.node(base).shape != [24] || mn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [ma, mb] = mn.args[..] else { return None };
        let (proj, scale) = [(ma, mb), (mb, ma)].into_iter().find_map(|(p_id, s_id)| {
            let n2 = tree.node(peel_views(tree, s_id, true));
            if !matches!(n2.term, Term::Op(Op::View(View::Concat))) || n2.shape != [24] {
                return None;
            }
            let n1 = tree.node(n2.args[0]);
            if !matches!(n1.term, Term::Op(Op::View(View::Concat))) || n1.shape != [8] {
                return None;
            }
            let s0 = slice_expanded_scale(tree, n1.args[0], 0, 4)?;
            let s1 = slice_expanded_scale(tree, n1.args[1], 1, 4)?;
            let s2 = slice_expanded_scale(tree, n2.args[1], 2, 16)?;
            (s0 == s1 && s1 == s2 && tree.elements(p_id) == rows * 24).then_some((p_id, s0))
        })?;
        Some((proj, scale, base))
    })?;
    if let Some(fused) = try_rms_proj(tree, at, proj, scale, base, rows) {
        return Some(fused);
    }
    let mask = pack_bf16(tree, &[proj, scale, base], at)?;
    let k = MetalMhc {
        rows,
        op: MhcOp::ScaleBias,
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(k, [proj, scale, base], rows * 24)])
}

fn propose_mhc(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_pre_mix(tree, at)
        .or_else(|| propose_sinkhorn(tree, at))
        .or_else(|| propose_post_mix(tree, at))
        .or_else(|| propose_scale_bias(tree, at))
}

tessera_lower::rule!("metal_mhc", propose_mhc, why = why, lacks = LACKS);
