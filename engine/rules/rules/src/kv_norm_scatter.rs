//! Fused per-head norm, optional RoPE, and kept KV cache scatter.

use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, Order, Pairs, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

const WIDE: u32 = 4;
const ROPE_NONE: u32 = 0;
const ROPE_ADJ: u32 = 1;
const ROPE_HALF: u32 = 2;

tessera_lower::knob_table! {
    kernel "kv_norm_scatter";
    vec = WIDE as usize, knob 1..=4;
}

/// Normalizes each head row, applies optional RoPE, writes cache.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn kv_norm_scatter<const WIDE: u32, const CACHED: bool>(
    #[form(x_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    head_rows: u32,
    heads: u32,
    head_width: u32,
    total_width: u32,
    turned: u32,
    threshold: f32,
    eps: f32,
    step_ln: f32,
    #[build] lanes: u32,
    #[build] is_clip: bool,
    #[build] weighted: bool,
    #[build] rope_mode: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let hr = gid() / lanes;
    if hr >= head_rows {
        return;
    }
    let tok = hr / heads;
    let h = hr % heads;
    let pos_u = positions[tok as u64];
    let in_at = hr as u64 * head_width as u64;
    let out_at = kept_row(slots[tok as u64], pos_u) as u64 * total_width as u64
        + h as u64 * head_width as u64;
    let l = lane();
    let col = l * WIDE;

    let mut v = F32x4::new(0.0, 0.0, 0.0, 0.0);
    let mut acc = 0.0f32;
    if WIDE == 1 {
        for i in (col..head_width).by(lanes) {
            let item = x[in_at + i as u64];
            acc += item * item;
        }
    }
    if CACHED {
        if col < head_width {
            let loaded = x.load4(in_at + col as u64);
            v = F32x4::new(loaded.x, loaded.y, loaded.z, loaded.w);
        }
        acc = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    if !CACHED && WIDE != 1 {
        for i in (col..head_width).by(lanes * WIDE) {
            let s = x.load4(in_at + i as u64);
            acc += (s.x * s.x + s.y * s.y) + (s.z * s.z + s.w * s.w);
        }
    }
    acc = sum32(acc);
    let mut by = 1.0f32;
    if is_clip {
        if acc > 0.0 {
            let clipped = threshold / (1.0 / rsqrt(acc) + eps);
            if clipped < 1.0 {
                by = clipped;
            }
        }
    } else {
        by = rsqrt(acc / head_width as f32 + eps);
    }
    if WIDE == 1 {
        for i in (col..head_width).by(lanes) {
            let mut val = x[in_at + i as u64] * by;
            if weighted {
                val *= w[i as u64];
            }
            out[out_at + i as u64] = val;
        }
    }
    if CACHED {
        let mut y0 = v.x * by;
        let mut y1 = v.y * by;
        let mut y2 = v.z * by;
        let mut y3 = v.w * by;
        if weighted {
            if col < head_width {
                let wt = w.load4(col as u64);
                y0 *= wt.x;
                y1 *= wt.y;
                y2 *= wt.z;
                y3 *= wt.w;
            }
        }
        if rope_mode == ROPE_ADJ {
            if col < head_width {
                let pos = pos_u as f32;
                let p0 = l * 2;
                let a0 = if p0 < turned {
                    pos * exp(step_ln * p0 as f32)
                } else {
                    0.0f32
                };
                let c0 = cos(a0);
                let s0 = sin(a0);
                let p1 = p0 + 1;
                let a1 = if p1 < turned {
                    pos * exp(step_ln * p1 as f32)
                } else {
                    0.0f32
                };
                let c1 = cos(a1);
                let s1 = sin(a1);
                out.store4(
                    out_at + col as u64,
                    F32x4::new(
                        y0 * c0 - y1 * s0,
                        y0 * s0 + y1 * c0,
                        y2 * c1 - y3 * s1,
                        y2 * s1 + y3 * c1,
                    ),
                );
            }
        } else {
            if rope_mode == ROPE_HALF {
                let p0 = shfl_xor(y0, 16);
                let p1 = shfl_xor(y1, 16);
                let p2 = shfl_xor(y2, 16);
                let p3 = shfl_xor(y3, 16);
                let pos = pos_u as f32;
                let base_p = (l % 16) * 4;
                let sgn = if l < 16 { -1.0f32 } else { 1.0f32 };
                let a0 = if base_p < turned {
                    pos * exp(step_ln * base_p as f32)
                } else {
                    0.0f32
                };
                let a1 = if base_p + 1 < turned {
                    pos * exp(step_ln * (base_p + 1) as f32)
                } else {
                    0.0f32
                };
                let a2 = if base_p + 2 < turned {
                    pos * exp(step_ln * (base_p + 2) as f32)
                } else {
                    0.0f32
                };
                let a3 = if base_p + 3 < turned {
                    pos * exp(step_ln * (base_p + 3) as f32)
                } else {
                    0.0f32
                };
                out.store4(
                    out_at + col as u64,
                    F32x4::new(
                        y0 * cos(a0) + sgn * p0 * sin(a0),
                        y1 * cos(a1) + sgn * p1 * sin(a1),
                        y2 * cos(a2) + sgn * p2 * sin(a2),
                        y3 * cos(a3) + sgn * p3 * sin(a3),
                    ),
                );
            } else {
                if col < head_width {
                    out.store4(out_at + col as u64, F32x4::new(y0, y1, y2, y3));
                }
            }
        }
    }
    if !CACHED && WIDE != 1 {
        for i in (col..head_width).by(lanes * WIDE) {
            let s = x.load4(in_at + i as u64);
            let mut o = F32x4::new(s.x * by, s.y * by, s.z * by, s.w * by);
            if weighted {
                let wt = w.load4(i as u64);
                o.x *= wt.x;
                o.y *= wt.y;
                o.z *= wt.z;
                o.w *= wt.w;
            }
            out.store4(out_at + i as u64, o);
        }
    }
}

/// Fused per-head norm, optional RoPE, and kept-cache scatter.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.is_clip {
        "l2_clip_scatter"
    } else if self.rope_mode != ROPE_NONE {
        "rms_rope_scatter"
    } else {
        "rms_scatter"
    },
    order = Order::PerConfig,
    sizes = [self.tok_rows, self.heads, self.head_width],
    work = self.tok_rows * self.total_width,
    needs = Needs::lanes(self.lanes),
    accepts = norm_scatter_accepts,
    emits = form.name() == self.out_form.name(),
    source = norm_scatter_source,
    launches = norm_scatter_launches,
    load = Some(norm_scatter_load(self)),
    load_key = self.cost_key(),
    unproven,
)]
pub(crate) struct KvNormScatter {
    pub lanes: usize,
    vec: u32,
    pub tok_rows: usize,
    pub heads: usize,
    pub head_width: usize,
    pub total_width: usize,
    pub slots: usize,
    pub context: usize,
    pub is_clip: bool,
    pub weighted: bool,
    pub rope_mode: u32,
    pub turned: usize,
    pub threshold: f32,
    pub eps: f32,
    pub theta: f32,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub x_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

impl KvNormScatter {
    fn cost_key(&self) -> u64 {
        let base = tessera_lower::load_key((
            self.tok_rows,
            self.heads,
            self.head_width,
            self.is_clip,
            self.weighted,
            self.rope_mode,
            self.kept.name(),
            self.x_form.name(),
            self.w_form.name(),
            self.out_form.name(),
        ));
        if self.vec == WIDE && self.rope_mode == ROPE_NONE {
            base
        } else {
            tessera_lower::load_key((base, self.vec, self.turned, self.theta.to_bits()))
        }
    }

    fn cached(&self) -> bool {
        self.vec == WIDE && self.head_width <= self.lanes * WIDE as usize
    }

    fn head_rows(&self) -> usize {
        self.tok_rows * self.heads
    }
}

fn norm_scatter_accepts(k: &KvNormScatter, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 | 2 => !form.narrow(),
        3 if k.weighted => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn norm_scatter_body(k: &KvNormScatter) -> tessera_codegen::ir::Body {
    let lanes = k.lanes as u32;
    let mut raw = match (k.vec, k.cached()) {
        (1, _) => kv_norm_scatter_ir::<1, false>(
            lanes,
            k.is_clip,
            k.weighted,
            k.rope_mode,
            k.x_form,
            k.w_form,
            k.out_form,
        ),
        (_, true) => kv_norm_scatter_ir::<WIDE, true>(
            lanes,
            k.is_clip,
            k.weighted,
            k.rope_mode,
            k.x_form,
            k.w_form,
            k.out_form,
        ),
        (_, false) => kv_norm_scatter_ir::<WIDE, false>(
            lanes,
            k.is_clip,
            k.weighted,
            k.rope_mode,
            k.x_form,
            k.w_form,
            k.out_form,
        ),
    };
    if !k.weighted {
        raw.params.retain(|p| p.name() != "w");
    }
    kept::attach(raw, k.kept)
}

fn norm_scatter_source(k: &KvNormScatter) -> Source {
    let body = norm_scatter_body(k);
    let kind = if k.is_clip {
        "l2_clip"
    } else if k.rope_mode == ROPE_ADJ {
        "rms_rope_adj"
    } else if k.rope_mode == ROPE_HALF {
        "rms_rope_half"
    } else {
        "rms"
    };
    let c = if k.vec == 1 {
        "_v1"
    } else if k.cached() {
        "_c1"
    } else {
        ""
    };
    let w_tag = if k.weighted {
        format!("_w{}", k.w_form.name())
    } else {
        String::new()
    };
    let entry = format!(
        "plan_{kind}_scatter_{}{c}{w_tag}_{}_{}",
        k.kept.name(),
        k.x_form.name(),
        k.out_form.name(),
    );
    Source::named(body, entry)
}

fn norm_scatter_launches(k: &KvNormScatter, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.read(2)];
    if k.weighted {
        args.push(step.read(3));
    }
    args.push(step.out());
    args.extend(step.kept_for(k.kept, !k.sparse));
    args.extend(
        [
            k.head_rows(),
            k.heads,
            k.head_width,
            k.total_width,
            k.turned,
        ]
        .map(Arg::count),
    );
    args.push(Arg::value(&k.threshold));
    args.push(Arg::value(&k.eps));
    let step_ln = -2.0f32 * k.theta.ln() / k.head_width as f32;
    args.push(Arg::value(&step_ln));
    let kept_vals = k.kept.values(k.slots, k.context);
    args.extend(kept_vals.into_iter().map(|v| Arg::count(v as usize)));
    vec![Launch {
        args,
        shape: Shape::Line(k.head_rows() * k.lanes),
    }]
}

fn norm_scatter_load(k: &KvNormScatter) -> Load {
    let body = norm_scatter_body(k);
    let elems = k.tok_rows * k.total_width;
    let x_bytes = k.x_form.bytes(elems) as f64;
    let mut reads = if k.cached() {
        vec![x_bytes]
    } else {
        vec![x_bytes, x_bytes]
    };
    if k.weighted {
        reads.push(k.w_form.bytes(k.head_width) as f64);
    }
    reads.push((8 * k.tok_rows) as f64);
    Load {
        threads: k.head_rows() * k.lanes,
        group: 256,
        trips: k.head_width.div_ceil(k.lanes * k.vec as usize) as f64,
        trip: body.trip(),
        reads,
        written: k.out_form.bytes(elems) as f64,
        flight: 16.0,
        ..Load::default()
    }
}

fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}

fn find_site(tree: &Tree, at: T) -> Option<(KvNormScatter, Vec<Read>)> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(index)?;
    let [raw_src, slots, positions] = node.args[..] else {
        return None;
    };
    if tree.node(slots).form.dtype() != DType::U32
        || tree.node(positions).form.dtype() != DType::U32
    {
        return None;
    }
    let after_rope = peel_reshapes(tree, raw_src);
    let (norm_id, rope) = if !tree.root(after_rope)
        && let Term::Stage(Stage::Rope {
            theta,
            pairs,
            turned,
        }) = tree.node(after_rope).term
        && tree.node(after_rope).args.len() == 2
        && tree.node(after_rope).args[1] == positions
    {
        let prev = peel_reshapes(tree, tree.node(after_rope).args[0]);
        (prev, Some((theta, pairs, turned)))
    } else {
        (after_rope, None)
    };
    if tree.root(norm_id) {
        return None;
    }
    let norm = tree.node(norm_id);
    let (is_clip, threshold, eps, weight) = match norm.term {
        Term::Stage(Stage::L2Clip { threshold, eps }) if rope.is_none() => {
            (true, threshold, eps, None)
        }
        Term::Stage(Stage::Rms { eps }) => (false, 1.0, eps, None),
        Term::Stage(Stage::RmsNorm { eps }) => (false, 1.0, eps, Some(norm.args[1])),
        _ => return None,
    };
    let head_width = *norm.shape.last()?;
    if head_width == 0 || !head_width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let total_width: usize = node.shape[2..].iter().product();
    if total_width == 0 || !total_width.is_multiple_of(head_width) {
        return None;
    }
    let heads = total_width / head_width;
    let tok_rows = tree.elements(slots);
    if tok_rows == 0
        || tree.elements(positions) != tok_rows
        || tree.elements(norm_id) != tok_rows * total_width
    {
        return None;
    }
    let input_id = peel_reshapes(tree, norm.args[0]);
    let in_node = tree.node(input_id);
    if tree.elements(input_id) != tok_rows * total_width {
        return None;
    }
    let float_ok = |d: DType| matches!(d, DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8);
    if !float_ok(in_node.form.dtype()) || !float_ok(node.form.dtype()) {
        return None;
    }
    let w_form = match weight {
        Some(w_id) => {
            let wn = tree.node(w_id);
            if tree.elements(w_id) != head_width || !float_ok(wn.form.dtype()) {
                return None;
            }
            plain(wn.form)
        }
        None => F32_FORM,
    };
    let target = tessera_lower::module::Target {
        rows: tok_rows as u64,
        chip: &tree.chip,
    };
    let cap = Tune::at(&tree.knobs, target).vec();
    let vec = if cap < WIDE as usize { 1 } else { WIDE };
    let cached = vec == WIDE && head_width <= tree.lanes * WIDE as usize;
    let (rope_mode, theta, turned) = match rope {
        None => (ROPE_NONE, 10_000.0, head_width / 2),
        Some((theta, Pairs::Adjacent, t)) if cached => {
            (ROPE_ADJ, theta, t.map_or(head_width / 2, |v| v as usize))
        }
        Some((theta, Pairs::Halves, t)) if cached && tree.lanes == 32 && head_width == 128 => {
            (ROPE_HALF, theta, t.map_or(head_width / 2, |v| v as usize))
        }
        Some(_) => return None,
    };
    let k = KvNormScatter {
        vec,
        lanes: tree.lanes,
        tok_rows,
        heads,
        head_width,
        total_width,
        slots: node.shape[0],
        context,
        is_clip,
        weighted: weight.is_some(),
        rope_mode,
        turned,
        threshold,
        eps,
        theta,
        kept,
        sparse: tree.is_sparse_kept(index),
        x_form: plain(in_node.form),
        w_form,
        out_form: writable(node.form),
    };
    let mut reads = vec![
        Read::Node(input_id),
        Read::Node(slots),
        Read::Node(positions),
    ];
    if let Some(w_id) = weight {
        reads.push(Read::Node(w_id));
    }
    Some((k, reads))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (k, reads) = find_site(tree, at)?;
    let out = k.tok_rows * k.total_width;
    Some(vec![Draft::new(k, reads, out)])
}

tessera_lower::rule!("kv_norm_scatter", propose);
