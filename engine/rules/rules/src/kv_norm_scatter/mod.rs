//! Fused per-head norm, optional RoPE, and kept KV cache scatter.

mod kernel;

use kernel::{ROPE_ADJ, ROPE_HALF, ROPE_NONE, WIDE, kv_norm_scatter_ir};
use tessera_codegen::kept::{self, Layout};
use tessera_graph::{DType, Op, Order, Pairs, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

tessera_lower::knob_table! {
    kernel "kv_norm_scatter";
    vec = WIDE as usize, knob 1..=4;
}

/// Fused per-head norm, optional RoPE, and kept-cache scatter.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.qkv() {
        if self.rope_mode != ROPE_NONE {
            "qkv_rope_scatter"
        } else {
            "qkv_norm_scatter"
        }
    } else if self.is_clip {
        "l2_clip_scatter"
    } else if self.rope_mode != ROPE_NONE {
        "rms_rope_scatter"
    } else {
        "rms_scatter"
    },
    order = Order::PerConfig,
    sizes = [self.tok_rows, self.total_heads(), self.head_width],
    work = self.tok_rows * self.total_heads() * self.head_width,
    needs = Needs::lanes(self.lanes),
    accepts = norm_scatter_accepts,
    emits = form.name() == self.out_form.name(),
    emits_at = norm_scatter_emits_at,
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
    pub q_heads: usize,
    pub q_stride: usize,
    pub head_width: usize,
    pub total_width: usize,
    pub slots: usize,
    pub context: usize,
    pub is_clip: bool,
    pub weighted: bool,
    pub zero_centered: bool,
    pub mrope_s1: usize,
    pub mrope_s2: usize,
    pub rope_mode: u32,
    pub rope_xor: u32,
    pub rotary_width: usize,
    pub turned: usize,
    pub threshold: f32,
    pub eps: f32,
    pub theta: f32,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub x_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
    pub q_form: &'static dyn Stored,
}

impl KvNormScatter {
    fn qkv(&self) -> bool {
        self.q_heads > 0
    }

    fn has_mrope(&self) -> bool {
        self.mrope_s1 > 0 || self.mrope_s2 > 0
    }

    fn total_heads(&self) -> usize {
        if self.qkv() {
            self.q_heads + self.heads * 2
        } else {
            self.heads
        }
    }

    fn chunks(&self) -> u32 {
        let cap = self.lanes * WIDE as usize;
        if self.vec != WIDE {
            0
        } else if self.head_width <= cap {
            1
        } else if self.head_width <= cap * 2 {
            2
        } else {
            0
        }
    }

    fn cost_key(&self) -> u64 {
        let base = tessera_lower::load_key((
            (
                self.tok_rows,
                self.heads,
                self.q_heads,
                self.q_stride,
                self.head_width,
                self.is_clip,
                self.weighted,
                self.zero_centered,
                self.rope_mode,
            ),
            (
                self.has_mrope(),
                self.kept.name(),
                self.x_form.name(),
                self.w_form.name(),
                self.out_form.name(),
                self.q_form.name(),
            ),
        ));
        if self.vec == WIDE && self.rope_mode == ROPE_NONE {
            base
        } else {
            tessera_lower::load_key((
                base,
                self.vec,
                self.rope_xor,
                self.rotary_width,
                self.turned,
                self.mrope_s1,
                self.mrope_s2,
                self.theta.to_bits(),
            ))
        }
    }

    fn cached(&self) -> bool {
        self.chunks() > 0
    }

    fn head_rows(&self) -> usize {
        self.tok_rows * self.total_heads()
    }
}

fn norm_scatter_accepts(k: &KvNormScatter, input: usize, form: &dyn Stored) -> bool {
    let mr = usize::from(k.has_mrope());
    let w_idx = if k.weighted { Some(3 + mr) } else { None };
    let q_base = 3 + mr + usize::from(k.weighted);
    match input {
        0 => form.name() == k.x_form.name(),
        1 | 2 => !form.narrow(),
        3 if k.has_mrope() => !form.narrow(),
        i if Some(i) == w_idx => form.name() == k.w_form.name(),
        i if k.qkv() && (i == q_base || i == q_base + 1) => form.name() == k.x_form.name(),
        i if k.qkv() && k.weighted && i == q_base + 2 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn norm_scatter_emits_at(k: &KvNormScatter, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 | 1 => form.name() == k.out_form.name(),
        2 if k.qkv() => form.name() == k.q_form.name(),
        _ => false,
    }
}

fn norm_scatter_body(k: &KvNormScatter) -> tessera_codegen::ir::Body {
    let lanes = k.lanes as u32;
    let qkv = k.qkv();
    let has_mrope = k.has_mrope();
    let mut raw = match (k.vec, k.chunks()) {
        (1, _) => kv_norm_scatter_ir::<1, 0>(
            lanes,
            k.is_clip,
            k.weighted,
            k.zero_centered,
            has_mrope,
            qkv,
            k.rope_mode,
            k.rope_xor,
            k.x_form,
            k.w_form,
            k.out_form,
            k.q_form,
        ),
        (_, 1) => kv_norm_scatter_ir::<WIDE, 1>(
            lanes,
            k.is_clip,
            k.weighted,
            k.zero_centered,
            has_mrope,
            qkv,
            k.rope_mode,
            k.rope_xor,
            k.x_form,
            k.w_form,
            k.out_form,
            k.q_form,
        ),
        (_, 2) => kv_norm_scatter_ir::<WIDE, 2>(
            lanes,
            k.is_clip,
            k.weighted,
            k.zero_centered,
            has_mrope,
            qkv,
            k.rope_mode,
            k.rope_xor,
            k.x_form,
            k.w_form,
            k.out_form,
            k.q_form,
        ),
        (_, _) => kv_norm_scatter_ir::<WIDE, 0>(
            lanes,
            k.is_clip,
            k.weighted,
            k.zero_centered,
            has_mrope,
            qkv,
            k.rope_mode,
            k.rope_xor,
            k.x_form,
            k.w_form,
            k.out_form,
            k.q_form,
        ),
    };
    if !has_mrope {
        raw.params
            .retain(|p| !matches!(p.name(), "mrope" | "mrope_s1" | "mrope_s2"));
    }
    if !k.weighted {
        raw.params.retain(|p| !matches!(p.name(), "w" | "q_w"));
    }
    if !qkv {
        raw.params.retain(|p| {
            !matches!(
                p.name(),
                "q_in" | "v_in" | "q_w" | "k_out" | "q_out" | "q_heads" | "q_stride"
            )
        });
    }
    kept::attach(raw, k.kept)
}

fn norm_scatter_source(k: &KvNormScatter) -> Source {
    let body = norm_scatter_body(k);
    let kind = if k.qkv() {
        match k.rope_mode {
            ROPE_ADJ => "qkv_rope_adj",
            ROPE_HALF => "qkv_rope_half",
            _ => "qkv_rms",
        }
    } else if k.is_clip {
        "l2_clip"
    } else if k.rope_mode == ROPE_ADJ {
        "rms_rope_adj"
    } else if k.rope_mode == ROPE_HALF {
        "rms_rope_half"
    } else {
        "rms"
    };
    let c = match (k.vec, k.chunks()) {
        (1, _) => "_v1",
        (_, 1) => "_c1",
        (_, 2) => "_c2",
        _ => "",
    };
    let z_tag = if k.zero_centered { "_zc" } else { "" };
    let m_tag = if k.has_mrope() { "_mr" } else { "" };
    let r_tag = if k.rope_mode == ROPE_HALF && k.rope_xor != 16 {
        format!("_rx{}", k.rope_xor)
    } else {
        String::new()
    };
    let w_tag = if k.weighted {
        format!("_w{}", k.w_form.name())
    } else {
        String::new()
    };
    let q_tag = if k.qkv() {
        format!("_q{}", k.q_form.name())
    } else {
        String::new()
    };
    let entry = format!(
        "plan_{kind}_scatter_{}{c}{z_tag}{m_tag}{r_tag}{w_tag}_{}_{}{q_tag}",
        k.kept.name(),
        k.x_form.name(),
        k.out_form.name(),
    );
    Source::named(body, entry)
}

fn norm_scatter_launches(k: &KvNormScatter, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.read(2)];
    let mut next_r = 3;
    if k.has_mrope() {
        args.push(step.read(next_r));
        next_r += 1;
    }
    if k.weighted {
        args.push(step.read(next_r));
        next_r += 1;
    }
    if k.qkv() {
        args.push(step.read(next_r));
        args.push(step.read(next_r + 1));
        if k.weighted {
            args.push(step.read(next_r + 2));
        }
    }
    args.push(step.out());
    if k.qkv() {
        args.push(step.out_at(1));
        args.push(step.out_at(2));
    }
    args.extend(step.kept_for(k.kept, !k.sparse));
    args.push(Arg::count(k.head_rows()));
    args.push(Arg::count(k.heads));
    if k.qkv() {
        args.push(Arg::count(k.q_heads));
        args.push(Arg::count(k.q_stride));
    }
    args.extend([k.head_width, k.total_width, k.turned].map(Arg::count));
    if k.has_mrope() {
        args.push(Arg::count(k.mrope_s1));
        args.push(Arg::count(k.mrope_s2));
    }
    args.push(Arg::value(&k.threshold));
    args.push(Arg::value(&k.eps));
    let step_ln = -2.0f32 * k.theta.ln() / k.rotary_width as f32;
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
    let kv_elems = k.tok_rows * k.total_width;
    let q_elems = k.tok_rows * k.q_heads * k.head_width;
    let x_bytes = k.x_form.bytes(kv_elems) as f64;
    let mut reads = if k.qkv() {
        vec![k.x_form.bytes(q_elems) as f64, x_bytes, x_bytes]
    } else if k.cached() {
        vec![x_bytes]
    } else {
        vec![x_bytes, x_bytes]
    };
    if k.weighted {
        let wb = k.w_form.bytes(k.head_width) as f64;
        reads.push(if k.qkv() { 2.0 * wb } else { wb });
    }
    reads.push((8 * k.tok_rows) as f64);
    let written = if k.qkv() {
        (2 * k.out_form.bytes(kv_elems) + k.q_form.bytes(q_elems)) as f64
    } else {
        k.out_form.bytes(kv_elems) as f64
    };
    Load {
        threads: k.head_rows() * k.lanes,
        group: 256,
        trips: k.head_width.div_ceil(k.lanes * k.vec as usize) as f64,
        trip: body.trip(),
        reads,
        written,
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

struct NormMatch {
    is_clip: bool,
    threshold: f32,
    eps: f32,
    weight: Option<T>,
    zero_centered: bool,
    input: T,
    head_width: usize,
}

struct RopeMatch {
    theta: f32,
    pairs: Pairs,
    turned: Option<u32>,
    rotary_width: Option<usize>,
    mrope: Option<(T, usize, usize)>,
}

fn match_rope_stage(tree: &Tree, id: T, positions: T, tok_rows: usize) -> Option<(T, RopeMatch)> {
    let n = tree.node(id);
    if n.args.len() != 2 {
        return None;
    }
    match n.term {
        Term::Stage(Stage::Rope {
            theta,
            pairs,
            turned,
        }) if n.args[1] == positions => Some((
            n.args[0],
            RopeMatch {
                theta,
                pairs,
                turned,
                rotary_width: None,
                mrope: None,
            },
        )),
        Term::Stage(Stage::Mrope {
            theta,
            pairs: Pairs::Halves,
            sections,
            interleaved: true,
        }) => {
            let mr = n.args[1];
            let mn = tree.node(mr);
            if mn.form.dtype() == DType::U32
                && mn.shape.last() == Some(&3)
                && tree.elements(mr) == tok_rows * 3
                && (sections[1] > 0 || sections[2] > 0)
            {
                Some((
                    n.args[0],
                    RopeMatch {
                        theta,
                        pairs: Pairs::Halves,
                        turned: None,
                        rotary_width: None,
                        mrope: Some((mr, sections[1] as usize, sections[2] as usize)),
                    },
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_rope(tree: &Tree, raw: T, positions: T, tok_rows: usize) -> (T, Option<RopeMatch>) {
    let t = peel_reshapes(tree, raw);
    if tree.leaf(t) {
        return (t, None);
    }
    if let Some((src, rm)) = match_rope_stage(tree, t, positions, tok_rows) {
        return (peel_reshapes(tree, src), Some(rm));
    }
    let node = tree.node(t);
    if node.term == Term::Op(Op::View(View::Concat))
        && node.args.len() == 2
        && !tree.leaf(node.args[0])
        && !tree.leaf(node.args[1])
        && let Some((front_id, mut rm)) = match_rope_stage(tree, node.args[0], positions, tok_rows)
        && rm.turned.is_none()
        && !tree.leaf(front_id)
    {
        let (front_n, back_n) = (tree.node(front_id), tree.node(node.args[1]));
        if let Term::Op(Op::View(View::Slice {
            axis: fa,
            start: fs,
            ..
        })) = &front_n.term
            && let Term::Op(Op::View(View::Slice {
                axis: ba,
                start: bs,
                ..
            })) = &back_n.term
        {
            let src = front_n.args[0];
            let src_shape = &tree.node(src).shape;
            let (fw, bw) = (
                front_n.shape.last().copied().unwrap_or(0),
                back_n.shape.last().copied().unwrap_or(0),
            );
            if back_n.args[0] == src
                && *fa == *ba
                && (*fa as usize) + 1 == src_shape.len()
                && tree.eval(fs) == Some(0)
                && tree.eval(bs) == Some(fw as u64)
                && fw > 0
                && bw > 0
                && fw.is_multiple_of(2)
                && fw + bw == src_shape.last().copied().unwrap_or(0)
            {
                rm.turned = Some((fw / 2) as u32);
                rm.rotary_width = Some(fw);
                return (peel_reshapes(tree, src), Some(rm));
            }
        }
    }
    (t, None)
}

fn match_norm(tree: &Tree, id: T, allow_clip: bool) -> Option<NormMatch> {
    if tree.leaf(id) {
        return None;
    }
    let n = tree.node(id);
    let head_width = *n.shape.last()?;
    match n.term {
        Term::Stage(Stage::L2Clip { threshold, eps }) if allow_clip => Some(NormMatch {
            is_clip: true,
            threshold,
            eps,
            weight: None,
            zero_centered: false,
            input: n.args[0],
            head_width,
        }),
        Term::Stage(Stage::Rms { eps }) => Some(NormMatch {
            is_clip: false,
            threshold: 1.0,
            eps,
            weight: None,
            zero_centered: false,
            input: n.args[0],
            head_width,
        }),
        Term::Stage(Stage::RmsNorm { eps }) => Some(NormMatch {
            is_clip: false,
            threshold: 1.0,
            eps,
            weight: Some(n.args[1]),
            zero_centered: false,
            input: n.args[0],
            head_width,
        }),
        Term::Stage(Stage::Add) if n.args.len() == 2 => {
            for (r_id, mul_id) in [(n.args[0], n.args[1]), (n.args[1], n.args[0])] {
                if tree.leaf(r_id) || tree.leaf(mul_id) {
                    continue;
                }
                let (rn, mn) = (tree.node(r_id), tree.node(mul_id));
                let Term::Stage(Stage::Rms { eps }) = rn.term else {
                    continue;
                };
                if mn.term != Term::Stage(Stage::Mul) || mn.args.len() != 2 || rn.shape != n.shape {
                    continue;
                }
                let w_id = if mn.args[0] == r_id {
                    mn.args[1]
                } else if mn.args[1] == r_id {
                    mn.args[0]
                } else {
                    continue;
                };
                if tree.elements(w_id) == head_width {
                    return Some(NormMatch {
                        is_clip: false,
                        threshold: 1.0,
                        eps,
                        weight: Some(w_id),
                        zero_centered: true,
                        input: rn.args[0],
                        head_width,
                    });
                }
            }
            None
        }
        _ => None,
    }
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
    let tok_rows = tree.elements(slots);
    if tok_rows == 0 || tree.elements(positions) != tok_rows {
        return None;
    }
    let (norm_id, rope) = match_rope(tree, raw_src, positions, tok_rows);
    let nm = match_norm(tree, norm_id, rope.is_none())?;
    let head_width = nm.head_width;
    if head_width == 0 || !head_width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let total_width: usize = node.shape[2..].iter().product();
    if total_width == 0 || !total_width.is_multiple_of(head_width) {
        return None;
    }
    let heads = total_width / head_width;
    if tree.elements(norm_id) != tok_rows * total_width {
        return None;
    }
    let input_id = peel_reshapes(tree, nm.input);
    let in_node = tree.node(input_id);
    if tree.elements(input_id) != tok_rows * total_width {
        return None;
    }
    let float_ok = |d: DType| matches!(d, DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8);
    if !float_ok(in_node.form.dtype()) || !float_ok(node.form.dtype()) {
        return None;
    }
    let w_form = match nm.weight {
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
    let lane_cap = tree.lanes * WIDE as usize;
    let chunks = if vec != WIDE {
        0u32
    } else if head_width <= lane_cap {
        1
    } else if head_width <= lane_cap * 2 {
        2
    } else {
        0
    };
    let (rope_mode, rope_xor, theta, turned, rotary_width, mrope) = match rope {
        None => (ROPE_NONE, 0, 10_000.0, head_width / 2, head_width, None),
        Some(rm) if rm.pairs == Pairs::Adjacent && rm.mrope.is_none() && chunks > 0 => {
            let rot_w = rm.rotary_width.unwrap_or(head_width);
            (
                ROPE_ADJ,
                0,
                rm.theta,
                rm.turned.map_or(rot_w / 2, |v| v as usize),
                rot_w,
                None,
            )
        }
        Some(rm) if rm.pairs == Pairs::Halves && chunks > 0 && tree.lanes == 32 => {
            let rot_w = rm.rotary_width.unwrap_or(head_width);
            let turned = rm.turned.map_or(rot_w / 2, |v| v as usize);
            let xor = if rot_w <= lane_cap {
                if !rot_w.is_multiple_of(8) || !(rot_w / 8).is_power_of_two() {
                    return None;
                }
                (rot_w / 8) as u32
            } else if chunks == 2 && rot_w == lane_cap * 2 && rm.mrope.is_none() {
                0
            } else {
                return None;
            };
            (ROPE_HALF, xor, rm.theta, turned, rot_w, rm.mrope)
        }
        Some(_) => return None,
    };
    let (mrope_id, mrope_s1, mrope_s2) = match mrope {
        Some((id, s1, s2)) => (Some(id), s1, s2),
        None => (None, 0, 0),
    };
    let k = KvNormScatter {
        vec,
        lanes: tree.lanes,
        tok_rows,
        heads,
        q_heads: 0,
        q_stride: head_width,
        head_width,
        total_width,
        slots: node.shape[0],
        context,
        is_clip: nm.is_clip,
        weighted: nm.weight.is_some(),
        zero_centered: nm.zero_centered,
        mrope_s1,
        mrope_s2,
        rope_mode,
        rope_xor,
        rotary_width,
        turned,
        threshold: nm.threshold,
        eps: nm.eps,
        theta,
        kept,
        sparse: tree.is_sparse_kept(index),
        x_form: plain(in_node.form),
        w_form,
        out_form: writable(node.form),
        q_form: F32_FORM,
    };
    let mut reads = vec![
        Read::Node(input_id),
        Read::Node(slots),
        Read::Node(positions),
    ];
    if let Some(mr_id) = mrope_id {
        reads.push(Read::Node(mr_id));
    }
    if let Some(w_id) = nm.weight {
        reads.push(Read::Node(w_id));
    }
    Some((k, reads))
}

fn peel_q_input(
    tree: &Tree,
    raw: T,
    head_width: usize,
    tok_rows: usize,
    q_heads: usize,
) -> Option<(T, usize)> {
    let t = peel_reshapes(tree, raw);
    if !tree.leaf(t)
        && let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(t).term
    {
        let src = tree.node(t).args[0];
        let src_shape = &tree.node(src).shape;
        let stride = src_shape.last().copied().unwrap_or(0);
        if (*axis as usize) + 1 == src_shape.len()
            && tree.eval(start) == Some(0)
            && stride >= head_width
            && stride.is_multiple_of(WIDE as usize)
        {
            let base = peel_reshapes(tree, src);
            if tree.elements(base) == tok_rows * q_heads * stride {
                return Some((base, stride));
            }
        }
    }
    (tree.elements(t) == tok_rows * q_heads * head_width).then_some((t, head_width))
}

fn find_qkv_site(tree: &Tree, at: T) -> Option<Draft> {
    let v_node = tree.node(at);
    let Term::Op(Op::Append(v_index)) = v_node.term else {
        return None;
    };
    let (_, v_kept, v_ctx) = tree.kept_layout(v_index)?;
    let [v_raw, v_slots, v_pos] = v_node.args[..] else {
        return None;
    };
    let (q_out, k_app) = ((at.0 + 1)..tree.len() as u32).map(T).find_map(|u| {
        let n = tree.node(u);
        matches!(n.term, Term::Op(Op::Attend(_)))
            .then(|| (n.args.len() >= 3 && n.args[2] == at).then_some((n.args[0], n.args[1])))
            .flatten()
    })?;
    if q_out.0 >= at.0 || k_app.0 >= at.0 {
        return None;
    }
    let (mut k, mut reads) = find_site(tree, k_app)?;
    if k.is_clip || !k.cached() {
        return None;
    }
    if reads[1] != Read::Node(v_slots)
        || reads[2] != Read::Node(v_pos)
        || v_kept.name() != k.kept.name()
        || v_ctx != k.context
        || v_node.shape[0] != k.slots
        || tree.is_sparse_kept(v_index) != k.sparse
        || v_node.shape[2..].iter().product::<usize>() != k.total_width
        || writable(v_node.form).name() != k.out_form.name()
    {
        return None;
    }
    let v_in = peel_reshapes(tree, v_raw);
    if tree.elements(v_in) != k.tok_rows * k.total_width
        || plain(tree.node(v_in).form).name() != k.x_form.name()
    {
        return None;
    }
    let q_node = tree.node(q_out);
    let (q_norm_id, q_rope) = match_rope(tree, q_out, v_pos, k.tok_rows);
    match (k.rope_mode != ROPE_NONE, q_rope) {
        (true, Some(rm)) => {
            let want_pairs = if k.rope_mode == ROPE_ADJ {
                Pairs::Adjacent
            } else {
                Pairs::Halves
            };
            let q_rot_w = rm.rotary_width.unwrap_or(k.head_width);
            let q_turned = rm.turned.map_or(q_rot_w / 2, |v| v as usize);
            let mr_ok = match (k.has_mrope(), rm.mrope) {
                (false, None) => true,
                (true, Some((mr_id, s1, s2))) => {
                    reads[3] == Read::Node(mr_id) && s1 == k.mrope_s1 && s2 == k.mrope_s2
                }
                _ => false,
            };
            if !mr_ok
                || rm.theta.to_bits() != k.theta.to_bits()
                || rm.pairs != want_pairs
                || q_rot_w != k.rotary_width
                || q_turned != k.turned
            {
                return None;
            }
        }
        (false, None) => {}
        _ => return None,
    }
    let q_nm = match_norm(tree, q_norm_id, false)?;
    if q_nm.head_width != k.head_width
        || q_nm.eps.to_bits() != k.eps.to_bits()
        || q_nm.zero_centered != k.zero_centered
        || q_nm.weight.is_some() != k.weighted
    {
        return None;
    }
    if let Some(w_id) = q_nm.weight
        && (tree.elements(w_id) != k.head_width
            || plain(tree.node(w_id).form).name() != k.w_form.name())
    {
        return None;
    }
    let q_elems = tree.elements(q_out);
    let unit = k.tok_rows * k.head_width;
    if q_elems == 0 || !q_elems.is_multiple_of(unit) {
        return None;
    }
    let q_heads = q_elems / unit;
    let (q_in, q_stride) = peel_q_input(tree, q_nm.input, k.head_width, k.tok_rows, q_heads)?;
    if plain(tree.node(q_in).form).name() != k.x_form.name()
        || !matches!(q_node.form.dtype(), DType::F32 | DType::Bf16 | DType::F16)
    {
        return None;
    }
    k.q_heads = q_heads;
    k.q_stride = q_stride;
    k.q_form = writable(q_node.form);
    reads.push(Read::Node(q_in));
    reads.push(Read::Node(v_in));
    if let Some(w_id) = q_nm.weight {
        reads.push(Read::Node(w_id));
    }
    let kv_elems = k.tok_rows * k.total_width;
    Some(
        Draft::new(k, reads, kv_elems)
            .also(k_app, kv_elems)
            .also(q_out, q_elems),
    )
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some((k, reads)) = find_site(tree, at) {
        let out = k.tok_rows * k.total_width;
        return Some(vec![Draft::new(k, reads, out)]);
    }
    Some(vec![find_qkv_site(tree, at)?])
}

tessera_lower::rule!("kv_norm_scatter", propose);
