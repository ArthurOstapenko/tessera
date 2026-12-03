//! Fused Ergo residual gate kernel and lowering rule.

use tessera_codegen::prelude::*;
use tessera_graph::{Act, DType, Stage};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, ToArg, Tree, sites,
};

const WIDE: u32 = 4;
const MAX_CACHE_TRIPS: u32 = 8;

/// One channel of the gated residual blend.
#[kernel]
fn blend_one(branch: f32, resid: f32, w: f32) -> f32 {
    let aw = max(w, -w);
    let e = exp(-aw);
    let inv = 1.0 / (1.0 + e);
    let b = if w >= 0.0 { inv } else { e * inv };
    let mb = if w >= 0.0 { e * inv } else { inv };
    let p = (1.0 + b) * mb;
    let r = if p > 0.0 { p * rsqrt(p) } else { 0.0 };
    branch * b + resid * r
}

/// Computes inverse RMS scale across warps in a block.
#[kernel]
fn block_rms_inv(sq: f32, width: u32, eps: f32, #[build] lanes: u32, #[build] warps: u32) -> f32 {
    let mut tot = sq;
    tot = sum32(tot);
    if warps > 1 {
        let mut red = shared::<f32>(warps);
        if lane() == 0 {
            red[lid() / lanes] = tot;
        }
        barrier();
        tot = 0.0f32;
        for wi in 0..warps {
            tot += red[wi];
        }
    }
    rsqrt(tot / width as f32 + eps)
}

/// Fused optional add, RMS norm, and residual gate.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn norm_resid_gate_x4(
    #[form(a_form)] a: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    #[form(nw_form)] norm_w: Buf<Dyn>,
    #[form(r_form)] resid: Buf<Dyn>,
    #[form(g_form)] gate: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    rows: u32,
    width: u32,
    eps: f32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] has_b: bool,
    #[build] trips: u32,
    #[build] cache_slots: usize,
    #[build] exact: bool,
    #[build] a_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] nw_form: &'static dyn Stored,
    #[build] r_form: &'static dyn Stored,
    #[build] g_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
) {
    let group_w = warps * lanes;
    let row = gid() / group_w;
    if row >= rows {
        return;
    }
    let tid = lid();
    let row_off = row as u64 * width as u64;
    let mut vals = local::<f32>(cache_slots);
    let mut sq = 0.0f32;
    for t in (0..trips).unroll(trips) {
        let col = tid * WIDE + t * (group_w * WIDE);
        if exact || col < width {
            let va = a.load4(row_off + col as u64);
            let mut v = F32x4::new(va.x, va.y, va.z, va.w);
            if has_b {
                let vb = b.load4(row_off + col as u64);
                v.x += vb.x;
                v.y += vb.y;
                v.z += vb.z;
                v.w += vb.w;
            }
            let idx = (t * WIDE) as usize;
            vals[idx] = v.x;
            vals[idx + 1] = v.y;
            vals[idx + 2] = v.z;
            vals[idx + 3] = v.w;
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    let inv = block_rms_inv(sq, width, eps, lanes, warps);
    for t in (0..trips).unroll(trips) {
        let col = tid * WIDE + t * (group_w * WIDE);
        if exact || col < width {
            let nw = norm_w.load4(col as u64);
            let rv = resid.load4(row_off + col as u64);
            let gv = gate.load4(col as u64);
            let idx = (t * WIDE) as usize;
            out.store4(
                row_off + col as u64,
                F32x4::new(
                    blend_one(vals[idx] * inv * nw.x, rv.x, gv.x),
                    blend_one(vals[idx + 1] * inv * nw.y, rv.y, gv.y),
                    blend_one(vals[idx + 2] * inv * nw.z, rv.z, gv.z),
                    blend_one(vals[idx + 3] * inv * nw.w, rv.w, gv.w),
                ),
            );
        }
    }
}

/// Four-wide fused residual gate over rows and gate weights.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn resid_gate_x4(
    #[form(b_form)] branch: Buf<Dyn>,
    #[form(r_form)] resid: Buf<Dyn>,
    #[form(g_form)] gate: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    len: u32,
    width: u32,
    #[build] b_form: &'static dyn Stored,
    #[build] r_form: &'static dyn Stored,
    #[build] g_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
) {
    if gid() >= len / 4 {
        return;
    }
    let base = (gid() * 4) as u64;
    let col = ((gid() * 4) % width) as u64;
    let bv = branch.load4(base);
    let rv = resid.load4(base);
    let gv = gate.load4(col);
    out.store4(
        base,
        F32x4::new(
            blend_one(bv.x, rv.x, gv.x),
            blend_one(bv.y, rv.y, gv.y),
            blend_one(bv.z, rv.z, gv.z),
            blend_one(bv.w, rv.w, gv.w),
        ),
    );
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "resid_gate",
    sizes = [self.len / self.width, self.width],
    work = self.len * 8,
    accepts = gate_accepts,
    emits = gate_emits,
    source = gate_source(self),
    launches = gate_launches,
    load = gate_load,
    load_key = tessera_lower::load_key((
        self.len,
        self.width,
        self.forms.map(|f| f.name()),
        self.out.name(),
    )),
)]
struct ResidGate {
    len: usize,
    width: usize,
    forms: [&'static dyn Stored; 3],
    out: &'static dyn Stored,
}

fn gate_accepts(k: &ResidGate, input: usize, form: &dyn Stored) -> bool {
    k.forms.get(input).is_some_and(|f| f.name() == form.name())
}

fn gate_emits(k: &ResidGate, form: &dyn Stored) -> bool {
    k.out.name() == form.name()
}

fn gate_source(k: &ResidGate) -> Source {
    let mut body = resid_gate_x4_ir(k.forms[0], k.forms[1], k.forms[2], k.out);
    body.entry = format!("plan_resid_gate_x4_{:x}", body.hash());
    Source::Made(body)
}

fn gate_launches(k: &ResidGate, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.len),
        Arg::count(k.width),
    ];
    vec![Launch {
        args,
        shape: Shape::Line(k.len / 4),
    }]
}

fn gate_load(k: &ResidGate, _: usize) -> Option<Load> {
    let reads = vec![
        k.forms[0].bytes(k.len) as f64,
        k.forms[1].bytes(k.len) as f64,
        k.forms[2].bytes(k.width) as f64,
    ];
    let flight: f64 = k.forms.iter().map(|f| f.element_bytes() * 4.0).sum();
    Some(Load {
        threads: k.len / 4,
        group: 256,
        trips: 1.0,
        trip: resid_gate_x4_ir(k.forms[0], k.forms[1], k.forms[2], k.out).trip(),
        reads,
        written: k.out.bytes(k.len) as f64,
        flight,
        ..Load::default()
    })
}

fn float_form(f: &dyn Stored) -> bool {
    matches!(
        f.dtype(),
        DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8
    )
}

fn unary(tree: &Tree, t: T, stage: Stage) -> Option<T> {
    let n = tree.node(t);
    (n.term == Term::Stage(stage) && n.args.len() == 1).then(|| n.args[0])
}

fn mul_vec(tree: &Tree, t: T, shape: &[usize], width: usize) -> Option<(T, T)> {
    let n = tree.node(t);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 {
        return None;
    }
    let [a, b] = [n.args[0], n.args[1]];
    if tree.node(a).shape == shape && tree.node(b).shape == [width] {
        Some((a, b))
    } else if tree.node(b).shape == shape && tree.node(a).shape == [width] {
        Some((b, a))
    } else {
        None
    }
}

fn matches_r(tree: &Tree, r: T, b: T, w: T) -> bool {
    let n = tree.node(r);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 {
        return false;
    }
    let is_p = |t| {
        unary(tree, t, Stage::Act(Act::SignedSqrt)).and_then(|s| unary(tree, s, Stage::Shift(1.0)))
            == Some(b)
    };
    let is_q = |t| {
        unary(tree, t, Stage::Act(Act::Exp))
            .and_then(|s| unary(tree, s, Stage::Scale(-0.5)))
            .and_then(|s| unary(tree, s, Stage::Act(Act::Softplus)))
            == Some(w)
    };
    let [a, c] = [n.args[0], n.args[1]];
    (is_p(a) && is_q(c)) || (is_p(c) && is_q(a))
}

fn match_pair(tree: &Tree, bmul: T, rmul: T, shape: &[usize], width: usize) -> Option<[T; 3]> {
    let (branch, b) = mul_vec(tree, bmul, shape, width)?;
    let w = unary(tree, b, Stage::Act(Act::Sigmoid))?;
    let (resid, r) = mul_vec(tree, rmul, shape, width)?;
    matches_r(tree, r, b, w).then_some([branch, resid, w])
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_b { "add_norm_resid_gate" } else { "norm_resid_gate" },
    sizes = [self.rows, self.width],
    work = self.rows * self.width * 10,
    accepts = nrg_accepts,
    emits = nrg_emits,
    needs = nrg_needs(self),
    source = nrg_source(self),
    launches = nrg_launches,
    load = nrg_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.width,
        self.eps.to_bits(),
        self.lanes,
        self.warps,
        self.has_b,
        self.forms.map(|f| f.name()),
        self.out.name(),
    )),
)]
struct NormResidGate {
    rows: usize,
    width: usize,
    eps: f32,
    lanes: usize,
    warps: u32,
    has_b: bool,
    // [a, b, norm_w, resid, gate] (b mirrors a when !has_b).
    forms: [&'static dyn Stored; 5],
    out: &'static dyn Stored,
}

impl NormResidGate {
    fn trips(&self) -> u32 {
        let stride = self.warps as usize * self.lanes * WIDE as usize;
        self.width.div_ceil(stride) as u32
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        let trips = self.trips();
        let stride = self.warps as usize * self.lanes * WIDE as usize;
        norm_resid_gate_x4_ir(
            self.lanes as u32,
            self.warps,
            self.has_b,
            trips,
            (trips * WIDE) as usize,
            self.width.is_multiple_of(stride),
            self.forms[0],
            self.forms[1],
            self.forms[2],
            self.forms[3],
            self.forms[4],
            self.out,
        )
    }
}

fn nrg_accepts(k: &NormResidGate, input: usize, form: &dyn Stored) -> bool {
    let idx = if k.has_b {
        input
    } else if input == 0 {
        0
    } else {
        input + 1
    };
    k.forms.get(idx).is_some_and(|f| f.name() == form.name())
}

fn nrg_emits(k: &NormResidGate, form: &dyn Stored) -> bool {
    k.out.name() == form.name()
}

fn nrg_needs(k: &NormResidGate) -> Needs {
    Needs {
        lanes: k.lanes,
        group_bytes: if k.warps > 1 { 4 * k.warps as usize } else { 0 },
        group_threads: k.warps as usize * k.lanes,
        ..Needs::default()
    }
}

fn nrg_source(k: &NormResidGate) -> Source {
    let mut body = k.body();
    body.entry = format!("plan_norm_resid_gate_x4_{:x}", body.hash());
    Source::Made(body)
}

fn nrg_launches(k: &NormResidGate, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.rows,
        down: 1,
        threads: k.warps as usize * k.lanes,
    };
    let mut args = vec![step.read(0)];
    if k.has_b {
        args.extend([step.read(1), step.read(2), step.read(3), step.read(4)]);
    } else {
        args.extend([step.read(0), step.read(1), step.read(2), step.read(3)]);
    }
    args.push(step.out());
    args.extend([k.rows.arg(), k.width.arg(), k.eps.arg()]);
    vec![Launch { args, shape }]
}

fn nrg_load(k: &NormResidGate, _: usize) -> Option<Load> {
    let len = k.rows * k.width;
    let mut reads = vec![k.forms[0].bytes(len) as f64];
    if k.has_b {
        reads.push(k.forms[1].bytes(len) as f64);
    }
    reads.extend([
        k.forms[2].bytes(k.width) as f64,
        k.forms[3].bytes(len) as f64,
        k.forms[4].bytes(k.width) as f64,
    ]);
    let threads = k.warps as usize * k.lanes;
    let mut flight = (k.forms[0].element_bytes() + k.forms[3].element_bytes()) * WIDE as f64;
    if k.has_b {
        flight += k.forms[1].element_bytes() * WIDE as f64;
    }
    Some(Load {
        threads: k.rows * threads,
        group: threads,
        group_bytes: if k.warps > 1 {
            (4 * k.warps) as f64
        } else {
            0.0
        },
        trips: 1.0,
        trip: k.body().trip(),
        reads,
        written: k.out.bytes(len) as f64,
        flight,
    })
}

fn match_norm(
    tree: &Tree,
    branch: T,
    shape: &[usize],
    len: usize,
    width: usize,
) -> Option<(T, Option<T>, T, f32)> {
    if tree.root(branch) {
        return None;
    }
    let site: sites::Stage = tree.site(branch)?;
    let (eps, true) = site.rms()? else {
        return None;
    };
    let nw_t = site.operand?.0;
    if site.len != len || site.width != width || tree.node(site.x).shape != shape {
        return None;
    }
    let raw = site.x;
    if !tree.root(raw) {
        let rn = tree.node(raw);
        if rn.term == Term::Stage(Stage::Add)
            && rn.args.len() == 2
            && tree.node(rn.args[0]).shape == shape
            && tree.node(rn.args[1]).shape == shape
        {
            return Some((rn.args[0], Some(rn.args[1]), nw_t, eps));
        }
    }
    Some((raw, None, nw_t, eps))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || node.args.len() != 2 {
        return None;
    }
    let width = *node.shape.last()?;
    let len = tree.elements(at);
    if len == 0 || !width.is_multiple_of(4) || !len.is_multiple_of(4) {
        return None;
    }
    let [a, b] = [node.args[0], node.args[1]];
    let reads = match_pair(tree, a, b, &node.shape, width)
        .or_else(|| match_pair(tree, b, a, &node.shape, width))?;
    let forms = reads.map(|r| plain(tree.node(r).form));
    let out = writable(node.form);
    if !forms.iter().all(|f| float_form(*f)) || !float_form(out) {
        return None;
    }
    let mut drafts = Vec::with_capacity(2);
    if tree.lanes >= 4
        && let Some((ra, rb, nw, eps)) = match_norm(tree, reads[0], &node.shape, len, width)
    {
        let fa = plain(tree.node(ra).form);
        let fb = rb.map_or(fa, |t| plain(tree.node(t).form));
        let fnw = plain(tree.node(nw).form);
        if float_form(fa) && float_form(fb) && float_form(fnw) {
            let max_warps = (1024 / tree.lanes).clamp(1, 32);
            let need_warps = width.div_ceil(tree.lanes * WIDE as usize);
            let warps = if width >= 8192 && tree.lanes <= 32 {
                32
            } else if width >= 4096 && tree.lanes <= 32 {
                16
            } else if width >= 1024 {
                8
            } else {
                4
            }
            .min(need_warps)
            .clamp(1, max_warps) as u32;
            let k = NormResidGate {
                rows: len / width,
                width,
                eps,
                lanes: tree.lanes,
                warps,
                has_b: rb.is_some(),
                forms: [fa, fb, fnw, forms[1], forms[2]],
                out,
            };
            if k.trips() <= MAX_CACHE_TRIPS {
                let mut nreads = vec![ra];
                if let Some(t) = rb {
                    nreads.push(t);
                }
                nreads.extend([nw, reads[1], reads[2]]);
                drafts.push(Draft::new(k, nreads, len).choice(0));
            }
        }
    }
    drafts.push(
        Draft::new(
            ResidGate {
                len,
                width,
                forms,
                out,
            },
            reads,
            len,
        )
        .choice(drafts.len()),
    );
    Some(drafts)
}

tessera_lower::rule!("resid_gate", propose);
