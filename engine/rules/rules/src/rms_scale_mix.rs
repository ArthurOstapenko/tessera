//! Two-step RMS norm, scale multiply, and mix for small batches.

use super::rms_gather_mix::is_plain_float;
use tessera_codegen::prelude::*;
use tessera_graph::Stage;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, ToArg, Tree,
};

const WIDE: u32 = 4;

tessera_lower::knob_table! {
    kernel "rms_scale_mix";
    scale_warps, knob 1..=32, dynamic;
    mix_warps = 2, knob 1..=16;
    max_rows, knob 0..=256, dynamic;
}

/// Computes `rsqrt(mean(x^2) + eps) * w` per expert row.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn rms_mix_scales(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    mut out: BufMut<F32>,
    rows: u32,
    inner: u32,
    eps: f32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] trips: u32,
    #[build] exact: bool,
) {
    let group_w = warps * lanes;
    let row = gid() / group_w;
    if row >= rows {
        return;
    }
    let tid = lid();
    let base = row as u64 * inner as u64;
    let mut sq = 0.0f32;
    for t in (0..trips).unroll(trips) {
        let col = tid * WIDE + t * (group_w * WIDE);
        if exact || col < inner {
            let v = x.load4(base + col as u64);
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    sq = sum32(sq);
    if warps > 1 {
        let mut red = shared::<f32>(warps);
        if lane() == 0 {
            red[tid / lanes] = sq;
        }
        barrier();
        if tid == 0 {
            let mut tot = 0.0f32;
            for wi in 0..warps {
                tot += red[wi];
            }
            out[row as u64] = rsqrt(tot / inner as f32 + eps) * w[row as u64];
        }
    } else {
        if tid == 0 {
            out[row as u64] = rsqrt(sq / inner as f32 + eps) * w[row as u64];
        }
    }
}

/// Applies precomputed row scales and per-element scales, then mixes experts.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn rms_scale_mix(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(s_form)] scale: Buf<Dyn>,
    row_scales: Buf<F32>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    outer: u32,
    count: u32,
    inner: u32,
    bpr: u32,
    #[build] group_w: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
    #[build] exact: bool,
) {
    let blk = gid() / group_w;
    let o = blk / bpr;
    if o >= outer {
        return;
    }
    let col = ((blk - o * bpr) * group_w + lid()) * WIDE;
    if !exact && col >= inner {
        return;
    }
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    for e in 0..count {
        let pick = (o * count + e) as u64;
        let rs = row_scales[pick];
        let off = pick * inner as u64 + col as u64;
        let vx = x.load4(off);
        let vs = scale.load4(off);
        a0 += vx.x * vs.x * rs;
        a1 += vx.y * vs.y * rs;
        a2 += vx.z * vs.z * rs;
        a3 += vx.w * vs.w * rs;
    }
    out.store4(
        o as u64 * inner as u64 + col as u64,
        F32x4::new(a0, a1, a2, a3),
    );
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rms_mix_scales",
    sizes = [self.rows, self.inner],
    work = self.rows * self.inner * 2,
    accepts = scales_accepts,
    emits = form.name() == "f32",
    needs = scales_needs(self),
    source = made_source(self.body(), "plan_rms_mix_scales"),
    launches = scales_launches,
    load = scales_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.inner,
        self.eps.to_bits(),
        self.lanes,
        self.warps,
        self.x_form.name(),
        self.w_form.name(),
    )),
)]
struct RmsMixScales {
    rows: usize,
    inner: usize,
    eps: f32,
    lanes: usize,
    warps: u32,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
}

impl RmsMixScales {
    fn trips(&self) -> u32 {
        let stride = self.warps as usize * self.lanes * WIDE as usize;
        self.inner.div_ceil(stride) as u32
    }

    fn exact(&self) -> bool {
        let stride = self.warps as usize * self.lanes * WIDE as usize;
        self.inner.is_multiple_of(stride)
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        rms_mix_scales_ir(
            self.lanes as u32,
            self.warps,
            self.x_form,
            self.w_form,
            self.trips(),
            self.exact(),
        )
    }
}

fn made_source(mut body: tessera_codegen::ir::Body, prefix: &str) -> Source {
    body.entry = format!("{prefix}_{:x}", body.hash());
    Source::Made(body)
}

fn scales_accepts(k: &RmsMixScales, input: usize, form: &dyn Stored) -> bool {
    matches!(
        (input, form.name()),
        (0, n) if n == k.x_form.name()
    ) || matches!(
        (input, form.name()),
        (1, n) if n == k.w_form.name()
    )
}

fn scales_needs(k: &RmsMixScales) -> Needs {
    Needs {
        lanes: k.lanes,
        group_bytes: if k.warps > 1 { 4 * k.warps as usize } else { 0 },
        group_threads: k.warps as usize * k.lanes,
        ..Needs::default()
    }
}

fn scales_launches(k: &RmsMixScales, step: &Step) -> Vec<Launch> {
    let body = k.body();
    let grid = Shape::Grid {
        across: k.rows,
        down: 1,
        threads: k.warps as usize * k.lanes,
    };
    vec![Launch::of(
        &body,
        step,
        false,
        &|name| match name {
            "rows" => k.rows.arg(),
            "inner" => k.inner.arg(),
            "eps" => k.eps.arg(),
            other => panic!("rms_mix_scales has no field `{other}`"),
        },
        grid,
    )]
}

fn scales_load(k: &RmsMixScales, _: usize) -> Option<Load> {
    let threads = k.warps as usize * k.lanes;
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
        reads: vec![
            k.x_form.bytes(k.rows * k.inner) as f64,
            k.w_form.bytes(k.rows) as f64,
        ],
        written: (4 * k.rows) as f64,
        flight: k.x_form.element_bytes() * WIDE as f64,
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rms_scale_mix",
    sizes = [self.outer, self.count, self.inner],
    work = self.outer * self.count * self.inner * 3,
    accepts = mix_accepts,
    emits = form.name() == self.o_form.name(),
    needs = Needs { group_threads: self.group, ..Needs::default() },
    source = made_source(self.body(), "plan_rms_scale_mix"),
    launches = mix_launches,
    load = mix_load,
    load_key = tessera_lower::load_key((
        self.outer,
        self.count,
        self.inner,
        self.group,
        self.x_form.name(),
        self.s_form.name(),
        self.o_form.name(),
    )),
)]
struct RmsScaleMix {
    outer: usize,
    count: usize,
    inner: usize,
    group: usize,
    x_form: &'static dyn Stored,
    s_form: &'static dyn Stored,
    o_form: &'static dyn Stored,
}

impl RmsScaleMix {
    fn bpr(&self) -> usize {
        self.inner.div_ceil(self.group * WIDE as usize)
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        let exact = self.inner.is_multiple_of(self.group * WIDE as usize);
        rms_scale_mix_ir(
            self.group as u32,
            self.x_form,
            self.s_form,
            self.o_form,
            exact,
        )
    }
}

fn mix_accepts(k: &RmsScaleMix, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.s_form.name(),
        2 => form.name() == "f32",
        _ => false,
    }
}

fn mix_launches(k: &RmsScaleMix, step: &Step) -> Vec<Launch> {
    let body = k.body();
    let bpr = k.bpr();
    let grid = Shape::Grid {
        across: k.outer * bpr,
        down: 1,
        threads: k.group,
    };
    vec![Launch::of(
        &body,
        step,
        false,
        &|name| match name {
            "outer" => k.outer.arg(),
            "count" => k.count.arg(),
            "inner" => k.inner.arg(),
            "bpr" => bpr.arg(),
            other => panic!("rms_scale_mix has no field `{other}`"),
        },
        grid,
    )]
}

fn mix_load(k: &RmsScaleMix, _: usize) -> Option<Load> {
    let elems = k.outer * k.count * k.inner;
    Some(Load {
        threads: k.outer * k.bpr() * k.group,
        group: k.group,
        group_bytes: 0.0,
        trips: k.count as f64,
        trip: k.body().trip(),
        reads: vec![
            k.x_form.bytes(elems) as f64,
            k.s_form.bytes(elems) as f64,
            (4 * k.outer * k.count) as f64,
        ],
        written: k.o_form.bytes(k.outer * k.inner) as f64,
        flight: (k.x_form.element_bytes() + k.s_form.element_bytes()) * WIDE as f64,
    })
}

/// Matches `rms(x)` paired with an already-materialized `scale` tensor.
fn match_rms_scale(tree: &Tree, args: [T; 2], shape: &[usize]) -> Option<(T, f32, T)> {
    let try_one = |rms_t: T, scale_t: T| -> Option<(T, f32, T)> {
        if tree.root(rms_t) {
            return None;
        }
        let rms = tree.node(rms_t);
        let Term::Stage(Stage::Rms { eps }) = rms.term else {
            return None;
        };
        let x = *rms.args.first()?;
        if tree.node(x).shape != shape || tree.node(scale_t).shape != shape {
            return None;
        }
        Some((x, eps, scale_t))
    };
    try_one(args[0], args[1]).or_else(|| try_one(args[1], args[0]))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn propose_small(
    tree: &Tree,
    at: T,
    mul_args: [T; 2],
    shape: &[usize],
    outer: usize,
    count: usize,
    inner: usize,
    w: T,
) -> Option<Vec<Draft>> {
    let (x, eps, scale) = match_rms_scale(tree, mul_args, shape)?;
    let (xf, sf, wf) = (tree.node(x).form, tree.node(scale).form, tree.node(w).form);
    if !is_plain_float(xf) || !is_plain_float(sf) || !is_plain_float(wf) {
        return None;
    }
    let target = tessera_lower::module::Target {
        rows: outer as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    let max_rows = tune.max_rows(|| count.saturating_sub(1));
    if max_rows == 0 || outer > max_rows {
        return None;
    }
    let max_warps = (1024 / tree.lanes).clamp(1, 32);
    let default_scale_warps = if inner >= 1024 { 8 } else { 4 }.min(max_warps);
    let scale_warps = tune.scale_warps(|| default_scale_warps).min(max_warps) as u32;
    let mix_group = (tune.mix_warps().min(max_warps) * tree.lanes).clamp(tree.lanes, 1024);
    let (x_form, s_form, w_form, o_form) = (
        plain(xf),
        plain(sf),
        plain(wf),
        writable(tree.node(at).form),
    );
    let scales = RmsMixScales {
        rows: outer * count,
        inner,
        eps,
        lanes: tree.lanes,
        warps: scale_warps,
        x_form,
        w_form,
    };
    let mix = RmsScaleMix {
        outer,
        count,
        inner,
        group: mix_group,
        x_form,
        s_form,
        o_form,
    };
    Some(vec![
        Draft::new(scales, [Read::Node(x), Read::Node(w)], outer * count),
        Draft::new(
            mix,
            [Read::Node(x), Read::Node(scale), Read::Draft(0)],
            outer * inner,
        ),
    ])
}
