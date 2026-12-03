//! Fused RMS norm, table gather multiply, and weighted mix kernel.

use tessera_codegen::prelude::*;
use tessera_graph::{Op, Select, Stage};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, ToArg, Tree,
};

const WIDE: u32 = 4;

tessera_lower::knob_table! {
    kernel "rms_gather_mix";
    warps, knob 1..=32, dynamic;
    cache_trips = 8, knob 0..=16;
    min_rows, knob 1..=256, dynamic;
}

/// Sums per-warp totals across all warps in a block.
#[kernel]
fn block_reduce(acc: f32, #[build] lanes: u32, #[build] warps: u32) -> f32 {
    let mut red = shared::<f32>(warps);
    if lane() == 0 {
        red[lid() / lanes] = acc;
    }
    barrier();
    let mut tot = 0.0f32;
    for wi in 0..warps {
        tot += red[wi];
    }
    barrier();
    tot
}

/// Fused per-expert RMS norm, expert-table gather multiply, and weighted mix.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn rms_gather_mix(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(t_form)] table: Buf<Dyn>,
    ids: Buf<U32>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    outer: u32,
    count: u32,
    inner: u32,
    table_rows: u32,
    first: u32,
    eps: f32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] t_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
    #[build] use_cache: bool,
    #[build] trips: u32,
    #[build] trip_cap: u32,
    #[build] cache_slots: usize,
    #[build] exact: bool,
) {
    let group_w = warps * lanes;
    let o = gid() / group_w;
    if o >= outer {
        return;
    }
    let tid = lid();
    let out_base = o as u64 * inner as u64;
    if use_cache {
        let mut acc = local::<f32>(cache_slots);
        let mut vals = local::<f32>(cache_slots);
        for t in (0..trips).unroll(trip_cap) {
            let idx = (t * WIDE) as usize;
            acc[idx] = 0.0f32;
            acc[idx + 1] = 0.0f32;
            acc[idx + 2] = 0.0f32;
            acc[idx + 3] = 0.0f32;
        }
        for e in 0..count {
            let pick = (o * count + e) as u64;
            let id = ids[pick];
            if id >= first && id - first < table_rows {
                let local_id = id - first;
                let row_off = pick * inner as u64;
                let mut sq = 0.0f32;
                for t in (0..trips).unroll(trip_cap) {
                    let col = tid * WIDE + t * (group_w * WIDE);
                    if exact || col < inner {
                        let v = x.load4(row_off + col as u64);
                        let idx = (t * WIDE) as usize;
                        vals[idx] = v.x;
                        vals[idx + 1] = v.y;
                        vals[idx + 2] = v.z;
                        vals[idx + 3] = v.w;
                        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                    }
                }
                sq = sum32(sq);
                let tot = if warps > 1 {
                    block_reduce(sq, lanes, warps)
                } else {
                    sq
                };
                let scale = rsqrt(tot / inner as f32 + eps) * w[pick];
                let tbl_off = local_id as u64 * inner as u64;
                for t in (0..trips).unroll(trip_cap) {
                    let col = tid * WIDE + t * (group_w * WIDE);
                    if exact || col < inner {
                        let g = table.load4(tbl_off + col as u64);
                        let idx = (t * WIDE) as usize;
                        acc[idx] += vals[idx] * scale * g.x;
                        acc[idx + 1] += vals[idx + 1] * scale * g.y;
                        acc[idx + 2] += vals[idx + 2] * scale * g.z;
                        acc[idx + 3] += vals[idx + 3] * scale * g.w;
                    }
                }
            }
        }
        for t in (0..trips).unroll(trip_cap) {
            let col = tid * WIDE + t * (group_w * WIDE);
            if exact || col < inner {
                let idx = (t * WIDE) as usize;
                out.store4(
                    out_base + col as u64,
                    F32x4::new(acc[idx], acc[idx + 1], acc[idx + 2], acc[idx + 3]),
                );
            }
        }
    } else {
        let mut wrote = 0u32;
        for e in 0..count {
            let pick = (o * count + e) as u64;
            let id = ids[pick];
            if id >= first && id - first < table_rows {
                let local_id = id - first;
                let row_off = pick * inner as u64;
                let mut sq = 0.0f32;
                for col in (tid * WIDE..inner).by(group_w * WIDE) {
                    let v = x.load4(row_off + col as u64);
                    sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
                sq = sum32(sq);
                let tot = if warps > 1 {
                    block_reduce(sq, lanes, warps)
                } else {
                    sq
                };
                let scale = rsqrt(tot / inner as f32 + eps) * w[pick];
                let tbl_off = local_id as u64 * inner as u64;
                for col in (tid * WIDE..inner).by(group_w * WIDE) {
                    let v = x.load4(row_off + col as u64);
                    let g = table.load4(tbl_off + col as u64);
                    let add = F32x4::new(
                        v.x * scale * g.x,
                        v.y * scale * g.y,
                        v.z * scale * g.z,
                        v.w * scale * g.w,
                    );
                    let out_off = out_base + col as u64;
                    if wrote == 0u32 {
                        out.store4(out_off, add);
                    } else {
                        let prev = out.load4(out_off);
                        out.store4(
                            out_off,
                            F32x4::new(
                                prev.x + add.x,
                                prev.y + add.y,
                                prev.z + add.z,
                                prev.w + add.w,
                            ),
                        );
                    }
                }
                wrote = 1u32;
            }
        }
        if wrote == 0u32 {
            for col in (tid * WIDE..inner).by(group_w * WIDE) {
                out.store4(out_base + col as u64, F32x4::zero());
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rms_gather_mix",
    sizes = [self.outer, self.count, self.inner],
    work = self.outer * self.count * self.inner * 6,
    accepts = rgm_accepts,
    emits = rgm_emits,
    needs = rgm_needs(self),
    source = rgm_source(self),
    launches = rgm_launches,
    load = rgm_load,
    load_key = tessera_lower::load_key((
        self.outer,
        self.count,
        self.inner,
        self.table_rows,
        self.eps.to_bits(),
        self.lanes,
        self.warps,
        self.cache_trips,
        (
            self.x_form.name(),
            self.t_form.name(),
            self.w_form.name(),
            self.o_form.name(),
        ),
    )),
)]
struct RmsGatherMix {
    outer: usize,
    count: usize,
    inner: usize,
    table_rows: usize,
    first: usize,
    eps: f32,
    lanes: usize,
    warps: u32,
    cache_trips: u32,
    x_form: &'static dyn Stored,
    t_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    o_form: &'static dyn Stored,
}

impl RmsGatherMix {
    fn trips(&self) -> u32 {
        let stride = self.warps as usize * self.lanes * WIDE as usize;
        self.inner.div_ceil(stride) as u32
    }

    fn use_cache(&self) -> bool {
        self.cache_trips > 0 && self.trips() <= self.cache_trips
    }

    fn exact(&self) -> bool {
        let stride = self.warps as usize * self.lanes * WIDE as usize;
        self.inner.is_multiple_of(stride)
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        let use_cache = self.use_cache();
        let trips = if use_cache { self.trips() } else { 1 };
        let cache_slots = (trips * WIDE) as usize;
        rms_gather_mix_ir(
            self.lanes as u32,
            self.warps,
            self.x_form,
            self.t_form,
            self.w_form,
            self.o_form,
            use_cache,
            trips,
            trips,
            cache_slots,
            self.exact(),
        )
    }
}

fn rgm_accepts(k: &RmsGatherMix, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.t_form.name(),
        2 => form.name() == "u32",
        3 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn rgm_emits(k: &RmsGatherMix, form: &dyn Stored) -> bool {
    form.name() == k.o_form.name()
}

fn rgm_needs(k: &RmsGatherMix) -> Needs {
    Needs {
        lanes: k.lanes,
        group_bytes: if k.warps > 1 { 4 * k.warps as usize } else { 0 },
        group_threads: k.warps as usize * k.lanes,
        ..Needs::default()
    }
}

fn rgm_source(k: &RmsGatherMix) -> Source {
    let mut body = k.body();
    body.entry = format!("plan_rms_gather_mix_{:x}", body.hash());
    Source::Made(body)
}

fn rgm_launches(k: &RmsGatherMix, step: &Step) -> Vec<Launch> {
    let body = k.body();
    let scalar = |name: &str| match name {
        "outer" => k.outer.arg(),
        "count" => k.count.arg(),
        "inner" => k.inner.arg(),
        "table_rows" => k.table_rows.arg(),
        "first" => k.first.arg(),
        "eps" => k.eps.arg(),
        other => panic!("rms_gather_mix has no field `{other}`"),
    };
    let shape = Shape::Grid {
        across: k.outer,
        down: 1,
        threads: k.warps as usize * k.lanes,
    };
    vec![Launch::of(&body, step, false, &scalar, shape)]
}

fn rgm_load(k: &RmsGatherMix, _: usize) -> Option<Load> {
    let cached = k.use_cache();
    let x_bytes = k.x_form.bytes(k.outer * k.count * k.inner) as f64;
    let tbl_rows = (k.outer * k.count).min(k.table_rows);
    let t_bytes = k.t_form.bytes(tbl_rows * k.inner) as f64;
    let id_bytes = (4 * k.outer * k.count) as f64;
    let w_bytes = k.w_form.bytes(k.outer * k.count) as f64;
    let mut reads = vec![x_bytes, t_bytes, id_bytes, w_bytes];
    if !cached {
        reads.push(x_bytes);
    }
    let threads = k.warps as usize * k.lanes;
    Some(Load {
        threads: k.outer * threads,
        group: threads,
        group_bytes: if k.warps > 1 {
            (4 * k.warps) as f64
        } else {
            0.0
        },
        trips: (k.count * k.trips() as usize) as f64,
        trip: k.body().trip(),
        reads,
        written: k.o_form.bytes(k.outer * k.inner) as f64,
        flight: (k.x_form.element_bytes() + k.t_form.element_bytes()) * WIDE as f64,
    })
}

pub(super) fn is_plain_float(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16" | "f16")
}

/// Matches `rms(x)` paired with `gather(table, ids)` in either order.
pub(super) fn match_pair(
    tree: &Tree,
    a: T,
    b: T,
    shape: &[usize],
) -> Option<(T, f32, T, T, usize)> {
    let try_one = |rms_t: T, gather_t: T| -> Option<(T, f32, T, T, usize)> {
        if tree.root(rms_t) || tree.root(gather_t) {
            return None;
        }
        let rms = tree.node(rms_t);
        let Term::Stage(Stage::Rms { eps }) = rms.term else {
            return None;
        };
        let x = *rms.args.first()?;
        if tree.node(x).shape != shape {
            return None;
        }
        let gather = tree.node(gather_t);
        if gather.term != Term::Op(Op::Select(Select::Gather)) {
            return None;
        }
        let (table, ids) = (*gather.args.first()?, *gather.args.get(1)?);
        if matches!(tree.node(table).term, Term::Op(Op::Append(_))) {
            return None;
        }
        let table_rows = *tree.node(table).shape.first()?;
        Some((x, eps, table, ids, table_rows))
    };
    try_one(a, b).or_else(|| try_one(b, a))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes < 4 {
        return None;
    }
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let (scaled, w) = (*node.args.first()?, *node.args.get(1)?);
    if tree.root(scaled) {
        return None;
    }
    let mul = tree.node(scaled);
    if mul.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let shape = &mul.shape;
    let axis = axis as usize;
    if axis + 1 >= shape.len() {
        return None;
    }
    let outer: usize = shape[..axis].iter().product();
    let count = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    if outer == 0 || count == 0 || inner < WIDE as usize || !inner.is_multiple_of(WIDE as usize) {
        return None;
    }
    if tree.elements(w) != outer * count || tree.elements(at) != outer * inner {
        return None;
    }
    let target = tessera_lower::module::Target {
        rows: outer as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    if outer < tune.min_rows(|| count) {
        return super::rms_scale_mix::propose_small(
            tree,
            at,
            [mul.args[0], mul.args[1]],
            shape,
            outer,
            count,
            inner,
            w,
        );
    }
    let (x, eps, table, ids, table_rows) = match_pair(tree, mul.args[0], mul.args[1], shape)?;
    if table_rows == 0
        || tree.elements(table) != table_rows * inner
        || tree.elements(ids) != outer * count
        || tree.node(ids).form.name() != "u32"
    {
        return None;
    }
    let (xf, tf, wf) = (tree.node(x).form, tree.node(table).form, tree.node(w).form);
    if !is_plain_float(xf) || !is_plain_float(tf) || !is_plain_float(wf) {
        return None;
    }
    let (x_form, t_form, w_form) = (plain(xf), plain(tf), plain(wf));
    let o_form = writable(node.form);
    let max_warps = (1024 / tree.lanes).clamp(1, 32);
    let default_warps = if inner >= 4096 && tree.lanes <= 32 {
        16
    } else if inner >= 1024 {
        8
    } else {
        4
    }
    .min(max_warps);
    let warps = tune.warps(|| default_warps).min(max_warps) as u32;
    let cache_trips = tune.cache_trips() as u32;
    let first = tree.share(table).and_then(|s| s.first_axis0()).unwrap_or(0);
    let kernel = RmsGatherMix {
        outer,
        count,
        inner,
        table_rows,
        first,
        eps,
        lanes: tree.lanes,
        warps,
        cache_trips,
        x_form,
        t_form,
        w_form,
        o_form,
    };
    if !kernel.use_cache() && o_form.name() != "f32" {
        return None;
    }
    Some(vec![Draft::new(kernel, [x, table, ids, w], outer * inner)])
}

tessera_lower::rule!("rms_gather_mix", propose);
