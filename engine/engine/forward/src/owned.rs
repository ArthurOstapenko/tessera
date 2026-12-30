//! Owned attention staging: probe shapes, admission and fallbacks.

use crate::probe::launch_of;
use crate::recipe::ring_chunk;
use crate::variants::{
    Buckets, Variant, bucket_ranks, build_owned, build_split, graph_row_cap, pick_graph,
    row_bucket_capped,
};
use tessera_engine_hooks::{Error, Row};
use tessera_engine_settings::FAST_MAX_ROWS;
use tessera_graph::DimName::{Context, Picks, Rows, Segments};
use tessera_graph::{Graph, Role};
use tessera_lower::module::Target;
use tessera_lower::{Cache, Device, Plan, Wants};
use tessera_run::{PlanSpec, Run, sizer, wanting_batch};

/// Maximum probe plans lowered at once.
const PROBE_BATCH: usize = 32;

/// Prefill/verify row bounds and reserve bytes for staging admission.
fn probe_shapes(
    g: &Graph,
    full: usize,
    (slots, context): (usize, usize),
    device: &Device,
) -> ((usize, usize), (u64, u64)) {
    let chip = &device.platform.arch;
    let at = |r, name| {
        device.knobs.at(
            "batch",
            name,
            &Target {
                rows: r as u64,
                chip,
            },
        )
    };
    let max_k = |name| (0..=slots).filter_map(|r| at(r, name)).max().unwrap_or(0);
    let batch = (0..=slots)
        .map(|r| {
            let rows = at(r, "rows").unwrap_or(FAST_MAX_ROWS);
            let fold = at(r, "tail_fold").unwrap_or(25);
            let hi = rows.saturating_add(rows.saturating_mul(fold) / 100);
            rows.max(hi.min(FAST_MAX_ROWS))
        })
        .max()
        .unwrap_or(FAST_MAX_ROWS);
    let tapped = g.entries[full].outputs.iter().any(|o| o.role == Role::Taps);
    let verify = match max_k("verify_rows") {
        0 if tapped => slots.saturating_mul(65),
        0 => slots,
        kv => kv,
    };
    let reserve = (max_k("reserve_mib") as u64).saturating_mul(1 << 20);
    let held_reserve = (max_k("held_mib") as u64).saturating_mul(1 << 20);
    let ranks = bucket_ranks(device);
    let cap = graph_row_cap(g, slots, context, ring_chunk(g, &device.knobs));
    let bucket_clamped = |raw: usize| {
        let clamped = raw.clamp(1, cap.max(1));
        let bucket = row_bucket_capped(clamped, ranks, cap);
        if bucket <= cap { bucket } else { clamped }
    };
    let prefill = bucket_clamped(batch.max(max_k("probe_rows")));
    ((prefill, bucket_clamped(verify)), (reserve, held_reserve))
}

/// Unsharding limits of owned graphs: element cap, pair switch.
fn whole_of(device: &Device) -> (usize, bool) {
    let knobs = &device.knobs;
    (
        tessera_engine_hooks::own_unshard_elems(knobs),
        tessera_engine_hooks::own_shared(knobs),
    )
}

/// Builds owned graph and stages (or defers) whole attention weights.
fn stage_owned(
    (runtime_base, base, split): (&Graph, &Graph, &Variant),
    full: usize,
    (slots, context, min): (usize, usize, usize),
    device: &Device,
    runner: &mut dyn Run,
    defer: bool,
    buckets: fn(&Device, usize) -> Buckets,
) -> Result<(Variant, bool, Option<Plan>, u64), Error> {
    // Read once, before any owned graph.
    tessera_graph_passes::set_own_sketch(device.knobs.own_sketch(), device.knobs.own_sketch_bare());
    let max_unshard = whole_of(device);
    let fb = || Ok((build_owned(base, min, false, (0, false)), false, None, 0));
    let p = device.division();
    let ranks = p.ranks();
    let is_even = |r: usize| {
        let e = if ranks > 1 { p.rows(r, 0).1 } else { 0 };
        e > 0 && (1..ranks).all(|k| p.rows(r, k).1 == e)
    };
    let r0 = min.max(ranks).next_multiple_of(ranks.max(1));
    if min == 0 || !is_even(r0) {
        return fb();
    }
    let Some(v) = build_owned(base, min, true, max_unshard) else {
        return fb();
    };
    if !v
        .graph
        .weights
        .iter()
        .zip(&base.weights)
        .any(|(w, b)| w.ty.placement != b.ty.placement)
    {
        return Ok((Some(v), false, None, 0));
    }
    let split_own = split
        .as_ref()
        .and_then(|sv| build_owned(&sv.graph, sv.min, true, max_unshard));
    // Probe full KV capacity while keeping dynamic dedicated buffers.
    let full_alloc = device.kept_alloc_rows.map(|_| usize::MAX / 2);
    let probe_dev = device.clone().with_kept_alloc(full_alloc);
    let stateful =
        v.graph.nodes.iter().any(|n| n.op.recurrent()) || ring_chunk(&v.graph, &device.knobs) > 0;
    let ((prefill, verify), reserve) = probe_shapes(&v.graph, full, (slots, context), device);
    let hi = prefill.max(verify);
    if hi < r0 {
        return fb();
    }
    let pos = context.saturating_sub(1) as u32;
    let make_rows = |n: usize| -> Vec<Row> {
        let m = slots.max(1);
        (0..n)
            .map(|i| Row {
                slot: (i % m) as u32,
                token: 0,
                position: pos,
            })
            .collect()
    };
    let upto = &[Context, Segments];
    let bctx = buckets(
        device,
        graph_row_cap(
            &v.graph,
            slots,
            context,
            ring_chunk(&v.graph, &device.knobs),
        ),
    );
    let sizes_for = |rows: &[Row], picks: &[u32]| {
        let (mut sizes, _) = launch_of(rows, picks, slots, context, bctx);
        crate::add_frame_dim(base, &mut sizes);
        sizes
    };
    let mut seed_sz = sizes_for(&make_rows(r0), &[0]);
    seed_sz.iter_mut().for_each(|(k, v)| match *k {
        Rows => *v = r0 as u64,
        Picks => *v = (*v).min(r0 as u64),
        _ => {}
    });
    let Ok(plan) = Cache::default()
        .wanting(&v.graph, full, Wants::ALL, &seed_sz, upto, &probe_dev)
        .map(|(p, _)| p.clone())
    else {
        return fb();
    };
    let delta = if runner.held().total() > 0 {
        runner.held().stage_delta(&plan)
    } else {
        sizer::stage_plan_delta(runner.plan(), &plan)
    };
    let stats = (
        delta,
        sizer::largest_full_weight(base, runner.plan(), &plan, ranks),
    );
    let (mut high, mut kept_ov, mut need) = ([0u64; 5], 0u64, 0u64);
    let mut admit = |p: &Plan| {
        let pp = sizer::plan_parts(p);
        high = std::array::from_fn(|i| high[i].max(pp[i + 1]));
        kept_ov = kept_ov.max(sizer::kept_grow_overlap(runner.plan(), p));
        match sizer::stage_fit_check(runner, stats, high, kept_ov, reserve) {
            Ok(n) => {
                need = need.max(n);
                true
            }
            Err(r) => {
                eprintln!(
                    "tessera: stage_owned skipped: projected={} cap={} delta={} largest={} high={:?} kept_ov={} total={} live_avail={:?}",
                    r.projected,
                    r.cap,
                    r.delta,
                    r.largest,
                    r.high,
                    r.kept_ov,
                    r.total,
                    r.live_avail
                );
                false
            }
        }
    };
    if !admit(&plan) {
        return fb();
    }
    let owned_var = Some(v);
    let variants = (runtime_base, &owned_var, split, &split_own);
    let fb_variants = (runtime_base, &None, split, &None);
    let mut probes = Vec::new();
    let mut r = 1usize;
    while r <= hi {
        let filled = bctx.rows(r);
        r = filled.saturating_add(1);
        let picks: Vec<u32> = (0..filled.min(verify.max(slots).max(1)) as u32).collect();
        let rows = make_rows(filled);
        let peeks = stateful && filled <= bctx.rows(verify);
        for peek in [false, true].into_iter().filter(|&p| !p || peeks) {
            let sized = || {
                let mut sizes = sizes_for(&rows, &picks);
                sizes.extend(peek.then_some((tessera_lower::PEEK, 1)));
                sizes
            };
            let mut sizes = sized();
            let gr = pick_graph(variants, device, !peek, filled, &mut sizes);
            // Agreed threshold can rise, falling back to base or split.
            let mut fb_sz = sized();
            let fb_gr = pick_graph(fb_variants, device, !peek, filled, &mut fb_sz);
            let fell = (!std::ptr::eq(fb_gr, gr)).then_some((fb_gr, fb_sz));
            for (gr, sz) in [(gr, sizes)].into_iter().chain(fell) {
                probes.push(PlanSpec::new(gr, full, Wants::ALL, sz, upto));
            }
        }
    }
    for some in probes.chunks(PROBE_BATCH) {
        let plans = wanting_batch(&mut Cache::default(), some, &probe_dev);
        if !plans.iter().all(|p| p.as_ref().is_ok_and(|p| admit(p))) {
            return fb();
        }
    }
    let staged = match defer {
        true => runner.base().validate_stage(&plan),
        false => runner.stage_weights(&plan),
    };
    match staged {
        Ok(()) => {
            let host_need = need.saturating_sub(runner.held().total());
            Ok((owned_var, true, defer.then_some(plan), host_need))
        }
        Err(tessera_run::Error::OverBudget { planned, budget }) => {
            eprintln!("tessera: stage_owned over_budget: planned={planned} budget={budget}");
            fb()
        }
        Err(tessera_run::Error::Gpu(_)) => fb(),
        Err(e) => Err(e.into()),
    }
}

/// Builds non-attention fallbacks when extra weights exist.
fn fallback_pair(
    own_src: &Graph,
    split: &Variant,
    (own_rows, max_unshard): (usize, (usize, bool)),
    used_attn: bool,
    pending: Option<Plan>,
    host_need: u64,
) -> Option<(Variant, Variant, Option<Plan>, u64)> {
    let has_extra = build_owned(own_src, own_rows.max(1), true, max_unshard).is_some_and(|v| {
        v.graph
            .weights
            .iter()
            .zip(&own_src.weights)
            .any(|(w, b)| w.ty.placement != b.ty.placement)
    });
    if !has_extra {
        return None;
    }
    let ofb = used_attn
        .then(|| build_owned(own_src, own_rows, false, (0, false)))
        .flatten();
    let sfb = split
        .as_ref()
        .zip(ofb.as_ref())
        .and_then(|(sv, _)| build_owned(&sv.graph, sv.min, false, (0, false)));
    Some((ofb, sfb, pending, host_need))
}

/// Split and owned variants with their staged fallback pair.
#[derive(Default)]
pub struct Ranked {
    pub split: Variant,
    pub owned: Variant,
    pub split_owned: Variant,
    pub owned_sync: Option<(Variant, Variant, Option<Plan>, u64)>,
    pub used_attn: bool,
}

/// Builds the split and owned variants and stages owned weights.
pub fn stage_ranked(
    (graph, own_src): (&Graph, &Graph),
    full: usize,
    (slots, context): (usize, usize),
    device: &Device,
    runner: &mut dyn Run,
    buckets: fn(&Device, usize) -> Buckets,
) -> Result<Ranked, Error> {
    let (own_rows, split_rows) = device.knobs.rank_thresholds();
    let split = build_split(own_src, full, split_rows);
    let defer = !runner.device().contains("sizing");
    let at = (slots, context, own_rows);
    let staged = stage_owned(
        (graph, own_src, &split),
        full,
        at,
        device,
        runner,
        defer,
        buckets,
    )?;
    let (owned, used_attn, pending, host_need) = staged;
    let max_unshard = whole_of(device);
    let split_owned = split
        .as_ref()
        .zip(owned.as_ref())
        .and_then(|(sv, _)| build_owned(&sv.graph, sv.min, used_attn, max_unshard));
    let rows = (own_rows, max_unshard);
    let owned_sync = fallback_pair(own_src, &split, rows, used_attn, pending, host_need);
    Ok(Ranked {
        split,
        owned,
        split_owned,
        owned_sync,
        used_attn,
    })
}
