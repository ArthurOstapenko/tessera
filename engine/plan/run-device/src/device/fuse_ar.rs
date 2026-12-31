//! Peephole fusion of adjacent `AllReduce` and residual-add RMS norm steps.

use super::Runner;
use super::split_ar::{SplitPlan, match_cross_add};
use crate::lanes::LaneSync;
use std::collections::HashMap;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::kernels::{AllReduce, GatherRows};
use tessera_lower::{Arg, Extent, Slot, Step};
use tessera_run::fuse::{
    HC_POST, check_add_norm, check_hc_post, check_map_norm_with, check_narrow_add_norm,
    check_narrow_step, io_bf16, rs_aligned, slot_dead_after, slot_overlaps, slot_same, wire,
};
use tessera_run::rank::Sum;
use tessera_run::{AddNorm, Error, HcPostSum};

fn all_reduce_at<'a>(order: &[(usize, Option<usize>, &'a Step)], at: usize) -> Option<&'a Step> {
    let (_, Some(_), step) = order[at] else {
        return None;
    };
    (step.kernel.name() == AllReduce::NAME && step.reads.len() == 1).then_some(step)
}

/// Step `i`'s `u32` arguments, if it has one launch.
fn single_u32s<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    i: usize,
) -> Result<Option<Vec<u32>>, Error> {
    let launches = runner.base.launches(i)?;
    Ok((launches.len() == 1).then(|| launches[0].args.iter().filter_map(Arg::u32).collect()))
}

/// Per-position direct-stage output and `AllReduce` source overrides.
#[derive(Default)]
pub(super) struct DirectPlan {
    writes: HashMap<usize, (Slot, u64)>,
    ar_from: HashMap<usize, u64>,
}

impl DirectPlan {
    pub(super) fn write_subst(&self, at: usize) -> Option<(Slot, u64)> {
        self.writes.get(&at).copied()
    }

    pub(super) fn ar_from(&self, at: usize) -> Option<u64> {
        self.ar_from.get(&at).copied()
    }

    pub(super) fn set_ar_from(&mut self, at: usize, ptr: u64) {
        self.ar_from.insert(at, ptr);
    }
}

/// Runs one crossing step, fusing adjacent add-RMS-norm when legal.
pub(super) fn run_cross<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    sync: &LaneSync,
    split: &SplitPlan,
    direct: &mut DirectPlan,
    at: usize,
    grid: &mut dyn Sum,
) -> Result<Option<(usize, usize)>, tessera_run::rank::Capture> {
    let (_, Some(i), step) = order[at] else {
        return Ok(None);
    };
    if !sync.has_wait(at + 1)
        && direct.write_subst(at + 1).is_none()
        && let Some((next_rel, mut args)) = match_add_norm_pair(runner, order, at, at + 1, false)?
    {
        if let Some(p) = direct.ar_from(at) {
            args.from = p;
        }
        if grid.sum_add_norm(args)? {
            return Ok(Some((1, next_rel)));
        }
    }
    if !sync.has_wait(at + 1)
        && !sync.has_wait(at + 2)
        && direct.write_subst(at + 1).is_none()
        && direct.write_subst(at + 2).is_none()
        && let Some((next_rel, mut args)) = match_narrow_add_norm(runner, order, at)?
    {
        if let Some(p) = direct.ar_from(at) {
            args.from = p;
        }
        if grid.sum_add_norm(args)? {
            return Ok(Some((2, next_rel)));
        }
    }
    if !sync.has_wait(at + 1)
        && direct.write_subst(at + 1).is_none()
        && let Some((next_rel, mut args)) = match_hc_post(runner, order, at)?
    {
        if let Some(p) = direct.ar_from(at) {
            args.from = p;
        }
        if grid.sum_hc_post(args)? {
            return Ok(Some((1, next_rel)));
        }
    }
    if let Some((skip, next_rel, args, redirect)) =
        match_rs_add_norm(runner, order, sync, split, direct, at, grid)?
        && grid.reduce_scatter_add_norm(args)?
    {
        if let Some((gr_at, tmp)) = redirect {
            direct.set_ar_from(gr_at, tmp);
        }
        return Ok(Some((skip, next_rel)));
    }
    if let Some((skip, next_rel, mut args)) =
        match_cross_add(runner, order, sync, direct, at, false)
    {
        if let Some(p) = direct.ar_from(at) {
            args.from = p;
        }
        if grid.sum_add_norm(args)? {
            return Ok(Some((skip, next_rel)));
        }
    }
    if let Some((skip, next_rel, args)) = match_cross_add(runner, order, sync, direct, at, true)
        && grid.reduce_scatter_add_norm(args)?
    {
        return Ok(Some((skip, next_rel)));
    }
    let addr = |s: Slot| runner.slot_ptr(s);
    let from = direct.ar_from(at).unwrap_or_else(|| addr(step.reads[0]));
    if !tessera_run::rank::grid_cross(step, from, addr(step.write), grid)? {
        return Err(tessera_run::rank::Capture::Split(i));
    }
    Ok(None)
}

/// Assigns a collision-free 3-slot direct schedule for `count >= 2` sites.
pub(super) fn direct_slot(idx: usize, count: usize) -> usize {
    if idx + 1 == count { 2 } else { idx % 2 }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Each argument by position, in the device's form.
    pub(super) fn bound(
        &self,
        args: &[Arg],
        sub: Option<(Slot, u64)>,
    ) -> Result<KernelArgs, Error> {
        bind_args(
            args,
            sub,
            |s| self.buffer(s).device_ptr(),
            |k| self.kv.host_ptr(k),
            |kind, s| self.mx4_ptr(kind, s),
            |spec| self.shadow_ptr(spec),
        )
    }
}

/// Binds launch arguments with optional direct-stage output substitution.
pub(super) fn bind_args(
    args: &[Arg],
    subst: Option<(Slot, u64)>,
    dev_ptr: impl Fn(Slot) -> u64,
    host_ptr: impl Fn(Slot) -> u64,
    mx4_ptr: impl Fn(tessera_steps::mx4_kn::Mx4Kind, Slot) -> u64,
    shadow_ptr: impl Fn(&tessera_lower::Fp4ShadowArg) -> u64,
) -> Result<KernelArgs, Error> {
    let mut bound = KernelArgs::new();
    for arg in args {
        match arg {
            Arg::Buffer(slot, Extent::Fixed(skip)) => {
                let ptr = match subst {
                    Some((t, base)) if slot_same(*slot, t) => {
                        base + (slot.at(*skip) - slot.at(0)) as u64
                    }
                    _ => dev_ptr(*slot) + slot.at(*skip) as u64,
                };
                bound.device_ptr(ptr)
            }
            Arg::KeptHost(slot) => bound.device_ptr(host_ptr(*slot)),
            Arg::Mx4Kn(slot) => {
                let ptr = mx4_ptr(tessera_steps::mx4_kn::Mx4Kind::Kn, *slot);
                if ptr == 0 {
                    return Err(tessera_gpukit::Error::Gpu("missing mxfp4_kn weight buffer").into());
                }
                bound.device_ptr(ptr)
            }
            Arg::Mx4Cs(slot) => {
                let ptr = mx4_ptr(tessera_steps::mx4_kn::Mx4Kind::Cs, *slot);
                bound.device_ptr(ptr)
            }
            Arg::Fp4Shadow(spec) => {
                let ptr = shadow_ptr(spec);
                if ptr == 0 {
                    return Err(
                        tessera_gpukit::Error::Gpu("missing fp4 shadow weight buffer").into(),
                    );
                }
                bound.device_ptr(ptr)
            }
            Arg::Value(bytes) => bound.bytes(bytes),
            Arg::Size(_) | Arg::Buffer(..) => return Err(tessera_lower::Error::Unbound.into()),
        };
    }
    Ok(bound)
}

/// Plans epilogue-direct ARX staging across `order` on lane 0.
pub(super) fn plan_direct<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    sync: &LaneSync,
    split: &SplitPlan,
    grid: Option<&dyn Sum>,
) -> Result<DirectPlan, Error> {
    let Some(grid) = grid else {
        return Ok(DirectPlan::default());
    };
    let mut sites: Vec<(usize, usize, Slot, u64, u64)> = Vec::new();
    let plan = &runner.base.plan;
    let mut at = 0usize;
    while at + 1 < order.len() {
        let (_, Some(prev_i), prev) = order[at] else {
            at += 1;
            continue;
        };
        let (_, Some(ar_i), ar) = order[at + 1] else {
            at += 1;
            continue;
        };
        if ar.kernel.name() != AllReduce::NAME
            || ar.reads.len() != 1
            || prev.lane != 0
            || split.lane_of(at + 1, ar) != 0
            || split.wait_for(at + 1).is_some()
            || split.after_wait_for(at).is_some()
            || sync.has_wait(at + 1)
            || runner.resident[prev_i]
            || runner.step_marked[prev_i]
            || runner.step_marked[ar_i]
            || prev.kernel.crosses()
            || prev.kernel.staged().is_some()
            || !prev.also.is_empty()
            || !slot_same(prev.write, ar.reads[0])
            || prev.reads.iter().any(|&r| slot_overlaps(r, prev.write))
            || !slot_dead_after(plan, ar_i, prev.write)
            || runner
                .override_launch(prev_i)
                .is_some_and(|o| !o.is_empty())
        {
            at += 1;
            continue;
        }
        let Some(io_bf16) = io_bf16(ar.reads[0], ar.write) else {
            at += 1;
            continue;
        };
        let Some(ds) = grid.direct_stage(ar.reads[0].bytes(), wire(ar), io_bf16) else {
            at += 1;
            continue;
        };
        if ds.slots < 3 {
            at += 1;
            continue;
        }
        let launches = runner.base.launches(prev_i)?;
        let (mut saw, mut ok) = (false, !launches.is_empty());
        for call in &launches {
            for arg in &call.args {
                if let Arg::Buffer(s, ext) = arg
                    && slot_overlaps(*s, prev.write)
                {
                    if slot_same(*s, prev.write) && matches!(ext, Extent::Fixed(_)) {
                        saw = true;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
        }
        if ok && saw {
            sites.push((at, at + 1, prev.write, ds.base, ds.stride));
            at += 2;
        } else {
            at += 1;
        }
    }
    if sites.len() < 2 {
        return Ok(DirectPlan::default());
    }
    let count = sites.len();
    let mut out = DirectPlan {
        writes: HashMap::with_capacity(count),
        ar_from: HashMap::with_capacity(count),
    };
    for (idx, (prev_at, ar_at, slot, base, stride)) in sites.into_iter().enumerate() {
        let ptr = base + direct_slot(idx, count) as u64 * stride;
        out.writes.insert(prev_at, (slot, ptr));
        out.ar_from.insert(ar_at, ptr);
    }
    Ok(out)
}

/// Matches an `AllReduce` at `ar_at` with an add-RMS-norm at `norm_at`.
pub(super) fn match_add_norm_pair<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    ar_at: usize,
    norm_at: usize,
    split_lane0: bool,
) -> Result<Option<(usize, AddNorm)>, Error> {
    let Some(step) = all_reduce_at(order, ar_at) else {
        return Ok(None);
    };
    let Some(&(next_rel, Some(next_i), next)) = order.get(norm_at) else {
        return Ok(None);
    };
    if !fusable_next(runner, step, next, next_i, split_lane0) {
        return Ok(None);
    }
    let Some(vals) = single_u32s(runner, next_i)? else {
        return Ok(None);
    };
    let ptr = |s: Slot| runner.slot_ptr(s);
    Ok(check_add_norm(&runner.base.plan, step, next_i, next, &vals, ptr).map(|a| (next_rel, a)))
}

// `split_lane0` requires the consumer on the split-phase wait lane.

/// Gates shared by consumers folded into an all-reduce.
pub(super) fn fusable_next<D: Device>(
    runner: &Runner<D>,
    step: &Step,
    next: &Step,
    next_i: usize,
    split_lane0: bool,
) -> bool {
    let lane_ok = if split_lane0 {
        next.lane == 0
    } else {
        next.lane == step.lane
    };
    lane_ok
        && !runner.resident[next_i]
        && !runner.step_marked[next_i]
        && !next.kernel.crosses()
        && next.kernel.staged().is_none()
        && !runner.has_override(next_i)
}

/// Matches an `AllReduce` followed by `narrow` (F32->BF16) and add-RMS-norm.
pub(super) fn match_narrow_add_norm<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    at: usize,
) -> Result<Option<(usize, AddNorm)>, Error> {
    let Some(step) = all_reduce_at(order, at) else {
        return Ok(None);
    };
    let Some(&(_, Some(nar_i), nar)) = order.get(at + 1) else {
        return Ok(None);
    };
    let Some(&(next_rel, Some(next_i), next)) = order.get(at + 2) else {
        return Ok(None);
    };
    if !fusable_next(runner, step, nar, nar_i, false)
        || !fusable_next(runner, step, next, next_i, false)
    {
        return Ok(None);
    }
    let Some(vals) = single_u32s(runner, next_i)? else {
        return Ok(None);
    };
    let ptr = |s: Slot| runner.slot_ptr(s);
    Ok(
        check_narrow_add_norm(&runner.base.plan, step, nar_i, next_i, &vals, ptr)
            .map(|a| (next_rel, a)),
    )
}

/// Matches `ReduceScatter` with optional `narrow` and add-RMS-norm.
#[allow(clippy::type_complexity)]
fn match_rs_add_norm<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    sync: &LaneSync,
    split: &SplitPlan,
    direct: &DirectPlan,
    at: usize,
    grid: &dyn Sum,
) -> Result<Option<(usize, usize, AddNorm, Option<(usize, u64)>)>, Error> {
    let (_, Some(_), step) = order[at] else {
        return Ok(None);
    };
    let plan = &runner.base.plan;
    if !rs_aligned(plan, step) {
        return Ok(None);
    }
    let can = |skip: usize| -> Option<Vec<(usize, usize, &Step)>> {
        let mut out = Vec::with_capacity(skip);
        for k in 1..=skip {
            if sync.has_wait(at + k) || direct.write_subst(at + k).is_some() {
                return None;
            }
            let &(rel, Some(idx), st) = order.get(at + k)? else {
                return None;
            };
            if !fusable_next(runner, step, st, idx, false) {
                return None;
            }
            out.push((rel, idx, st));
        }
        Some(out)
    };
    let redirect = |skip: usize, out_slot: Slot| -> Option<(usize, u64)> {
        let gr_at = at + skip + 1;
        if (!split.is_send(gr_at) && sync.has_wait(gr_at)) || direct.ar_from(gr_at).is_some() {
            return None;
        }
        let &(_, Some(gr_i), gr) = order.get(gr_at)? else {
            return None;
        };
        if gr.kernel.name() != GatherRows::NAME
            || (gr.lane != step.lane && split.lane_of(gr_at, gr) != step.lane)
            || gr.reads.len() != 1
            || !slot_same(gr.reads[0], out_slot)
            || runner.resident[gr_i]
            || runner.step_marked[gr_i]
            || runner.has_override(gr_i)
            || !slot_dead_after(plan, gr_i, out_slot)
        {
            return None;
        }
        grid.rs_scratch(out_slot.bytes()).map(|tmp| (gr_at, tmp))
    };
    let ptr = |s: Slot| runner.slot_ptr(s);
    let u32s = |idx: usize| single_u32s(runner, idx);
    let try_map = |skip: usize,
                   ar_val: (Slot, bool),
                   add_i: usize,
                   norm: (usize, usize, &Step),
                   vals: &[u32]| {
        if let Some(a) = check_map_norm_with(plan, step, ar_val, add_i, norm.1, vals, None, ptr) {
            return Some((skip, norm.0, a, None));
        }
        let (gr_at, tmp) = redirect(skip, norm.2.write)?;
        let a = check_map_norm_with(plan, step, ar_val, add_i, norm.1, vals, Some(tmp), ptr)?;
        Some((skip, norm.0, a, Some((gr_at, tmp))))
    };
    if let Some(tail) = can(1)
        && let Some(vals) = u32s(tail[0].1)?
        && let Some(args) = check_add_norm(plan, step, tail[0].1, tail[0].2, &vals, ptr)
    {
        return Ok(Some((1, tail[0].0, args, None)));
    }
    if let Some(tail) = can(2)
        && let Some(vals) = u32s(tail[1].1)?
    {
        if let Some(args) = check_narrow_add_norm(plan, step, tail[0].1, tail[1].1, &vals, ptr) {
            return Ok(Some((2, tail[1].0, args, None)));
        }
        if let Some(hit) = try_map(2, (step.write, false), tail[0].1, tail[1], &vals) {
            return Ok(Some(hit));
        }
    }
    if let Some(tail) = can(3)
        && let Some(vals) = u32s(tail[2].1)?
        && let Some(nar) = check_narrow_step(plan, step, tail[0].1)
        && let Some(hit) = try_map(3, (nar, true), tail[1].1, tail[2], &vals)
    {
        return Ok(Some(hit));
    }
    Ok(None)
}

/// Matches an `AllReduce` followed by an Intel hyper-connection post-mix.
pub(super) fn match_hc_post<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    at: usize,
) -> Result<Option<(usize, HcPostSum)>, Error> {
    let Some(step) = all_reduce_at(order, at) else {
        return Ok(None);
    };
    let Some(&(next_rel, Some(next_i), next)) = order.get(at + 1) else {
        return Ok(None);
    };
    if next.kernel.name() != HC_POST || !fusable_next(runner, step, next, next_i, false) {
        return Ok(None);
    }
    let Some(vals) = single_u32s(runner, next_i)? else {
        return Ok(None);
    };
    let ptr = |s: Slot| runner.slot_ptr(s);
    Ok(check_hc_post(&runner.base.plan, step, next_i, next, &vals, ptr).map(|a| (next_rel, a)))
}
