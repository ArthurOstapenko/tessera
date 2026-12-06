//! Peephole fusion of adjacent `AllReduce` and residual-add RMS norm steps.

use super::Runner;
use super::split_ar::SplitPlan;
use crate::lanes::LaneSync;
use std::collections::HashMap;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::kernels::AllReduce;
use tessera_lower::{Arg, Extent, Plan, Slot, Step};
use tessera_run::rank::{Sum, wire};
use tessera_run::{AddNorm, Error};

pub(super) fn slot_overlaps(a: Slot, b: Slot) -> bool {
    a.buffer == b.buffer && a.start() < b.start() + b.bytes() && b.start() < a.start() + a.bytes()
}

pub(super) fn slot_same(a: Slot, b: Slot) -> bool {
    a.buffer == b.buffer && a.offset == b.offset && a.len == b.len && a.form.name() == b.form.name()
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
}

/// Runs one crossing step, fusing adjacent add-RMS-norm when legal.
pub(super) fn run_cross<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    sync: &LaneSync,
    direct: &DirectPlan,
    at: usize,
    grid: &mut dyn Sum,
) -> Result<Option<usize>, tessera_run::rank::Capture> {
    let (_, Some(i), step) = order[at] else {
        return Ok(None);
    };
    if !sync.has_wait(at + 1)
        && direct.write_subst(at + 1).is_none()
        && let Some((next_rel, mut args)) = match_add_norm(runner, order, at)?
    {
        if let Some(p) = direct.ar_from(at) {
            args.from = p;
        }
        if grid.sum_add_norm(args)? {
            return Ok(Some(next_rel));
        }
    }
    let addr = |s: Slot| runner.buffer(s).device_ptr() + s.at(0) as u64;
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

/// Binds launch arguments with optional direct-stage output substitution.
pub(super) fn bind_args(
    args: &[Arg],
    subst: Option<(Slot, u64)>,
    dev_ptr: impl Fn(Slot) -> u64,
    host_ptr: impl Fn(Slot) -> u64,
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
        let io_bf16 = match (ar.reads[0].form.name(), ar.write.form.name()) {
            ("bf16", "bf16") => true,
            ("f32", "f32") => false,
            _ => {
                at += 1;
                continue;
            }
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

fn range_overlaps(live: &[(usize, usize)], slot: Slot, buf: u32) -> bool {
    if slot.buffer != buf {
        return false;
    }
    let (lo, hi) = (slot.start(), slot.start() + slot.bytes());
    live.iter().any(|&(a, b)| a < hi && lo < b)
}

fn subtract_slot(live: &mut Vec<(usize, usize)>, slot: Slot, buf: u32) {
    if slot.buffer != buf {
        return;
    }
    let (lo, hi) = (slot.start(), slot.start() + slot.bytes());
    let mut next = Vec::with_capacity(live.len() + 1);
    for &(a, b) in live.iter() {
        if hi <= a || lo >= b {
            next.push((a, b));
        } else {
            if a < lo {
                next.push((a, lo));
            }
            if hi < b {
                next.push((hi, b));
            }
        }
    }
    *live = next;
}

pub(super) fn slot_dead_after(plan: &Plan, after: usize, target: Slot) -> bool {
    let buf = target.buffer;
    let mut live = vec![(target.start(), target.start() + target.bytes())];
    let cur = &plan.steps[after];
    subtract_slot(&mut live, cur.write, buf);
    for &w in &cur.also {
        subtract_slot(&mut live, w, buf);
    }
    if live.is_empty() {
        return true;
    }
    for (off, s) in plan.steps[after + 1..].iter().enumerate() {
        let idx = after + 1 + off;
        for &(before, ref copy) in &plan.staged {
            if before == idx && copy.reads.iter().any(|&r| range_overlaps(&live, r, buf)) {
                return false;
            }
        }
        if s.reads.iter().any(|&r| range_overlaps(&live, r, buf)) {
            return false;
        }
        subtract_slot(&mut live, s.write, buf);
        for &w in &s.also {
            subtract_slot(&mut live, w, buf);
        }
        if live.is_empty() {
            return true;
        }
    }
    !plan
        .outputs
        .iter()
        .any(|o| range_overlaps(&live, o.slot, buf))
        && !plan
            .kept
            .iter()
            .any(|&(_, k)| range_overlaps(&live, k, buf))
}

/// Matches an `AllReduce` followed by a compatible add-RMS-norm step.
pub(super) fn match_add_norm<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    at: usize,
) -> Result<Option<(usize, AddNorm)>, Error> {
    match_add_norm_pair(runner, order, at, at + 1, false)
}

/// Matches an `AllReduce` at `ar_at` with an add-RMS-norm at `norm_at`.
pub(super) fn match_add_norm_pair<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    runner: &Runner<D>,
    order: &[(usize, Option<usize>, &Step)],
    ar_at: usize,
    norm_at: usize,
    split_lane0: bool,
) -> Result<Option<(usize, AddNorm)>, Error> {
    let (_, Some(_), step) = order[ar_at] else {
        return Ok(None);
    };
    if step.kernel.name() != AllReduce::NAME || step.reads.len() != 1 {
        return Ok(None);
    }
    let Some(&(next_rel, Some(next_i), next)) = order.get(norm_at) else {
        return Ok(None);
    };
    if (!split_lane0 && next.lane != step.lane)
        || (split_lane0 && next.lane != 0)
        || runner.resident[next_i]
        || runner.step_marked[next_i]
        || next.kernel.crosses()
        || next.kernel.staged().is_some()
        || runner.has_override(next_i)
    {
        return Ok(None);
    }
    let launches = runner.base.launches(next_i)?;
    if launches.len() != 1 {
        return Ok(None);
    }
    let vals: Vec<u32> = launches[0].args.iter().filter_map(Arg::u32).collect();
    let ptr = |s: Slot| runner.buffer(s).device_ptr() + s.at(0) as u64;
    Ok(check_add_norm(&runner.base.plan, step, next_i, next, &vals, ptr).map(|a| (next_rel, a)))
}

pub(super) fn check_add_norm(
    plan: &Plan,
    step: &Step,
    next_i: usize,
    next: &Step,
    vals: &[u32],
    ptr: impl Fn(Slot) -> u64,
) -> Option<AddNorm> {
    let (save_sum, need_resid) = match next.kernel.name() {
        "block_add_norm_save" | "lane_add_norm_save" => (true, true),
        "block_add_norm" | "lane_add_norm" => (false, true),
        "block_norm" | "lane_norm" => (false, false),
        _ => return None,
    };
    let want_reads = 2 + usize::from(need_resid);
    if next.reads.len() != want_reads || next.also.len() != usize::from(save_sum) {
        return None;
    }
    let (src, ar_out) = (step.reads[0], step.write);
    let io_bf16 = match (src.form.name(), ar_out.form.name()) {
        ("f32", "f32") => false,
        ("bf16", "bf16") => true,
        _ => return None,
    };
    let io_name = if io_bf16 { "bf16" } else { "f32" };
    let (resid, weight) = if need_resid {
        let r = if slot_same(next.reads[0], ar_out) && !slot_overlaps(next.reads[1], ar_out) {
            next.reads[1]
        } else if slot_same(next.reads[1], ar_out) && !slot_overlaps(next.reads[0], ar_out) {
            next.reads[0]
        } else {
            return None;
        };
        if r.form.name() != io_name || slot_overlaps(next.reads[2], ar_out) {
            return None;
        }
        (Some(r), next.reads[2])
    } else if slot_same(next.reads[0], ar_out) && !slot_overlaps(next.reads[1], ar_out) {
        (None, next.reads[1])
    } else {
        return None;
    };
    let out = next.write;
    let save = save_sum.then(|| next.also[0]);
    if out.form.name() != io_name || save.is_some_and(|s| s.form.name() != io_name) {
        return None;
    }
    let w_bf16 = match weight.form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    if resid.is_some_and(|r| slot_overlaps(out, r))
        || slot_overlaps(out, weight)
        || save.is_some_and(|s| slot_overlaps(s, weight) || slot_overlaps(s, out))
        || !slot_dead_after(plan, next_i, ar_out)
        || vals.len() != 3
    {
        return None;
    }
    let (rows, width, eps) = (vals[0] as usize, vals[1] as usize, f32::from_bits(vals[2]));
    if rows.checked_mul(width) != Some(ar_out.len) || weight.len != width {
        return None;
    }
    // Uncached BF16 re-reads residual, so overlapping save corrupts it.
    if save.zip(resid).is_some_and(|(s, r)| {
        slot_overlaps(s, r) && ((io_bf16 && width > 8192) || !slot_same(s, r))
    }) {
        return None;
    }
    Some(AddNorm {
        from: ptr(src),
        resid: resid.map_or(0, &ptr),
        weight: ptr(weight),
        out: ptr(out),
        save: save.map(ptr),
        rows,
        width,
        eps,
        wire: wire(step),
        w_bf16,
        io_bf16,
    })
}
