//! Hot-cold VRAM cache for stacked trellis expert weights.

use crate::lanes::{Lending, Source, Staging};
use std::collections::HashMap;
use tessera_engine_comm::SharedPool;
use tessera_gpukit::device::{COPY_LANE, Device, DeviceBuffer};
use tessera_kv::Move;
use tessera_lower::kernels::{Ring, place};
use tessera_lower::{Plan, Slot};
use tessera_mem::Backing;
use tessera_run::held::Held;
use tessera_run::run::Base;
use tessera_run::{Backed, Error, HostPool, SavedKv};
use tessera_steps::paging::{
    Decayed, Dense, Forecast, HEAD, Layout, Moves, Paged, Promote, Spec, TABLE, Unknown, aligned,
    shares,
};

const PAGED_FLAG: u32 = 0x8000_0000;
const RESERVE: u64 = 512 << 20;

/// Per-weight backing store and VRAM hot slots.
struct Entry<D: Device> {
    spec: Spec,
    host_buf: DeviceBuffer<D>,
    vram_offset: usize,
    resident: usize,
    hits_offset: usize,
    hits_ptr: u64,
    desc_ptr: u64,
    slot_of: Vec<Option<usize>>,
}

/// Hot VRAM expert cache backed by pinned host memory.
pub(crate) struct Pager<D: Device> {
    layout: Layout,
    vram_pool: Option<DeviceBuffer<D>>,
    vram_bytes: u64,
    hits_buf: DeviceBuffer<D>,
    raw_hits: Vec<u8>,
    entries: Vec<Entry<D>>,
    hits: Vec<u32>,
    policy: Box<dyn Promote>,
    /// Swaps whose bytes copy during the next step.
    moves: Moves,
    staging: Staging<D>,
    /// Per plan id: the size of its expert launches.
    sizes: HashMap<u64, u64>,
    /// Whether cross-rank sums share the bus with copies.
    shared_bus: bool,
    lending: Lending,
    stale_desc: bool,
}

impl<D: Device> Pager<D> {
    /// Opens a pager when `plan` passes `budget`. Fails unless `streams`.
    pub(crate) fn open(
        ctx: &D,
        plan: &Plan,
        held: &tessera_run::held::Held,
        budget: u64,
        streams: bool,
        forecast: Box<dyn Forecast>,
    ) -> Result<Option<Self>, Error> {
        let min_plan = held.split_var_weights(plan, false);
        let planned_min: u64 = min_plan.buffers.iter().map(|b| *b as u64).sum();
        let planned_worst: u64 = plan.buffers.iter().map(|b| *b as u64).sum();
        let planned = if streams { planned_worst } else { planned_min };
        if planned <= budget {
            return Ok(None);
        }
        let Some(layout) = Layout::build(plan) else {
            return Ok(None);
        };
        if layout.by_weight.keys().any(|&w| held.has_weight(w)) {
            return Ok(None);
        }
        let rewritten = layout.rewrite(plan);
        let non_paged_worst: u64 = rewritten.buffers.iter().map(|b| *b as u64).sum();
        let non_paged_est: u64 = held
            .split_var_weights(&rewritten, true)
            .buffers
            .iter()
            .map(|b| *b as u64)
            .sum();
        let non_paged_min: u64 = held
            .split_var_weights(&rewritten, false)
            .buffers
            .iter()
            .map(|b| *b as u64)
            .sum();
        let reserve = RESERVE.min(budget / 8);
        let non_paged = [non_paged_worst, non_paged_est, non_paged_min]
            .into_iter()
            .find(|&n| n.saturating_add(reserve) < budget);
        let Some(non_paged) = non_paged else {
            return Ok(None);
        };
        if !streams {
            return Err(Error::Streaming {
                planned: planned_min,
                budget,
            });
        }
        let avail = (budget - non_paged - reserve) as usize;
        let ring_avail = budget.saturating_sub(non_paged_worst + reserve) as usize;
        let total_paged: usize = layout.specs.iter().map(|s| s.experts * s.stride).sum();
        let total_experts: usize = layout.specs.iter().map(|s| s.experts).sum();
        let hits_bytes = (total_experts * 4).max(16);
        let hits_buf = DeviceBuffer::alloc(ctx, hits_bytes)?;
        hits_buf.zero()?;
        let hits_base = hits_buf.device_ptr();

        // Ring and slot counts depend on each other.
        let widest = layout.specs.iter().map(|s| s.stride).max().unwrap_or(0);
        let (mut ring, mut ring_bytes) = (Ring::default(), 0usize);
        let sizes: Vec<_> = layout.specs.iter().map(|s| (s.experts, s.stride)).collect();
        let (mut counts, mut pool_used) = shares(&sizes, avail);
        while forecast.parts() > 0 {
            let cold = |(s, h): (&Spec, &usize)| s.experts - h;
            let slots = layout
                .specs
                .iter()
                .zip(&counts)
                .map(cold)
                .max()
                .unwrap_or(0);
            let need = forecast.parts() * slots * widest;
            if need <= ring_bytes || need > ring_avail {
                break;
            }
            ring = Ring {
                parts: forecast.parts(),
                slots,
            };
            ring_bytes = need;
            (counts, pool_used) = shares(&sizes, avail - ring_bytes);
        }
        let staging = Staging::open(ctx, forecast, ring, widest)?;
        let vram_pool = if pool_used > 0 {
            Some(DeviceBuffer::alloc(ctx, pool_used)?)
        } else {
            None
        };
        let mut entries = Vec::with_capacity(layout.specs.len());
        let mut vram_cur = 0usize;
        let mut hits_cur = 0usize;
        for (s, resident) in layout.specs.iter().zip(counts) {
            let host_buf = DeviceBuffer::pinned(ctx, s.experts * s.stride)?;
            let mut slot_of = vec![None; s.experts];
            for (m, slot) in slot_of.iter_mut().enumerate().take(resident) {
                *slot = Some(m);
            }
            entries.push(Entry {
                spec: s.clone(),
                host_buf,
                vram_offset: vram_cur,
                resident,
                hits_offset: hits_cur,
                hits_ptr: hits_base + (hits_cur * 4) as u64,
                desc_ptr: 0,
                slot_of,
            });
            vram_cur += resident * s.stride;
            hits_cur += s.experts;
        }
        let pct = (pool_used as f64 / total_paged.max(1) as f64) * 100.0;
        let numa = ctx
            .numa_node()
            .map_or(String::new(), |n| format!(" (NUMA node {n})"));
        eprintln!(
            "tessera: paging {} expert weights: {:.1} GiB VRAM cache ({pct:.0}% resident) + {:.1} GiB pinned host{numa}",
            entries.len(),
            pool_used as f64 / (1u64 << 30) as f64,
            total_paged as f64 / (1u64 << 30) as f64,
        );
        Ok(Some(Self {
            layout,
            vram_pool,
            vram_bytes: (pool_used + hits_bytes + staging.bytes()) as u64,
            hits_buf,
            raw_hits: vec![0u8; hits_bytes],
            entries,
            hits: Vec::new(),
            policy: Box::new(Decayed::default()),
            moves: Moves::default(),
            staging,
            sizes: HashMap::new(),
            shared_bus: false,
            lending: Lending::default(),
            stale_desc: false,
        }))
    }

    pub(crate) fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Non-shrinkable pager VRAM (hits table and staging ring).
    pub(crate) fn fixed_vram_bytes(&self) -> u64 {
        self.vram_bytes - self.vram_pool.as_ref().map_or(0, |p| p.size() as u64)
    }

    /// Drops retained metadata when a plan is evicted.
    pub(crate) fn forget(&mut self, plan_id: u64) {
        self.sizes.remove(&plan_id);
    }

    /// Moves paged weights to descriptors and adds copy steps.
    pub(crate) fn rewrite(&mut self, plan: &Plan) -> Plan {
        let mut out = self.layout.rewrite(plan);
        let mut weights = vec![None; self.entries.len()];
        for l in out.weights.iter().filter(|l| l.part.is_none()) {
            if let Some(&idx) = self.layout.by_weight.get(&l.weight) {
                weights[idx] = Some((l.slot, self.entries[idx].spec.stride));
            }
        }
        // Plans that differ only in context read experts alike.
        let mut size = 0u64;
        for step in &out.steps[out.forward()] {
            let paged = |r: &Slot| {
                weights
                    .iter()
                    .flatten()
                    .any(|(w, _)| w.buffer == r.buffer && w.offset == r.offset)
            };
            if step.reads.iter().any(paged) {
                size += step.write.len as u64;
            }
        }
        self.sizes.insert(plan.id, size);
        let (entries, staging) = (&self.entries, &mut self.staging);
        // Every plan gets the steps. Each launch decides to copy.
        let pick = |idx: usize| {
            let cold = |(m, slot): (usize, &Option<usize>)| slot.is_none().then_some(m);
            entries[idx]
                .slot_of
                .iter()
                .enumerate()
                .filter_map(cold)
                .collect()
        };
        let turns = staging.forecast.turns() && self.shared_bus;
        place(
            &mut out,
            &weights,
            staging.ring,
            &mut staging.batches,
            turns,
            pick,
        );
        out
    }

    /// Frees lent slots in the scratch a plan will write.
    pub(crate) fn unlend(
        &mut self,
        ctx: &D,
        tail: Option<(u64, usize, usize)>,
    ) -> Result<(), Error> {
        if self.stale_desc {
            self.repair_host_descs(ctx)?;
        }
        let mut lending = std::mem::take(&mut self.lending);
        let fitted = lending.fit(ctx, tail, |idx| self.source(idx));
        self.lending = lending;
        if fitted.is_err() {
            self.stale_desc = true;
        }
        fitted
    }

    /// Whether copies wait for cross-rank steps.
    pub(crate) fn turns(&self) -> bool {
        self.staging.forecast.turns() && self.shared_bus
    }

    /// Whether `plan`'s launches copy cold experts ahead.
    pub(crate) fn stages(&self, plan: u64) -> bool {
        self.staging.forecast.stages(self.kind(plan))
    }

    /// The forecast's key for `plan`: its expert launch size.
    fn kind(&self, plan: u64) -> u64 {
        self.sizes.get(&plan).copied().unwrap_or(plan)
    }

    fn source(&self, idx: usize) -> Source<'_> {
        let entry = &self.entries[idx];
        let host = entry
            .host_buf
            .mapped()
            .expect("pinned buffer is host-mapped");
        Source {
            desc: entry.desc_ptr,
            table: TABLE,
            host,
            mapped: entry.host_buf.device_ptr(),
            stride: entry.spec.stride,
            slots: &entry.slot_of,
            pool: self.vram_pool.as_ref().map_or(0, DeviceBuffer::device_ptr)
                + entry.vram_offset as u64,
        }
    }

    /// Readies staged copies before steps from `start` run.
    pub(crate) fn enter(&mut self, ctx: &D, start: usize, ends: bool) -> Result<(), Error> {
        let mut staging = std::mem::replace(&mut self.staging, Staging::idle());
        let entered = staging.enter(ctx, start, ends, |idx| self.source(idx));
        self.staging = staging;
        entered
    }

    /// Queues one copy step's work on the active lane.
    pub(crate) fn stage(&self, ctx: &D, batch: usize, plan: u64) -> Result<(), Error> {
        self.staging
            .copy(ctx, batch, self.kind(plan), |idx| self.source(idx))
    }

    pub(crate) fn slot_bytes(&self, weight: u32, part: Option<u8>) -> Option<usize> {
        if part.is_some() {
            return None;
        }
        let &idx = self.layout.by_weight.get(&weight)?;
        Some(self.layout.specs[idx].desc_size)
    }

    /// Loads a paged weight into host, VRAM and descriptor.
    pub(crate) fn upload(
        &mut self,
        ctx: &D,
        weight: u32,
        slot: Slot,
        desc_ptr: u64,
        bytes: &[u8],
        held: &mut Held,
    ) -> Result<bool, Error> {
        let Some(&idx) = self.layout.by_weight.get(&weight) else {
            return Ok(false);
        };
        let entry = &mut self.entries[idx];
        let payload = &bytes[HEAD..];
        let expect = entry.spec.experts * entry.spec.stride;
        if bytes.len() < HEAD || payload.len() != expect {
            return Err(Error::WeightSize {
                weight,
                form: slot.form.name(),
            });
        }
        // Copy all experts into pinned host backing memory.
        let host = entry
            .host_buf
            .mapped_mut()
            .expect("pinned buffer is host-mapped");
        host.copy_from_slice(payload);
        // Copy initial hot experts into VRAM cache slots.
        if entry.resident > 0
            && let Some(pool) = &self.vram_pool
        {
            let hot_bytes = entry.resident * entry.spec.stride;
            let dst = pool.device_ptr() + entry.vram_offset as u64;
            ctx.upload(dst, &payload[..hot_bytes])?;
        }
        // Build paged descriptor: 16-byte header, hits_ptr, then delta[E].
        let mut desc = vec![0u8; entry.spec.desc_size];
        desc[..HEAD].copy_from_slice(&bytes[..HEAD]);
        let side = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) | PAGED_FLAG;
        desc[8..12].copy_from_slice(&side.to_le_bytes());
        desc[HEAD..TABLE].copy_from_slice(&entry.hits_ptr.to_le_bytes());
        let pool_base = self.vram_pool.as_ref().map_or(0, DeviceBuffer::device_ptr);
        let host_base = entry.host_buf.device_ptr();
        for m in 0..entry.spec.experts {
            let eptr = match entry.slot_of[m] {
                Some(s) => pool_base + (entry.vram_offset + s * entry.spec.stride) as u64,
                None => host_base + (m * entry.spec.stride) as u64,
            };
            let delta = eptr.wrapping_sub(desc_ptr);
            let at = TABLE + m * 8;
            desc[at..at + 8].copy_from_slice(&delta.to_le_bytes());
        }
        entry.desc_ptr = desc_ptr;
        held.upload(slot, &desc)?;
        self.lending.forget(|loan| loan.weight == idx);
        Ok(true)
    }

    /// Rewrites expert descriptors to host buffers after failed shrink.
    fn repair_host_descs(&mut self, ctx: &D) -> Result<(), Error> {
        ctx.finish()?;
        self.moves.land();
        for entry in &mut self.entries {
            entry.slot_of.fill(None);
            entry.resident = 0;
            if entry.desc_ptr == 0 {
                continue;
            }
            let stride = entry.spec.stride;
            let mut deltas = Vec::with_capacity(entry.spec.experts * 8);
            for m in 0..entry.spec.experts {
                let at = entry.host_buf.device_ptr() + (m * stride) as u64;
                deltas.extend(at.wrapping_sub(entry.desc_ptr).to_le_bytes());
            }
            ctx.upload(entry.desc_ptr + TABLE as u64, &deltas)?;
        }
        if let Some(pool) = self.vram_pool.take() {
            self.vram_bytes = self.vram_bytes.saturating_sub(pool.size() as u64);
        }
        self.staging.reaim();
        self.lending.reset();
        self.stale_desc = false;
        Ok(())
    }

    /// Shrinks the resident expert cache so `need + vram_bytes <= budget`.
    pub(crate) fn fit_need(&mut self, ctx: &D, need: u64, budget: u64) -> Result<(), Error> {
        if self.stale_desc {
            self.repair_host_descs(ctx)?;
        }
        let Some(pool) = &self.vram_pool else {
            return Ok(());
        };
        if need + self.vram_bytes <= budget {
            return Ok(());
        }
        let held = pool.size();
        let fixed = self.vram_bytes - held as u64;
        let reserve = RESERVE.min(budget / 8);
        let avail = budget.saturating_sub(need + fixed + reserve) as usize;
        let sizes: Vec<_> = self
            .layout
            .specs
            .iter()
            .map(|s| (s.experts, s.stride))
            .collect();
        let (counts, used) = shares(&sizes, avail);
        if used >= held {
            return Ok(());
        }
        // Copies in flight target the old slots.
        ctx.finish()?;
        self.moves.land();
        self.stale_desc = true;
        self.vram_pool = None;
        self.vram_bytes = fixed;
        let (pool, alloc_err, counts, used) = match used > 0 {
            true => match DeviceBuffer::alloc(ctx, used) {
                Ok(p) => (Some(p), None, counts, used),
                Err(e) => (None, Some(e), vec![0; self.entries.len()], 0),
            },
            false => (None, None, counts, 0),
        };
        let base = pool.as_ref().map_or(0, DeviceBuffer::device_ptr);
        let mut offset = 0usize;
        for (entry, count) in self.entries.iter_mut().zip(counts) {
            let stride = entry.spec.stride;
            let hot = |(m, slot): (usize, &Option<usize>)| slot.map(|s| (s, m));
            let mut kept: Vec<(usize, usize)> =
                entry.slot_of.iter().enumerate().filter_map(hot).collect();
            kept.sort_unstable();
            kept.truncate(count);
            entry.slot_of.fill(None);
            (entry.vram_offset, entry.resident) = (offset, count);
            offset += count * stride;
            for (slot, (_, m)) in kept.into_iter().enumerate() {
                entry.slot_of[m] = Some(slot);
            }
            // An unloaded weight fills its slots when it loads.
            if entry.desc_ptr == 0 {
                continue;
            }
            let host = entry
                .host_buf
                .mapped()
                .expect("pinned buffer is host-mapped");
            let mut spans = Vec::with_capacity(count);
            let mut deltas = Vec::with_capacity(entry.spec.experts * 8);
            for (m, slot) in entry.slot_of.iter().enumerate() {
                let at = match slot {
                    Some(slot) => {
                        let at = base + (entry.vram_offset + slot * stride) as u64;
                        spans.push((at, &host[m * stride..][..stride]));
                        at
                    }
                    None => entry.host_buf.device_ptr() + (m * stride) as u64,
                };
                deltas.extend(at.wrapping_sub(entry.desc_ptr).to_le_bytes());
            }
            ctx.upload_batch(&spans)?;
            ctx.upload(entry.desc_ptr + TABLE as u64, &deltas)?;
        }
        self.vram_pool = pool;
        self.vram_bytes = fixed + used as u64;
        self.staging.reaim();
        self.lending.reset();
        self.stale_desc = false;
        if let Some(err) = alloc_err {
            return Err(err.into());
        }
        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
        eprintln!(
            "tessera: expert VRAM cache {:.1} GiB -> {:.1} GiB for a larger plan",
            gib(held),
            gib(used)
        );
        Ok(())
    }

    /// Rewrites staged deltas of experts whose slots changed.
    fn retarget(&mut self, moved: Vec<(usize, usize)>) {
        let mut staging = std::mem::replace(&mut self.staging, Staging::idle());
        for (weight, expert) in moved {
            staging.retarget(weight, expert, self.source(weight));
        }
        self.staging = staging;
    }

    /// Hands each copied expert its VRAM slot.
    fn land(&mut self, ctx: &D, pool_base: u64) -> Result<(), Error> {
        let landed = self.moves.land();
        if landed.is_empty() {
            return Ok(());
        }
        ctx.finish()?;
        let mut moved = Vec::with_capacity(landed.len());
        for moving in landed {
            let entry = &mut self.entries[moving.weight];
            let vram_at = pool_base + (entry.vram_offset + moving.slot * entry.spec.stride) as u64;
            let hot_delta = vram_at.wrapping_sub(entry.desc_ptr);
            let at = entry.desc_ptr + (TABLE + moving.cold * 8) as u64;
            ctx.upload(at, &hot_delta.to_le_bytes())?;
            entry.slot_of[moving.cold] = Some(moving.slot);
            moved.push((moving.weight, moving.cold));
        }
        self.retarget(moved);
        Ok(())
    }

    /// Reports hits, starts swaps. True when `plan`'s staging flips.
    pub(crate) fn maintain(&mut self, ctx: &D, plan: u64) -> Result<bool, Error> {
        let Some(pool_base) = self.vram_pool.as_ref().map(DeviceBuffer::device_ptr) else {
            return Ok(false);
        };
        self.land(ctx, pool_base)?;
        self.hits_buf.read_bytes(&mut self.raw_hits)?;
        self.hits_buf.zero()?;
        let (words, _) = self.raw_hits.as_chunks::<4>();
        let mut weights = Vec::with_capacity(self.entries.len());
        let (mut cold, mut read) = (0usize, 0usize);
        // The policy counts a lent expert as slotted.
        let mut views: Vec<_> = self.entries.iter().map(|e| e.slot_of.clone()).collect();
        self.lending.mark(&mut views);
        for (idx, entry) in self.entries.iter().enumerate() {
            let counts = &words[entry.hits_offset..][..entry.spec.experts];
            self.hits.clear();
            self.hits
                .extend(counts.iter().map(|w| u32::from_le_bytes(*w)));
            self.policy.observe(idx, &self.hits);
            // A weight with a hit is one the launch read.
            if self.hits.iter().any(|h| *h > 0) {
                for (hits, slot) in self.hits.iter().zip(&entry.slot_of) {
                    cold += usize::from(slot.is_none());
                    read += usize::from(slot.is_none() && *hits > 0);
                }
            }
            weights.push(Paged {
                slots: &views[idx],
                stride: entry.spec.stride,
                ready: entry.resident > 0
                    && entry.resident < entry.spec.experts
                    && entry.desc_ptr != 0,
            });
        }
        let plan = self.kind(plan);
        let staged = self.staging.forecast.stages(plan);
        if cold > 0 {
            let share = read as f64 / cold as f64;
            self.staging.forecast.observe(plan, share);
        }
        let flipped = self.staging.forecast.stages(plan) != staged;
        let swaps = self.policy.swaps(&weights);
        let picks = self.policy.fills(&weights);
        let (mut moved, mut ended) = (Vec::new(), Vec::new());
        // The copies run beside the next step.
        let lane = ctx.active_lane();
        ctx.set_lane(COPY_LANE);
        for swap in swaps {
            let (cold, hot) = (swap.cold, swap.hot);
            let entry = &mut self.entries[swap.weight];
            let Some(slot) = self.moves.begin(&mut entry.slot_of, &swap) else {
                // A lent expert gives its slot to a later fill.
                ended.push((swap.weight, hot));
                continue;
            };
            let stride = entry.spec.stride;
            let desc_ptr = entry.desc_ptr;
            let host_base = entry.host_buf.device_ptr();
            // Point evicted expert back to its pinned host copy.
            let cold_delta = (host_base + (hot * stride) as u64).wrapping_sub(desc_ptr);
            let queued = ctx.upload(
                desc_ptr + (TABLE + hot * 8) as u64,
                &cold_delta.to_le_bytes(),
            );
            // Copy promoted expert from pinned host into VRAM slot.
            let vram_at = pool_base + (entry.vram_offset + slot * stride) as u64;
            let host_mem = entry
                .host_buf
                .mapped()
                .expect("pinned buffer is host-mapped");
            let off = cold * stride;
            let queued =
                queued.and_then(|_| ctx.queue_upload(vram_at, &host_mem[off..off + stride]));
            if let Err(e) = queued {
                // The freed slots hold stale bytes, so drop the moves.
                self.moves.land();
                ctx.set_lane(lane);
                return Err(e.into());
            }
            moved.push((swap.weight, hot));
        }
        ctx.set_lane(lane);
        self.retarget(moved);
        let mut lending = std::mem::take(&mut self.lending);
        let filled = lending.end(ctx, &ended, |idx| self.source(idx));
        let filled = filled.and_then(|_| lending.fill(ctx, picks, |idx| self.source(idx)));
        self.lending = lending;
        filled.map(|_| flipped)
    }
}

/// Opens `pager` if needed, returning the rewritten plan.
pub(crate) fn prepare<'a, D: Device>(
    pager: &mut Option<Pager<D>>,
    ctx: &D,
    plan: &'a Plan,
    base: &Base,
    reserve: u64,
) -> Result<std::borrow::Cow<'a, Plan>, Error> {
    if pager.is_none()
        && !ctx.unified()
        && let Some(limit) = base.budget.map(|l| l.saturating_sub(reserve))
    {
        let forecast: Box<dyn Forecast> = match base.stages {
            true => Box::new(Dense::default()),
            false => Box::new(Unknown),
        };
        *pager = Pager::open(ctx, plan, &base.held, limit, base.streams, forecast)?;
    }
    match (pager.as_mut(), base.budget) {
        (Some(p), Some(_)) => {
            p.shared_bus = base.shared_bus;
            Ok(std::borrow::Cow::Owned(p.rewrite(plan)))
        }
        _ => Ok(std::borrow::Cow::Borrowed(plan)),
    }
}

/// Fits `pager` to `need` and `budget`, returning beside bytes.
pub(crate) fn fit<D: Device>(
    pager: &mut Option<Pager<D>>,
    ctx: &D,
    need: u64,
    budget: Option<u64>,
) -> Result<u64, Error> {
    match (pager.as_mut(), budget) {
        (Some(p), Some(limit)) => {
            p.fit_need(ctx, need, limit)?;
            Ok(p.vram_bytes())
        }
        _ => Ok(0),
    }
}

/// Pinned device-mapped host KV pool for `TIER_HOST` reads.
pub(crate) struct HostKv<D: Device> {
    ctx: &'static D,
    host: u64,
    dev: u64,
    bytes: usize,
    pages: usize,
    page_rows: usize,
    by_index: HashMap<u32, (usize, usize)>,
    by_slot: HashMap<(u32, usize), u64>,
    /// Whether copies queued on the copy lane may still run.
    busy: bool,
    /// The pool the box's ranks share, if any.
    shared: Option<SharedPool>,
    /// Offer refused when this rank fell back to own RAM.
    rejected: Option<String>,
}

impl<D: Device> Drop for HostKv<D> {
    fn drop(&mut self) {
        let _ = self.settle();
        match &self.shared {
            Some(pool) => self.ctx.unregister(pool.mapping().0),
            None => self.ctx.unpin(self.host),
        }
    }
}

/// Per-kept-index byte offset and page byte stride in host RAM.
type HostSpans = HashMap<u32, (usize, usize)>;

/// Computes per-index byte offsets and total pool size.
fn host_layout(plan: &Plan, pages: usize, page_rows: usize) -> Option<(HostSpans, usize)> {
    if pages == 0 || page_rows == 0 {
        return None;
    }
    let paged = |i: &tessera_lower::KeptInfo| i.context > 1 && i.page_rows as usize == page_rows;
    let has_sparse = plan.kept_info.iter().any(|i| i.sparse && paged(i));
    let (mut by_index, mut total) = (HashMap::new(), 0usize);
    for (&(index, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
        if !paged(info) || (has_sparse && !info.sparse) {
            continue;
        }
        let pbytes = slot.form.bytes(page_rows * info.width as usize);
        if pbytes > 0 {
            by_index.insert(index, (total, pbytes));
            total += aligned(pages * pbytes);
        }
    }
    (!by_index.is_empty() && total > 0).then_some((by_index, total))
}

impl<D: Device> HostKv<D> {
    /// Whether this pinned allocation matches `ctx`, `total`, and `by`.
    fn matches(&self, ctx: &'static D, total: usize, by: Backed) -> bool {
        if !std::ptr::eq(self.ctx, ctx) || self.bytes != total {
            return false;
        }
        match (by, &self.shared) {
            (Backed::Own, None) => true,
            (Backed::Lead, Some(pool)) => pool.writes(),
            (Backed::Lead, None) => true,
            (Backed::Follow(offer), Some(pool)) => !pool.writes() && pool.offer() == offer,
            (Backed::Follow(offer), None) => self.rejected.as_deref() == Some(offer),
            _ => false,
        }
    }

    /// Opens or reuses a host-RAM pool for paged KV tensors.
    pub(crate) fn open(
        ctx: &'static D,
        plan: &Plan,
        pages: usize,
        page_rows: usize,
        by: Backed,
        saved: Option<Self>,
    ) -> Option<Self> {
        if ctx.unified() {
            return None;
        }
        let (by_index, total) = host_layout(plan, pages, page_rows)?;
        if let Some(mut prev) = saved {
            if prev.matches(ctx, total, by) {
                let _ = prev.settle();
                if let Some(pool) = &mut prev.shared {
                    pool.reset();
                }
                prev.pages = pages;
                prev.page_rows = page_rows;
                prev.by_index = by_index;
                prev.bind(plan);
                return Some(prev);
            }
            // Free the old pool before pinning a different size.
            drop(prev);
        }
        let shared = SharedPool::open(by, total, |base, len| ctx.register(base, len).ok());
        let (host, dev) = match &shared {
            Some(pool) => pool.at(),
            None => ctx.pin(total).ok()?,
        };
        let rejected = match (by, &shared) {
            (Backed::Follow(offer), None) => Some(offer.into()),
            _ => None,
        };
        let mut out = Self {
            ctx,
            host,
            dev,
            bytes: total,
            pages,
            page_rows,
            by_index,
            by_slot: HashMap::new(),
            busy: false,
            shared,
            rejected,
        };
        out.bind(plan);
        Some(out)
    }

    /// Updates slot-to-device-pointer bindings for `plan`.
    pub(crate) fn bind(&mut self, plan: &Plan) {
        self.by_slot.clear();
        for &(index, slot) in &plan.kept {
            if let Some(&(off, _)) = self.by_index.get(&index) {
                self.by_slot
                    .insert((slot.buffer, slot.offset), self.dev + off as u64);
            }
        }
    }

    /// Pinned device-mapped pointer for `slot`, or zero.
    pub(crate) fn ptr(&self, slot: Slot) -> u64 {
        self.by_slot
            .get(&(slot.buffer, slot.offset))
            .copied()
            .unwrap_or(0)
    }

    fn spans(
        &self,
        held: &Held,
        plan: &Plan,
        pairs: &[(u32, u32)],
    ) -> Option<Vec<(u64, *mut u8, usize)>> {
        let runs = tessera_kv::pair_runs(pairs);
        let mut out = Vec::new();
        for (&(index, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
            let Some(&(off, pbytes)) = self.by_index.get(&index) else {
                continue;
            };
            let elems = self.page_rows * info.width as usize;
            let linear = slot.form.offset(0) == 0 && slot.form.offset(elems) == pbytes;
            let dev = held
                .get(slot)
                .backing()
                .as_any()
                .downcast_ref::<DeviceBuffer<D>>();
            let dev_base = dev.expect("device buffer").device_ptr() + slot.start() as u64;
            let span = held.span(slot);
            let items: Vec<(u32, u32, usize)> = if linear {
                runs.clone()
            } else {
                pairs.iter().map(|&(v, h)| (v, h, 1)).collect()
            };
            for (v0, h0, len) in items {
                let v_off = slot.form.offset(v0 as usize * elems);
                if v_off + len * pbytes > span || h0 as usize + len > self.pages {
                    return None;
                }
                let ptr = (self.host as usize + off + h0 as usize * pbytes) as *mut u8;
                out.push((dev_base + v_off as u64, ptr, len * pbytes));
            }
        }
        Some(out)
    }

    /// Waits for every started copy.
    fn settle(&mut self) -> Result<(), Error> {
        if std::mem::take(&mut self.busy) {
            self.ctx.finish()?;
        }
        Ok(())
    }

    /// Copies `(vram_phys, host_phys)` KV pages as `kind` says.
    pub(crate) fn copy(
        &mut self,
        held: &Held,
        plan: &Plan,
        kind: Move,
        pairs: &[(u32, u32)],
    ) -> Result<bool, Error> {
        let Some(raw) = self.spans(held, plan, pairs) else {
            return Ok(false);
        };
        // SAFETY: each span is a distinct range of the pool.
        let page = |s: &(u64, *mut u8, usize)| unsafe { std::slice::from_raw_parts_mut(s.1, s.2) };
        // Queued steps may still write the pages that depart.
        self.busy |= kind == Move::Depart;
        self.settle()?;
        let writes = self.shared.as_ref().is_none_or(SharedPool::writes);
        match kind {
            Move::Settle => {}
            Move::Demote | Move::Depart if !writes => {}
            Move::Promote => {
                let spans: Vec<(u64, &[u8])> = raw.iter().map(|s| (s.0, &*page(s))).collect();
                self.ctx.upload_batch(&spans)?;
            }
            Move::Demote => {
                let mut spans: Vec<_> = raw.iter().map(|s| (s.0, page(s))).collect();
                self.ctx.download_batch(&mut spans)?;
            }
            Move::Depart => {
                self.busy = true;
                let lane = self.ctx.active_lane();
                self.ctx.set_lane(COPY_LANE);
                let queued = raw
                    .iter()
                    .try_for_each(|s| self.ctx.queue_download(s.0, page(s)));
                self.ctx.set_lane(lane);
                queued?;
            }
        }
        // Readers hold here until rank 0 wrote its batch.
        if matches!(kind, Move::Demote | Move::Settle)
            && let Some(pool) = &mut self.shared
        {
            pool.pass()?;
        }
        Ok(true)
    }
}

/// Pinned KV transfer state owned by one device runner.
pub(crate) struct KvMem<D: Device> {
    pub(crate) stage: Option<crate::kv::KvStage<D>>,
    pub(crate) host: Option<HostKv<D>>,
    /// Stashed host KV pool from a prior runner.
    pub(crate) saved: Option<HostKv<D>>,
}

impl<D: Device> Default for KvMem<D> {
    fn default() -> Self {
        Self {
            stage: None,
            host: None,
            saved: None,
        }
    }
}

impl<D: Device> KvMem<D> {
    pub(crate) fn download(
        &mut self,
        ctx: &'static D,
        base: &Base,
        p: &[u32],
        g: usize,
        dst: &mut [u8],
    ) -> Result<bool, Error> {
        crate::kv::download_pages(&base.held, ctx, &mut self.stage, &base.plan, p, g, dst)
    }

    pub(crate) fn upload(
        &mut self,
        ctx: &'static D,
        base: &mut Base,
        p: &[u32],
        g: usize,
        src: &[u8],
    ) -> Result<bool, Error> {
        crate::kv::upload_pages(&mut base.held, ctx, &mut self.stage, &base.plan, p, g, src)
    }

    pub(crate) fn open(
        &mut self,
        ctx: &'static D,
        plan: &Plan,
        pages: usize,
        page: usize,
        by: Backed,
    ) -> HostPool {
        let saved = self.saved.take().or_else(|| self.host.take());
        self.host = HostKv::open(ctx, plan, pages, page, by, saved);
        self.pool()
    }

    pub(crate) fn copy(
        &mut self,
        held: &Held,
        plan: &Plan,
        kind: Move,
        pairs: &[(u32, u32)],
    ) -> Result<bool, Error> {
        self.host
            .as_mut()
            .map_or(Ok(false), |h| h.copy(held, plan, kind, pairs))
    }

    pub(crate) fn take(&mut self) -> Option<SavedKv> {
        let mut pool = self.host.take().or_else(|| self.saved.take())?;
        let _ = pool.settle();
        Some(SavedKv::new(pool))
    }

    pub(crate) fn stash(&mut self, pool: Option<SavedKv>) {
        self.saved = pool.and_then(SavedKv::downcast::<HostKv<D>>);
    }

    pub(crate) fn bind(&mut self, plan: &Plan) {
        if let Some(h) = &mut self.host {
            h.bind(plan);
        }
    }

    pub(crate) fn host_ptr(&self, slot: Slot) -> u64 {
        self.host.as_ref().map_or(0, |h| h.ptr(slot))
    }

    pub(crate) fn pool(&self) -> HostPool {
        self.host
            .as_ref()
            .map_or(HostPool::None, |h| HostPool::of(h.shared.as_ref()))
    }
}
