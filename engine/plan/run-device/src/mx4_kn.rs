//! GPU repack cache for MXFP4 weights, scales, and shadows.

use crate::device::{Runner, device_buf};
use crate::{Grid, pause_grid};
use std::collections::{HashMap, HashSet};
use tessera_gpukit::Error as GpuError;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_source};
use tessera_gpukit::launch::{KernelArgs, Launch, launch_grid};
use tessera_lower::{Fp4ShadowArg, Plan, ShadowFormat, Slot};
use tessera_run::Error;
use tessera_steps::fp4_shadow::{
    SHADOW_MX4_ENTRY, SHADOW_NV4_MAX, SHADOW_NV4_PACK, SHADOW_SMEM, SHADOW_SRC, SHADOW_THREADS,
    ShadowKey, ShadowReq, any_overlap, plan_reqs as shadow_plan_reqs, shadow_req,
};
use tessera_steps::mx4_kn::{
    CS_COUNT_ENTRY, CS_PACK_ENTRY, CS_SRC, CS_THREADS, CS_TILE_ROWS, Mx4Kind, Mx4KnReq,
    REPACK_ENTRY, REPACK_SRC, REPACK_THREADS, cs_plan, cs_req, plan_reqs, req_of, spans_overlap,
};

type Key = (Mx4Kind, u64, usize, u32, u32, u32);

pub(crate) struct ShadowEntry<D: Device> {
    buf: DeviceBuffer<D>,
    spans: [(u64, usize); 4],
}

/// Caches GPU repacks for MXFP4 weights and FP4 shadows.
pub(crate) struct Mx4KnCache<D: Device> {
    pub(crate) kernel: Option<D::Kernel>,
    cs_count_k: Option<D::Kernel>,
    cs_pack_k: Option<D::Kernel>,
    shadow_k: [Option<D::Kernel>; 3],
    pub(crate) entries: HashMap<Key, Option<DeviceBuffer<D>>>,
    pub(crate) shadows: HashMap<ShadowKey, ShadowEntry<D>>,
    reqs: Vec<Mx4KnReq>,
    pub(crate) shadow_reqs: Vec<ShadowReq>,
    by_plan: HashMap<u64, (Vec<Mx4KnReq>, Vec<ShadowReq>)>,
    pub(crate) mx4_gen: u64,
    pub(crate) shadow_gen: u64,
}

crate::device_default!(
    Mx4KnCache,
    kernel,
    cs_count_k,
    cs_pack_k,
    shadow_k,
    entries,
    shadows,
    reqs,
    shadow_reqs,
    by_plan,
    mx4_gen,
    shadow_gen
);

impl<D: Device> Mx4KnCache<D> {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.shadows.is_empty()
    }
    pub(crate) fn has_kernels(&self) -> bool {
        self.kernel.is_some()
            || self.cs_count_k.is_some()
            || self.cs_pack_k.is_some()
            || self.shadow_k.iter().any(Option::is_some)
    }
    pub(crate) fn bind_plan(&mut self, plan: &Plan) {
        (self.reqs, self.shadow_reqs) = (plan_reqs(plan), shadow_plan_reqs(plan));
        if plan.id != 0 {
            self.by_plan
                .insert(plan.id, (self.reqs.clone(), self.shadow_reqs.clone()));
        }
    }
    pub(crate) fn bind_cached_plan(&mut self, plan: &Plan) {
        if let Some((r, s)) = (plan.id != 0).then(|| self.by_plan.get(&plan.id)).flatten() {
            self.reqs.clone_from(r);
            self.shadow_reqs.clone_from(s);
        } else {
            self.bind_plan(plan);
        }
    }
    pub(crate) fn forget_plan(&mut self, id: u64) {
        self.by_plan.remove(&id);
    }
    pub(crate) fn ptr_kind(&self, kind: Mx4Kind, src_ptr: u64, slot: Slot) -> u64 {
        let req = match kind {
            Mx4Kind::Kn => req_of(slot),
            Mx4Kind::Cs => cs_req(slot),
        };
        req.and_then(|r| {
            self.entries
                .get(&(kind, src_ptr, r.bytes, r.count, r.n, r.k))
        })
        .and_then(|v| v.as_ref())
        .map_or(0, DeviceBuffer::device_ptr)
    }
    pub(crate) fn ptr_shadow(&self, spec: &Fp4ShadowArg, ptr: impl Fn(Slot) -> u64) -> u64 {
        shadow_req(*spec)
            .and_then(|r| self.shadows.get(&r.key(&ptr)))
            .map_or(0, |e| e.buf.device_ptr())
    }
    pub(crate) fn bytes(&self) -> u64 {
        let kn: u64 = self
            .entries
            .values()
            .flatten()
            .map(|b| b.size() as u64)
            .sum();
        let sh: u64 = self.shadows.values().map(|e| e.buf.size() as u64).sum();
        kn.saturating_add(sh)
    }
    fn keys(&self, ptr: impl Fn(Slot) -> u64) -> HashSet<Key> {
        let m = |r: &Mx4KnReq| (r.kind, ptr(r.slot), r.bytes, r.count, r.n, r.k);
        self.reqs.iter().map(m).collect()
    }
    fn shadow_keys(&self, ptr: impl Fn(Slot) -> u64) -> HashSet<ShadowKey> {
        self.shadow_reqs.iter().map(|r| r.key(&ptr)).collect()
    }
    pub(crate) fn take_overlapping(&mut self, base: u64, len: usize) -> Vec<DeviceBuffer<D>> {
        let mut out: Vec<DeviceBuffer<D>> = self
            .entries
            .extract_if(|&(_, s, b, ..), _| spans_overlap(s, b, base, len))
            .filter_map(|(_, v)| v)
            .collect();
        out.extend(
            self.shadows
                .extract_if(|_, e| any_overlap(&e.spans, base, len))
                .map(|(_, e)| e.buf),
        );
        out
    }
}

/// The kernel in `slot`, compiled on first use.
fn compiled<'a, D: Device>(
    slot: &'a mut Option<D::Kernel>,
    src: &'static str,
    entry: &'static str,
) -> Result<&'a D::Kernel, Error> {
    if slot.is_none() {
        *slot = Some(cached_source::<D>(src, entry)?);
    }
    Ok(slot.as_ref().expect("compiled above"))
}

fn decode_counts(raw: &[u8]) -> [u32; 4] {
    let (c, _) = raw.as_chunks::<4>();
    std::array::from_fn(|i| u32::from_le_bytes(c[i]))
}

fn prefix_sum_tiles(tile_bytes: &mut [u8]) -> u32 {
    let mut cur = 0u32;
    for chunk in tile_bytes.as_chunks_mut::<4>().0 {
        let n = u32::from_le_bytes(*chunk);
        *chunk = cur.to_le_bytes();
        cur = cur.saturating_add(n);
    }
    cur
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Mx4KnCache<D> {
    pub(crate) fn ensure_with(
        &mut self,
        ctx: &D,
        ptr_of: impl Fn(Slot) -> u64,
        span_of: impl Fn(Slot) -> usize,
        mut on_repack: impl FnMut() -> Result<(), Error>,
        mut allow_cs: impl FnMut((u64, u64)) -> bool,
    ) -> Result<bool, Error> {
        let mut ran = false;
        let mut cs_scratch: Option<DeviceBuffer<D>> = None;
        let reqs = self.reqs.clone();
        for r in reqs {
            if span_of(r.slot) < r.bytes {
                if r.kind == Mx4Kind::Cs {
                    continue;
                }
                return Err(GpuError::Gpu("mxfp4 repack requires contiguous weight").into());
            }
            let src = ptr_of(r.slot);
            let key = (r.kind, src, r.bytes, r.count, r.n, r.k);
            if self.entries.contains_key(&key) {
                continue;
            }
            if D::BACKEND != Backend::Cuda {
                return Err(GpuError::Gpu("mxfp4 repack requires CUDA").into());
            }
            if !ran {
                on_repack()?;
            }
            match r.kind {
                Mx4Kind::Kn => self.pack_kn(ctx, src, key, r)?,
                Mx4Kind::Cs => {
                    let dst = self.pack_cs(ctx, src, r, &mut cs_scratch, &mut allow_cs)?;
                    self.entries.insert(key, dst);
                }
            }
            ran = true;
        }
        let sreqs = self.shadow_reqs.clone();
        let mut max_buf: Option<DeviceBuffer<D>> = None;
        for r in sreqs {
            r.check_spans(&span_of).map_err(GpuError::Gpu)?;
            let key = r.key(&ptr_of);
            if self.shadows.contains_key(&key) {
                continue;
            }
            if D::BACKEND != Backend::Cuda {
                return Err(GpuError::Gpu("fp4 shadow requires CUDA").into());
            }
            if !ran {
                on_repack()?;
            }
            let spans = r.spans(&ptr_of, &span_of);
            self.pack_shadow(ctx, key, spans, r, &mut max_buf)?;
            ran = true;
        }
        if ran {
            ctx.finish()?;
        }
        Ok(ran)
    }

    fn pack_shadow(
        &mut self,
        ctx: &D,
        key: ShadowKey,
        spans: [(u64, usize); 4],
        r: ShadowReq,
        max_buf: &mut Option<DeviceBuffer<D>>,
    ) -> Result<(), Error> {
        let (_, ptrs, ..) = key;
        let dst = DeviceBuffer::<D>::alloc(ctx, r.out_bytes)?;
        let across = (r.n as usize / 128) * (r.k as usize / 128);
        let args = |out_ptr: u64| {
            let mut a = KernelArgs::new();
            for p in [ptrs[0], ptrs[1], ptrs[2], ptrs[3], out_ptr] {
                a.device_ptr(p);
            }
            for v in [r.n, r.k, r.k4, r.book, r.flags()] {
                a.u32(v);
            }
            a
        };
        let run = |k: &<D as Device>::Kernel, y, mut a: KernelArgs| {
            launch_grid(ctx, k, across, y, SHADOW_THREADS, SHADOW_SMEM, &mut a)
        };
        match r.spec.format {
            ShadowFormat::Mxfp4p => {
                let k = compiled::<D>(&mut self.shadow_k[0], SHADOW_SRC, SHADOW_MX4_ENTRY)?;
                run(k, r.count as usize, args(dst.device_ptr()))?;
            }
            ShadowFormat::Nvfp4 => {
                let mb = match max_buf {
                    Some(b) => b,
                    None => max_buf.insert(DeviceBuffer::<D>::alloc(ctx, 4)?),
                }
                .device_ptr();
                ctx.upload(mb, &[0u8; 4])?;
                let k_max = compiled::<D>(&mut self.shadow_k[1], SHADOW_SRC, SHADOW_NV4_MAX)?;
                run(k_max, 1, args(mb))?;
                ctx.finish()?;
                let mut raw = [0u8; 4];
                ctx.download(mb, &mut raw)?;
                let head = ShadowReq::nvfp4_head(f32::from_bits(u32::from_le_bytes(raw)));
                ctx.upload(dst.device_ptr(), &head.to_le_bytes())?;
                let k_pack = compiled::<D>(&mut self.shadow_k[2], SHADOW_SRC, SHADOW_NV4_PACK)?;
                let mut pa = args(dst.device_ptr());
                pa.bytes(&head.to_le_bytes());
                run(k_pack, 1, pa)?;
            }
        }
        self.shadows.insert(key, ShadowEntry { buf: dst, spans });
        Ok(())
    }

    fn pack_kn(&mut self, ctx: &D, src: u64, key: Key, r: Mx4KnReq) -> Result<(), Error> {
        let dst = DeviceBuffer::<D>::alloc(ctx, r.bytes)?;
        let k = compiled::<D>(&mut self.kernel, REPACK_SRC, REPACK_ENTRY)?;
        let across = (r.n as usize / 8).div_ceil(4) * (r.k as usize / 32);
        let mut a = KernelArgs::new();
        a.device_ptr(src)
            .device_ptr(dst.device_ptr())
            .u32(r.n)
            .u32(r.k);
        launch_grid(ctx, k, across, r.count as usize, REPACK_THREADS, 0, &mut a)?;
        self.entries.insert(key, Some(dst));
        Ok(())
    }

    fn pack_cs(
        &mut self,
        ctx: &D,
        src: u64,
        r: Mx4KnReq,
        cs_scratch: &mut Option<DeviceBuffer<D>>,
        allow_cs: &mut impl FnMut((u64, u64)) -> bool,
    ) -> Result<Option<DeviceBuffer<D>>, Error> {
        let tiles_per_exp = (r.n as usize).div_ceil(CS_TILE_ROWS as usize);
        let Some((num_tiles, need_scratch)) = (r.count as usize)
            .checked_mul(tiles_per_exp)
            .and_then(|t| t.checked_add(4)?.checked_mul(4).map(|b| (t, b)))
        else {
            return Ok(None);
        };
        if cs_scratch.as_ref().is_none_or(|b| b.size() < need_scratch) {
            *cs_scratch = None;
            if !allow_cs((0, need_scratch as u64)) {
                return Ok(None);
            }
            *cs_scratch = DeviceBuffer::<D>::alloc(ctx, need_scratch).ok();
        }
        let Some(b) = cs_scratch.as_ref() else {
            return Ok(None);
        };
        let (scratch_ptr, scratch_sz) = (b.device_ptr(), b.size() as u64);
        ctx.upload(scratch_ptr, &[0u8; 16])?;
        let count_k = compiled::<D>(&mut self.cs_count_k, CS_SRC, CS_COUNT_ENTRY)?;
        let mut a = KernelArgs::new();
        a.device_ptr(src)
            .device_ptr(scratch_ptr)
            .u32(r.count)
            .u32(r.n)
            .u32(r.k);
        launch_grid(ctx, count_k, num_tiles, 1, CS_THREADS, 0, &mut a)?;
        ctx.finish()?;
        let mut raw = vec![0u8; need_scratch];
        ctx.download(scratch_ptr, &mut raw)?;
        let counts = decode_counts(&raw[..16]);
        let total_ovf = prefix_sum_tiles(&mut raw[16..]);
        let Some((alloc, ovf_cap)) = (total_ovf == counts[2])
            .then(|| cs_plan(r.count, r.n, r.k, counts))
            .flatten()
        else {
            return Ok(None);
        };
        let Some(dst) = allow_cs((alloc as u64, scratch_sz))
            .then(|| DeviceBuffer::<D>::alloc(ctx, alloc).ok())
            .flatten()
        else {
            return Ok(None);
        };
        ctx.upload(scratch_ptr + 16, &raw[16..])?;
        let pack_k = compiled::<D>(&mut self.cs_pack_k, CS_SRC, CS_PACK_ENTRY)?;
        let mut pa = KernelArgs::new();
        pa.device_ptr(src)
            .device_ptr(dst.device_ptr())
            .device_ptr(scratch_ptr + 16)
            .u32(r.count)
            .u32(r.n)
            .u32(r.k)
            .u32(ovf_cap);
        launch_grid(ctx, pack_k, num_tiles, 1, CS_THREADS, 0, &mut pa)?;
        ctx.finish()?;
        Ok(Some(dst))
    }
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    pub(crate) fn mx4_ptr(&self, kind: Mx4Kind, slot: Slot) -> u64 {
        let src = device_buf::<D>(self.base.held.get(slot)).device_ptr() + slot.start() as u64;
        self.mx4_kn.ptr_kind(kind, src, slot)
    }
    pub(crate) fn shadow_ptr(&self, spec: &Fp4ShadowArg) -> u64 {
        let h = &self.base.held;
        self.mx4_kn.ptr_shadow(spec, |s| {
            device_buf::<D>(h.get(s)).device_ptr() + s.start() as u64
        })
    }
    pub(crate) fn ensure_mx4_kn(&mut self, mut sum: Grid<'_>) -> Result<(), Error> {
        let (epoch, sh_epoch) = (self.base.held.mx4_gen(), self.base.held.shadow_gen());
        if epoch != self.mx4_kn.mx4_gen {
            self.remove_caches(|_| true, |_, _| false, &mut sum)?;
            self.mx4_kn.mx4_gen = epoch;
        }
        if sh_epoch != self.mx4_kn.shadow_gen {
            self.remove_caches(|_| false, |_, _| true, &mut sum)?;
            self.mx4_kn.shadow_gen = sh_epoch;
        }
        let (mut delta_kn, mut delta_sh) = (0u64, 0u64);
        let fixed = |r: &Self| {
            r.base
                .held
                .total()
                .saturating_add(r.pager_vram())
                .saturating_add(r.base.stage)
                .saturating_add(r.extra_bytes())
        };
        if !self.mx4_kn.reqs.is_empty() || !self.mx4_kn.shadow_reqs.is_empty() {
            let (keys, skeys) = self.active_keys();
            let (en, sh) = (&self.mx4_kn.entries, &self.mx4_kn.shadows);
            let k_add = |k: &Key| (k.0 == Mx4Kind::Kn && !en.contains_key(k)).then_some(k.2 as u64);
            delta_kn = keys.iter().filter_map(k_add).sum();
            delta_sh = skeys
                .iter()
                .filter(|k| !sh.contains_key(*k))
                .map(|k| k.2 as u64)
                .sum();
            let delta = delta_kn.saturating_add(delta_sh);
            if delta > 0 {
                let need = fixed(self).saturating_add(delta);
                if self.base.try_reserve(need).is_err() || delta_sh > 0 {
                    // Pause before trim frees idle tap/stash under budget.
                    pause_grid(&mut sum)?;
                    sum = None;
                    self.trim_mx4_kn(&mut sum)?;
                    self.check_var_budget(delta)?;
                }
                if delta_sh > 0 {
                    let used = fixed(self).saturating_add(self.base.peer_charge() + delta_kn);
                    let need = usize::try_from(delta_sh).unwrap_or(usize::MAX);
                    let (b, u) = (self.base.budget(), self.ctx.unified());
                    tessera_run::held::check_repack_alloc(used, need, b, u)?;
                }
            }
        }
        let base_used = fixed(self)
            .saturating_add(delta_kn)
            .saturating_add(delta_sh);
        let mut cs_spent = 0u64;
        let (base, h) = (&self.base, &self.base.held);
        let res = self.mx4_kn.ensure_with(
            self.ctx,
            |s| device_buf::<D>(h.get(s)).device_ptr() + s.start() as u64,
            |s| h.get(s).bytes().saturating_sub(s.start()),
            || pause_grid(&mut sum),
            |(perm, temp)| {
                let next = cs_spent.saturating_add(perm);
                let ok = base
                    .try_reserve(base_used.saturating_add(next).saturating_add(temp))
                    .is_ok();
                if ok {
                    cs_spent = next;
                }
                ok
            },
        );
        self.sync_ledger();
        res?;
        Ok(())
    }
    fn active_keys(&self) -> (HashSet<Key>, HashSet<ShadowKey>) {
        // Failed binds can leave fewer slots than the plan references.
        if self.dirty {
            return Default::default();
        }
        let ptr = |s| device_buf::<D>(self.base.held.get(s)).device_ptr() + s.start() as u64;
        (self.mx4_kn.keys(ptr), self.mx4_kn.shadow_keys(ptr))
    }
    pub(crate) fn has_idle_kn(&self) -> bool {
        if self.mx4_kn.is_empty() {
            return false;
        }
        let (active, active_sh) = self.active_keys();
        self.mx4_kn.entries.keys().any(|k| !active.contains(k))
            || self.mx4_kn.shadows.keys().any(|k| !active_sh.contains(k))
    }
    pub(crate) fn trim_mx4_kn(&mut self, sum: &mut Grid<'_>) -> Result<(), Error> {
        if self.mx4_kn.is_empty() {
            return Ok(());
        }
        let (active, active_sh) = self.active_keys();
        self.remove_caches(|k| !active.contains(k), |k, _| !active_sh.contains(k), sum)
    }
    pub(crate) fn invalidate_slot(
        &mut self,
        slot: Slot,
        off: usize,
        len: usize,
        sum: &mut Grid<'_>,
    ) -> Result<(), Error> {
        let name = slot.form.name();
        let kn = !self.mx4_kn.entries.is_empty() && matches!(name, "mxfp4" | "mxfp4p");
        let sh = !self.mx4_kn.shadows.is_empty()
            && self.base.held.is_weight_slot(slot)
            && tessera_steps::fp4_shadow::source_form(name);
        if kn || sh {
            let p = device_buf::<D>(self.base.held.get(slot)).device_ptr()
                + (slot.start() + off) as u64;
            self.remove_caches(
                |&(_, s, b, ..)| kn && spans_overlap(s, b, p, len),
                |_, e| sh && any_overlap(&e.spans, p, len),
                sum,
            )?;
        }
        Ok(())
    }
    pub(crate) fn invalidate_mx4_kn(
        &mut self,
        span: Option<(u64, usize)>,
        sum: &mut Grid<'_>,
    ) -> Result<(), Error> {
        self.remove_caches(
            |&(_, s, b, ..)| span.is_none_or(|(base, len)| spans_overlap(s, b, base, len)),
            |_, e| span.is_none_or(|(base, len)| any_overlap(&e.spans, base, len)),
            sum,
        )
    }
    pub(crate) fn remove_caches(
        &mut self,
        drop_kn: impl Fn(&Key) -> bool,
        drop_sh: impl Fn(&ShadowKey, &ShadowEntry<D>) -> bool,
        sum: &mut Grid<'_>,
    ) -> Result<(), Error> {
        let hit_kn = self.mx4_kn.entries.keys().any(&drop_kn);
        let hit_sh = self.mx4_kn.shadows.iter().any(|(k, v)| drop_sh(k, v));
        if hit_kn || hit_sh {
            pause_grid(sum)?;
            self.clear_graphs()?;
            self.finish_ctx()?;
            if hit_kn {
                self.mx4_kn.entries.retain(|k, _| !drop_kn(k));
            }
            if hit_sh {
                self.mx4_kn.shadows.retain(|k, v| !drop_sh(k, v));
            }
            self.sync_ledger();
        }
        Ok(())
    }
}
