//! Plan switching: cached tables, binding, and kernel compilation.

use super::Runner;
use super::tally::Tally;
use crate::cache::Prepared;
use crate::marks;
use crate::paged;
use std::borrow::Cow;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_prefixed, cached_source};
use tessera_gpukit::launch::Launch;
use tessera_lower::Plan;
use tessera_mem::Buffer;
use tessera_run::Error;
use tessera_run::kernels::{self, Pending};
use tessera_run::overrides;
use tessera_run::rank::Sum;

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Moves the active plan's tables into the plan cache.
    fn stash_plan(
        &mut self,
        bound: Vec<usize>,
        ptrs: Vec<u64>,
        bound_gen: Option<u64>,
        beside: u64,
    ) {
        let id = self.base.plan.id;
        if id == 0 {
            return;
        }
        let mut plan = Arc::new(Plan::default());
        self.base.swap(&mut plan);
        let weight = plan.steps.len().max(1);
        let saved = Prepared {
            plan,
            kernels: std::mem::take(&mut self.kernels),
            planned: std::mem::take(&mut self.planned),
            entries: std::mem::take(&mut self.entries),
            uses: std::mem::take(&mut self.uses),
            planned_waits: std::mem::take(&mut self.planned_waits),
            waits: std::mem::take(&mut self.waits),
            resident: std::mem::take(&mut self.resident),
            planned_marked: std::mem::take(&mut self.planned_marked),
            step_marked: std::mem::take(&mut self.step_marked),
            swaps: self.swaps,
            attrs: std::mem::take(&mut self.attrs),
            range_dims: std::mem::take(&mut self.range_dims),
            bound,
            ptrs,
            bound_gen,
            beside,
        };
        for old in self.plans.insert_weighted(id, saved, weight) {
            if let Some(pager) = &mut self.pager {
                pager.forget(old.plan.id);
            }
        }
    }

    /// Installs a cached plan. True if later reloads outdate it.
    fn restore_plan(
        &mut self,
        mut cached: Prepared<<D as Device>::Kernel>,
        reuse_bound: bool,
    ) -> bool {
        self.base.swap(&mut cached.plan);
        self.kernels = cached.kernels;
        self.planned = cached.planned;
        self.entries = cached.entries;
        if let Some(files) = &mut self.overrides {
            files.want(self.entries.iter().map(|(e, _)| e.as_str()));
        }
        self.uses = cached.uses;
        self.planned_waits = cached.planned_waits;
        self.waits = cached.waits;
        self.resident = cached.resident;
        self.planned_marked = cached.planned_marked;
        self.step_marked = cached.step_marked;
        self.attrs = cached.attrs;
        self.range_dims = cached.range_dims;
        if reuse_bound {
            self.base.held.restore_bound(cached.bound);
            self.ptrs = cached.ptrs;
            self.base.beside = cached.beside;
        }
        cached.swaps != self.swaps
    }

    /// Gives each step its file's kernel, else the plan's.
    pub(super) fn apply(&mut self) {
        self.waits.clone_from(&self.planned_waits);
        self.step_marked.clone_from(&self.planned_marked);
        let Some(files) = &self.overrides else {
            return;
        };
        let can_mark = tessera_codegen::Dialect::of(D::BACKEND) == tessera_codegen::Dialect::Cuda;
        for (i, kernel) in self.kernels.iter_mut().enumerate() {
            let entry = &self.entries[self.uses[i]].0;
            let overridden = files.kernel(entry);
            *kernel = overridden.unwrap_or(&self.planned[i]).clone();
            if overridden.is_some() {
                self.waits[i] = false;
            }
            if can_mark
                && !self.resident[i]
                && let Some(text) = files.text(entry)
            {
                self.step_marked[i] = text.contains("TS_MARK");
            }
        }
    }

    /// Reads each step's compiled resource counts.
    fn read_attrs(&mut self, plan: &Plan, ids: Option<&[usize]>) {
        self.attrs = kernels::step_attrs(
            self.ctx,
            plan,
            &self.kernels,
            &self.resident,
            self.overrides.as_ref(),
            ids,
        );
    }

    /// Finishes switching to a plan whose kernels are already built.
    fn rebind(&mut self, plan: &Plan, stale: bool) -> Result<(), Error> {
        if stale {
            self.apply();
            if self.overrides.is_some() {
                self.read_attrs(plan, None);
            }
        }
        self.sync_grid();
        self.ready(plan)?;
        self.dirty = false;
        Ok(())
    }

    /// Replans, pausing `sum` before any allocation or compilation.
    pub(crate) fn replan_with(
        &mut self,
        plan: &Plan,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        self.replan_inner(plan, None, sum)
    }

    /// Replans from a shared `Arc<Plan>`, avoiding deep plan clones.
    pub(crate) fn replan_shared_with(
        &mut self,
        plan: Arc<Plan>,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let ptr = Arc::clone(&plan);
        self.replan_inner(&ptr, Some(plan), sum)
    }

    fn replan_inner(
        &mut self,
        plan: &Plan,
        shared: Option<Arc<Plan>>,
        mut sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        if self.poisoned {
            // Require a full context drain before clearing late-failure poison.
            self.ctx.finish()?;
            self.poisoned = false;
            self.fence.clear();
        }
        let pending = self.dirty || !self.retired.is_empty() || !self.evicted.is_empty();
        if !pending && plan.id != 0 && plan.id == self.base.plan.id {
            return Ok(());
        }
        if !self.dirty {
            self.flush_stamps()?;
        }
        self.base.shared_bus |= sum.as_deref().is_some_and(|s| s.shares_bus());
        if !pending
            && self.pager.is_none()
            && plan.id != 0
            && self.plans.get(&plan.id).is_some_and(|c| {
                c.bound_gen == Some(self.base.held.generation()) && c.beside == self.base.beside
            })
        {
            let cached = self.plans.remove(&plan.id).expect("cached plan present");
            let prev_bound = self.base.held.bound_indices().to_vec();
            let prev_ptrs = std::mem::take(&mut self.ptrs);
            let prev_gen = Some(self.base.held.generation());
            let prev_beside = self.base.beside;
            self.stash_plan(prev_bound, prev_ptrs, prev_gen, prev_beside);
            let stale = self.restore_plan(cached, true);
            self.kv.bind(&self.base.plan);
            if stale {
                self.apply();
            }
            if (stale && self.overrides.is_some()) || self.grid.get_mut().is_some() {
                let active = Arc::clone(&self.base.plan);
                if stale && self.overrides.is_some() {
                    self.read_attrs(&active, None);
                }
                self.ready(&active)?;
            }
            self.sync_grid();
            return Ok(());
        }
        let stage = (tessera_run::run::stage_bytes(plan) as u64).max(self.base.stage);
        let plan_bytes: u64 = plan.buffers.iter().map(|&b| b as u64).sum();
        if self.base.budget.is_some_and(|l| {
            plan_bytes + stage + self.tap_stage.alloc_bytes() + self.stash.alloc_bytes() > l
        }) {
            self.stash.clear();
            self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
        }
        let fixed = stage + self.tap_stage.alloc_bytes();
        let reserve = fixed + self.stash.alloc_bytes();
        if self.pager.is_none()
            && self.base.budget.is_some_and(|l| plan_bytes + reserve > l)
            && let Some(g) = sum.as_deref_mut()
        {
            g.pause()?;
        }
        let prev_bound = self.base.held.bound_indices().to_vec();
        let prev_ptrs = self.ptrs.clone();
        let prev_gen = (!self.dirty).then_some(self.base.held.generation());
        let prev_beside = self.base.beside;
        let staged = paged::prepare(&mut self.pager, self.ctx, plan, &self.base, reserve)?;
        let pager = self.pager.as_ref();
        let sized = |w, p| pager.and_then(|g| g.slot_bytes(w, p));
        let reused = self.base.held.reuse_weights(staged.as_ref(), sized);
        let unmodified = matches!(staged, Cow::Borrowed(_)) && matches!(reused, Cow::Borrowed(_));
        let plan = reused.as_ref();
        let expanded: u64 = plan.buffers.iter().map(|&b| b as u64).sum();
        let mut reserve = reserve;
        if (self.stash.alloc_bytes() > 0 || self.tap_stage.alloc_bytes() > 0)
            && self.base.budget.is_some_and(|l| expanded + reserve > l)
        {
            self.stash.clear();
            self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
            reserve = stage + self.tap_stage.alloc_bytes();
        }
        let budget = self.base.budget.map(|l| l.saturating_sub(reserve));
        let extra = paged::fit(&mut self.pager, self.ctx, plan, budget)?;
        self.base.beside = extra;
        if self.tap_stage.alloc_bytes() > 0
            && let Some(l) = self.base.budget
        {
            let used = self.base.held.total().max(expanded) + extra + stage;
            if used + self.tap_stage.alloc_bytes() > l {
                self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
                let planned = used + self.tap_stage.alloc_bytes();
                if self.tap_stage.alloc_bytes() > 0 && planned > l {
                    return Err(Error::OverBudget { planned, budget: l });
                }
            }
            reserve = stage + self.tap_stage.alloc_bytes() + self.stash.alloc_bytes();
        }
        if pending {
            self.base.validate(plan, extra + reserve)?;
        } else if !self.base.fresh_with(plan, extra + reserve)? {
            return Ok(());
        }
        if stage > self.base.stage {
            if let Some(g) = sum.as_deref_mut() {
                g.pause()?;
            }
            // Pending scatters may read the old stage.
            if self.snaps.stage.is_some() {
                self.ctx.finish()?;
            }
            self.snaps.stage = Some(DeviceBuffer::alloc(self.ctx, stage as usize)?);
            self.base.stage = stage;
        }
        let (ctx, unified) = (self.ctx, self.ctx.unified());
        let alloc_start = self.base.profile.is_some().then(Instant::now);
        let mut allocated = false;
        self.dirty = true;
        let before = self.retired.len();
        let mut bind_once = |this: &mut Self, sum: &mut Option<&mut (dyn Sum + 'static)>| {
            let pager = this.pager.as_ref();
            let sized = |w, p| pager.and_then(|g| g.slot_bytes(w, p));
            let fence = &this.fence;
            this.base
                .held
                .bind_sized(plan, sized, &mut this.retired, |zone, bytes, holds| {
                    allocated = true;
                    if let Some(g) = sum.as_deref_mut() {
                        g.pause()?;
                    }
                    let buffer = crate::kv::alloc_buf(ctx, unified, bytes, holds, fence)?;
                    Ok(Buffer::new(zone, buffer))
                })
        };
        let bound = match bind_once(self, &mut sum) {
            Ok(r) => Ok(r),
            Err(_)
                if self.stash.alloc_bytes() > 0
                    || self.tap_stage.alloc_bytes() > 0
                    || self.base.held.grows_large_scratch(plan) =>
            {
                // Free scratch or stash before retrying bind.
                if let Some(pager) = &mut self.pager {
                    pager.unlend(self.ctx, None)?;
                }
                if self.base.held.grows_large_scratch(plan) {
                    self.base.held.drop_scratch(&mut self.retired);
                }
                self.stash.clear();
                self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
                self.retire(sum.as_deref_mut(), true)?;
                bind_once(self, &mut sum)
            }
            Err(e) => Err(e),
        };
        if (self.stash.alloc_bytes() > 0 || self.tap_stage.alloc_bytes() > 0)
            && self.base.budget.is_some_and(|l| {
                self.base.held.total()
                    + extra
                    + stage
                    + self.tap_stage.alloc_bytes()
                    + self.stash.alloc_bytes()
                    > l
            })
        {
            self.stash.clear();
            self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
        }
        let replaced = match bound {
            Ok(r) => r,
            Err(e) => {
                // Keep retired buffers alive until graphs evict and stream syncs.
                let _ = self.retire(sum.as_deref_mut(), true);
                return Err(e);
            }
        };
        let retired_count = self.retired.len().saturating_sub(before);
        if replaced || !self.retired.is_empty() || !self.evicted.is_empty() {
            self.retire(sum.as_deref_mut(), false)?;
        }
        if self.tap_stage.alloc_bytes() > 0
            && let Some(l) = self.base.budget
        {
            let planned = self.base.held.total() + extra + stage + self.tap_stage.alloc_bytes();
            if planned > l {
                self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
                let planned = self.base.held.total() + extra + stage + self.tap_stage.alloc_bytes();
                if self.tap_stage.alloc_bytes() > 0 && planned > l {
                    return Err(Error::OverBudget { planned, budget: l });
                }
            }
        }
        if (allocated || retired_count > 0)
            && let Some(t0) = alloc_start
        {
            self.note_cold(
                "plan: alloc",
                t0,
                format_args!("plan={} retired={retired_count}", plan.id),
            );
        }
        self.ptrs = self.bound_ptrs();
        self.kv.bind(plan);
        if let Some(pager) = &mut self.pager {
            // Loans above this plan's scratch stay. The rest go cold.
            let tail = self.base.held.scratch_tail(plan);
            let tail = tail.map(|(buf, need)| {
                let held = super::device_buf::<D>(buf);
                (held.device_ptr(), held.size(), need)
            });
            pager.unlend(self.ctx, tail)?;
        }
        if plan.id != 0 && plan.id == self.base.plan.id && self.kernels.len() == plan.steps.len() {
            return self.rebind(plan, false);
        }
        if plan.id != 0
            && let Some(cached) = self.plans.remove(&plan.id)
        {
            self.stash_plan(prev_bound, prev_ptrs, prev_gen, prev_beside);
            let stale = self.restore_plan(cached, false);
            return self.rebind(plan, stale);
        }
        let compile_start = self.base.profile.is_some().then(Instant::now);
        if let Some(g) = sum {
            g.pause()?;
        }
        let resident: Vec<bool> = plan
            .steps
            .iter()
            .map(|s| s.kernel.resident().is_some())
            .collect();
        let can_mark = tessera_codegen::Dialect::of(D::BACKEND) == tessera_codegen::Dialect::Cuda;
        let n = plan.steps.len();
        let (mut kernels, mut waits) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut ids, mut planned_marked) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let jobs =
            (self.compiled).pending(&plan.steps, D::BACKEND, |j| super::build::ready(ctx, j));
        let ready = plan.steps.len().saturating_sub(jobs.len());
        self.build_jobs(&jobs, ready)?;
        for (i, step) in plan.steps.iter().enumerate() {
            let fixed =
                |text: &'static str, entry: &'static str, marked: bool| -> Result<_, Error> {
                    match marked {
                        true => Ok(cached_prefixed::<D>(marks::OFF, text, entry)?),
                        false => Ok(cached_source::<D>(text, entry)?),
                    }
                };
            let made = |s: &str, e: &str| -> Result<_, Error> { Ok(ctx.compile(s, e)?) };
            // Generated and `pdl` kernels wait on `griddepcontrol`.
            let got = self.compiled.get(step, D::BACKEND, fixed, made)?;
            kernels.push(got.kernel);
            waits.push(got.waits);
            ids.push(got.id);
            planned_marked.push(can_mark && !resident[i] && got.marked);
        }
        if self.base.plan.id != plan.id {
            self.stash_plan(prev_bound, prev_ptrs, prev_gen, prev_beside);
        }
        self.range_dims.clear();
        self.planned = if self.overrides.is_some() {
            kernels.clone()
        } else {
            Vec::new()
        };
        self.kernels = kernels;
        self.planned_waits = waits;
        self.resident = resident;
        self.planned_marked = planned_marked;
        self.index(plan);
        self.apply();
        self.read_attrs(plan, Some(&ids));
        if self.log_attrs || self.base.profile.is_some() {
            kernels::log_spills(plan, &self.attrs, &mut self.spills);
        }
        self.sync_grid();
        self.ready(plan)?;
        match shared.filter(|_| unmodified) {
            Some(arc) => self.base.adopt_shared(arc),
            None => self.base.adopt(plan),
        }
        self.dirty = false;
        if let Some(t0) = compile_start {
            self.note_cold(
                "plan: compile",
                t0,
                format_args!("plan={} steps={}", plan.id, plan.steps.len()),
            );
        }
        Ok(())
    }

    /// Builds `jobs` and keeps each generated kernel by its keys.
    pub(super) fn build_jobs(&mut self, jobs: &[Pending], ready: usize) -> Result<(), Error> {
        let tally = Tally::new(&self.base.building, jobs.len(), ready);
        let built = super::build::all(self.ctx, jobs, &tally)?;
        tally.finish();
        for (job, kernel) in jobs.iter().zip(built) {
            if let Pending::Made { at, .. } = job {
                for key in at {
                    self.compiled.adopt(key, kernel.clone());
                }
            }
        }
        Ok(())
    }

    /// Notes each step's entry, once per distinct entry.
    fn index(&mut self, plan: &Plan) {
        (self.entries, self.uses) = (Vec::new(), Vec::new());
        let Some(files) = &mut self.overrides else {
            return;
        };
        let mut variants = HashSet::new();
        for (i, step) in plan.steps.iter().enumerate() {
            let source = step.kernel.source();
            let entry = overrides::entry(&source);
            let at = self.entries.iter().position(|(e, _)| e == entry);
            self.uses.push(at.unwrap_or(self.entries.len()));
            if at.is_none() {
                self.entries.push((entry.to_string(), i));
            }
            if variants.insert((source.hash(), kernels::group(step))) {
                files.know(entry, &overrides::text(step, D::BACKEND));
            }
        }
        files.want(self.entries.iter().map(|(e, _)| e.as_str()));
        // A served model's kernels need files to edit too.
        match self.write_files(plan) {
            Ok(written) if !written.is_empty() => {
                eprintln!("tessera: wrote {} kernel files", written.len())
            }
            Ok(_) => {}
            Err(e) => eprintln!("tessera: kernel files: {e}"),
        }
    }

    /// Writes `plan`'s kernel text as files, keeping existing ones.
    pub(super) fn write_files(&self, plan: &Plan) -> Result<Vec<PathBuf>, Error> {
        let Some(files) = &self.overrides else {
            return Ok(Vec::new());
        };
        let mut written = Vec::new();
        for (entry, step) in &self.entries {
            let text = overrides::text(&plan.steps[*step], D::BACKEND);
            written.extend(files.write(entry, &text)?);
        }
        Ok(written)
    }
    /// Stages alternate weight arenas, rolling back on alloc failure.
    pub(super) fn stage_weights_impl(&mut self, plan: &Plan) -> Result<(), Error> {
        let fatal = |e| Error::fatal("stage weights", e);
        self.base.validate_stage(plan)?;
        if !self.base.held.weights_loaded() {
            self.dirty = true;
            self.base
                .held
                .release_subset_weights(plan, &mut self.retired);
            self.retire(None, false).map_err(fatal)?;
        }
        let (ctx, uni, fence) = (self.ctx, self.ctx.unified(), &self.fence);
        let staged = self.base.held.stage_weights(plan, |zone, bytes, h| {
            Ok(Buffer::new(
                zone,
                crate::kv::alloc_buf(ctx, uni, bytes, h, fence)?,
            ))
        });
        let mut base = (*self.base.plan).clone();
        base.id = Plan::fresh();
        if let Err(err) = staged {
            self.base.held.compact(&mut self.retired);
            self.retire(None, false)
                .and_then(|_| tessera_run::Run::replan_shared(self, Arc::new(base)))
                .map_err(fatal)?;
            return Err(err);
        }
        tessera_run::Run::replan_shared(self, Arc::new(base)).map_err(fatal)?;
        self.base.record_extra_weights(plan);
        Ok(())
    }

    /// Drops unused staged extra weights and rebinds base arenas.
    pub(super) fn drop_extra_weights_impl(&mut self, base: &Plan) -> Result<(), Error> {
        let fatal = |e| Error::fatal("drop extra weights", e);
        tessera_run::Run::check_ready(self)?;
        if self.base.extra_weights.is_empty() {
            return Ok(());
        }
        let extra = self.base.extra_weights.clone();
        let mut base = base.clone();
        base.id = Plan::fresh();
        let (ctx, uni, fence) = (self.ctx, self.ctx.unified(), &self.fence);
        let (budget, mut used) = (
            self.base.budget(),
            self.base
                .held
                .total()
                .saturating_add(self.base.beside)
                .saturating_add(self.base.stage),
        );
        self.base
            .held
            .drop_extra_weights(&base, &extra, &mut self.retired, |zone, bytes, h| {
                let next = tessera_run::held::check_repack_alloc(used, bytes, budget, uni)?;
                let buf = Buffer::new(zone, crate::kv::alloc_buf(ctx, uni, bytes, h, fence)?);
                used = next;
                Ok(buf)
            })?;
        self.dirty = true;
        self.retire(None, false).map_err(fatal)?;
        tessera_run::Run::replan_shared(self, Arc::new(base)).map_err(fatal)?;
        self.base.extra_weights.clear();
        Ok(())
    }
}
