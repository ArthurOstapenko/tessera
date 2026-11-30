//! Plan switching: cached tables, binding, and kernel compilation.

use super::Runner;
use super::tally::Tally;
use crate::cache::Prepared;
use crate::marks;
use crate::paged;
use std::time::Instant;
use tessera_gpukit::device::{Device, cached_prefixed, cached_source, source_ready};
use tessera_gpukit::launch::Launch;
use tessera_lower::Plan;
use tessera_mem::Buffer;
use tessera_run::Error;
use tessera_run::kernels::{self, Job, Pending};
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
        let mut plan = Plan::default();
        let mut launches = Vec::new();
        self.base.swap(&mut plan, &mut launches);
        let saved = Prepared {
            plan,
            launches,
            kernels: std::mem::take(&mut self.kernels),
            planned: std::mem::take(&mut self.planned),
            entries: std::mem::take(&mut self.entries),
            uses: std::mem::take(&mut self.uses),
            waits: std::mem::take(&mut self.waits),
            resident: std::mem::take(&mut self.resident),
            planned_marked: std::mem::take(&mut self.planned_marked),
            attrs: std::mem::take(&mut self.attrs),
            range_dims: std::mem::take(&mut self.range_dims),
            bound,
            ptrs,
            bound_gen,
            beside,
        };
        self.plans.insert(id, saved);
    }

    /// Installs a cached plan's tables as active.
    fn restore_plan(&mut self, mut cached: Prepared<<D as Device>::Kernel>, reuse_bound: bool) {
        self.base.swap(&mut cached.plan, &mut cached.launches);
        self.kernels = cached.kernels;
        self.planned = cached.planned;
        self.entries = cached.entries;
        self.uses = cached.uses;
        self.waits = cached.waits;
        self.resident = cached.resident;
        self.planned_marked = cached.planned_marked;
        self.attrs = cached.attrs;
        self.range_dims = cached.range_dims;
        if reuse_bound {
            self.base.held.restore_bound(cached.bound);
            self.ptrs = cached.ptrs;
            self.base.beside = cached.beside;
        }
    }

    /// Reads each step's compiled resource counts.
    fn read_attrs(&mut self, plan: &Plan) {
        self.attrs = kernels::step_attrs(
            self.ctx,
            plan,
            &self.kernels,
            &self.resident,
            self.overrides.as_ref(),
        );
    }

    /// Finishes switching to a plan whose kernels are already built.
    fn rebind(&mut self, plan: &Plan) -> Result<(), Error> {
        self.apply();
        if self.overrides.is_some() {
            self.read_attrs(plan);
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
        mut sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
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
            self.restore_plan(cached, true);
            self.kv.bind(&self.base.plan);
            self.apply();
            if self.overrides.is_some() || self.grid.get_mut().is_some() {
                let active = std::mem::take(&mut self.base.plan);
                if self.overrides.is_some() {
                    self.read_attrs(&active);
                }
                let res = self.ready(&active);
                self.base.plan = active;
                res?;
            }
            self.sync_grid();
            return Ok(());
        }
        if self.pager.is_none()
            && self
                .base
                .budget
                .is_some_and(|l| plan.buffers.iter().map(|&b| b as u64).sum::<u64>() > l)
            && let Some(g) = sum.as_deref_mut()
        {
            g.pause()?;
        }
        let prev_bound = self.base.held.bound_indices().to_vec();
        let prev_ptrs = self.ptrs.clone();
        let prev_gen = (!self.dirty).then_some(self.base.held.generation());
        let prev_beside = self.base.beside;
        let plan = paged::prepare(&mut self.pager, self.ctx, plan, &self.base)?;
        let pager = self.pager.as_ref();
        let sized = |w, p| pager.and_then(|g| g.slot_bytes(w, p));
        let plan = self.base.held.reuse_weights(plan.as_ref(), sized);
        let plan = plan.as_ref();
        let extra = paged::fit(&mut self.pager, self.ctx, plan, self.base.budget)?;
        self.base.beside = extra;
        if pending {
            self.base.validate(plan, extra)?;
        } else if !self.base.fresh_with(plan, extra)? {
            return Ok(());
        }
        let (ctx, unified) = (self.ctx, self.ctx.unified());
        let alloc_start = self.base.profile.is_some().then(Instant::now);
        let mut allocated = false;
        self.dirty = true;
        let before = self.retired.len();
        let mut bind_once = |this: &mut Self, sum: &mut Option<&mut (dyn Sum + 'static)>| {
            let pager = this.pager.as_ref();
            let sized = |w, p| pager.and_then(|g| g.slot_bytes(w, p));
            this.base
                .held
                .bind_sized(plan, sized, &mut this.retired, |zone, bytes, holds| {
                    allocated = true;
                    if let Some(g) = sum.as_deref_mut() {
                        g.pause()?;
                    }
                    let buffer = crate::kv::alloc_buf(ctx, unified, bytes, holds)?;
                    Ok(Buffer::new(zone, buffer))
                })
        };
        let bound = match bind_once(self, &mut sum) {
            Ok(r) => Ok(r),
            Err(_) if self.base.held.grows_large_scratch(plan) => {
                // Free large scratch before retrying to avoid peak overlap.
                if let Some(pager) = &mut self.pager {
                    pager.unlend(self.ctx, None)?;
                }
                self.base.held.drop_scratch(&mut self.retired);
                self.retire(sum.as_deref_mut(), true)?;
                bind_once(self, &mut sum)
            }
            Err(e) => Err(e),
        };
        let replaced = match bound {
            Ok(r) => r,
            Err(e) => {
                // Keep retired buffers alive until graphs evict and stream syncs.
                let _ = self.retire(sum.as_deref_mut(), true);
                return Err(e);
            }
        };
        let retired_count = self.retired.len() - before;
        if replaced || !self.retired.is_empty() || !self.evicted.is_empty() {
            self.retire(sum.as_deref_mut(), false)?;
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
            return self.rebind(plan);
        }
        if plan.id != 0
            && let Some(cached) = self.plans.remove(&plan.id)
        {
            self.stash_plan(prev_bound, prev_ptrs, prev_gen, prev_beside);
            self.restore_plan(cached, false);
            return self.rebind(plan);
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
        let can_mark = tessera_codegen::Dialect::of(D::BACKEND) != tessera_codegen::Dialect::Metal;
        let mut planned_marked = Vec::with_capacity(plan.steps.len());
        for (i, step) in plan.steps.iter().enumerate() {
            let marked = can_mark
                && !resident[i]
                && kernels::fixed_text(&step.kernel.source(), D::BACKEND)
                    .is_some_and(|(text, _)| text.contains("TS_MARK"));
            planned_marked.push(marked);
        }
        let mut kernels = Vec::with_capacity(plan.steps.len());
        let mut waits = Vec::with_capacity(plan.steps.len());
        let ready = |job: Job| match job {
            Job::Fixed { text, entry } => match text.contains("TS_MARK") {
                true => source_ready::<D>(marks::OFF, text, entry),
                false => source_ready::<D>("", text, entry),
            },
            Job::Made { text, entry } => ctx.image_cached(text, entry),
        };
        let jobs = self.compiled.pending(&plan.steps, D::BACKEND, ready);
        let tally = Tally::new(
            &self.base.building,
            jobs.len(),
            plan.steps.len().saturating_sub(jobs.len()),
        );
        let built = super::build::all(ctx, &jobs, &tally)?;
        tally.finish();
        for (job, kernel) in jobs.iter().zip(built) {
            if let Pending::Made { at, .. } = job {
                for key in at {
                    self.compiled.adopt(key, kernel.clone());
                }
            }
        }
        for step in &plan.steps {
            let fixed = |text: &'static str, entry: &'static str| -> Result<_, Error> {
                match text.contains("TS_MARK") {
                    true => Ok(cached_prefixed::<D>(marks::OFF, text, entry)?),
                    false => Ok(cached_source::<D>(text, entry)?),
                }
            };
            let made = |s: &str, e: &str| -> Result<_, Error> { Ok(ctx.compile(s, e)?) };
            // Generated kernels wait on `griddepcontrol`. Fixed ones do not.
            let (kernel, generated) = self.compiled.get(step, D::BACKEND, fixed, made)?;
            kernels.push(kernel);
            waits.push(generated);
        }
        if self.base.plan.id != plan.id {
            self.stash_plan(prev_bound, prev_ptrs, prev_gen, prev_beside);
        }
        self.range_dims.clear();
        self.planned = kernels.clone();
        self.kernels = kernels;
        self.waits = waits;
        self.resident = resident;
        self.planned_marked = planned_marked;
        self.index(plan);
        self.apply();
        self.read_attrs(plan);
        if self.log_attrs || self.base.profile.is_some() {
            kernels::log_spills(plan, &self.attrs, &mut self.spills);
        }
        self.sync_grid();
        self.ready(plan)?;
        self.base.adopt(plan);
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
}
