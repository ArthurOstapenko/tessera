//! Multi-slot runner for step graphs with kept state.

#[cfg(test)]
mod step_graph_test;

use crate::Error;
use tessera_engine_hooks::{context_bucket, lanes, resolve_engine, stored_device};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{DimName, EntryKind, Graph};
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, Recipe, Settings, Wants, Weight};
use tessera_run::{Error as RunError, Run, open};

const VARY: [DimName; 2] = [Context, Segments];

fn init_sizes(graph: &Graph, slots: usize) -> Vec<(DimName, u64)> {
    let mut s = vec![(Seqs, slots as u64), (Rows, 1), (Context, 1), (Segments, 1)];
    if graph.dims.iter().any(|d| d.name == Picks) {
        s.push((Picks, 1));
    }
    s
}

/// Runs arbitrary multi-slot step graphs while keeping KV/recurrent state.
pub struct StepRunner {
    graph: Graph,
    runner: Box<dyn Run>,
    device: Device,
    plans: Cache,
    context: usize,
    slots: usize,
    lanes: Option<lanes::Lanes>,
    min_pool_pages: usize,
    max_pool_pages: usize,
}

impl StepRunner {
    /// Opens `graph` with kept state up to `context` positions.
    pub fn open(
        graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let slots = graph
            .dims
            .iter()
            .find(|d| d.name == Seqs)
            .map_or(1, |d| d.size.max() as usize);
        let device = Device::guess(settings).with(recipe);
        let (alloc_rows, min_pool_pages, max_pool_pages) =
            lanes::dynamic_kv_bounds(recipe, slots, context, &device);
        let device = match alloc_rows {
            Some(r) => device.with_kept_alloc(Some(r)),
            None => device,
        };
        let mut plans = Cache::default();
        let first = init_sizes(&graph, slots);
        let mut probe = first.clone();
        for (d, n) in &mut probe {
            if *d == Context {
                *n = context_bucket(1, context);
            }
        }
        let device = resolve_engine(&device, &graph, 0, &probe)?;
        let (plan, _) = plans.wanting(&graph, 0, Wants::ALL, &first, &VARY, &device)?;
        let pool = plan.pool_pages;
        let lanes = plan.table.zip(recipe.kept.page()).map(|(t, page)| {
            lanes::Lanes::new(page, t.len, slots, if pool > 0 { pool } else { t.len })
        });
        let mut runner = open(plan.clone(), settings)?;
        let device = stored_device(runner.as_mut(), recipe, settings, None, true)?
            .with_kept_alloc(alloc_rows);
        let device = resolve_engine(&device, &graph, 0, &probe)?;
        Ok(Self {
            graph,
            runner,
            device,
            plans,
            context,
            slots,
            lanes,
            min_pool_pages,
            max_pool_pages,
        })
    }

    /// Loads weight `w` at index `at`.
    pub fn load_one(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
        self.runner.load_weight(at, w).map_err(Error::from)
    }

    /// The underlying traced graph.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Resizes single-slot paged KV pool when context grows.
    fn ensure_pool(&mut self, ctx: usize) -> Result<(), Error> {
        let Some(lanes) = &self.lanes else {
            return Ok(());
        };
        let (cur, page) = (lanes.pages(), lanes.page);
        if self.slots != 1 || cur >= self.max_pool_pages {
            return Ok(());
        }
        let need = ctx.div_ceil(page);
        if need <= cur {
            return Ok(());
        }
        let target = (cur * 2)
            .max(need)
            .clamp(self.min_pool_pages, self.max_pool_pages);
        let old = self.device.clone();
        self.device = old.clone().with_kept_alloc(Some(target * page));
        self.plans.clear();
        let first = init_sizes(&self.graph, self.slots);
        let res = self
            .plans
            .wanting(&self.graph, 0, Wants::ALL, &first, &VARY, &self.device)
            .map(|(p, _)| p.clone())
            .map_err(Error::from)
            .and_then(|p| Ok(self.runner.replan(&p)?));
        if let Err(e) = res {
            self.device = old;
            self.plans.clear();
            return Err(e);
        }
        if let Some(lanes) = &mut self.lanes {
            lanes.set_pool(target);
        }
        Ok(())
    }

    /// Executes `entry` on `inputs`, returning every output in `wants`.
    pub fn run_step(
        &mut self,
        entry: usize,
        inputs: &[Tensor],
        rows: usize,
        furthest_pos: usize,
        segments: usize,
        wants: Wants,
    ) -> Result<Vec<Tensor>, Error> {
        let is_forward = self.graph.entries[entry].kind == EntryKind::Forward;
        let (sizes, vary): (Vec<(DimName, u64)>, &[DimName]) = if is_forward {
            (vec![(Rows, rows as u64)], &[])
        } else {
            let ctx = context_bucket(furthest_pos + 1, self.context);
            self.ensure_pool(ctx as usize)?;
            (
                vec![
                    (Seqs, self.slots as u64),
                    (Rows, rows as u64),
                    (Context, ctx),
                    (Segments, segments.max(1) as u64),
                ],
                &VARY,
            )
        };
        let (plan, bound) =
            self.plans
                .wanting(&self.graph, entry, wants, &sizes, vary, &self.device)?;
        let outputs: Vec<_> = plan.outputs.iter().map(|o| o.slot).collect();
        let plan_in = plan.inputs.clone();
        let table = plan.table;
        self.runner.replan(plan)?;
        if let (Some(table), Some(lanes)) = (table, self.lanes.as_mut()) {
            for (offset, bytes) in lanes.take_dirty() {
                self.runner.held_mut().upload_at(table, offset, &bytes)?;
            }
        }
        self.runner.bind_all(&bound);
        if inputs.len() != plan_in.len() {
            return Err(RunError::InputCount.into());
        }
        for (at, (slot, tensor)) in plan_in.iter().copied().zip(inputs).enumerate() {
            if tensor.len() != slot.len || tensor.dtype() != slot.form.dtype() {
                return Err(RunError::InputShape(at).into());
            }
            self.runner.write(slot, tensor.view())?;
        }
        let steps = self.runner.plan().steps.len();
        self.runner.submit(0..steps)?;
        outputs
            .into_iter()
            .map(|slot| self.runner.read(slot).map_err(Error::from))
            .collect()
    }
}
