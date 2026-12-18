//! Concurrent host waves over one model.

use super::{Executor, Model, sizes_of};
use tessera_engine_hooks::Error;
use tessera_interp::Tensor;
use tessera_lower::{Cache, Plan};

impl Model {
    /// Runs multiple independent forward inputs concurrently when supported.
    pub fn run_batch(&mut self, batches: &[Vec<Tensor>]) -> Result<Vec<Vec<Tensor>>, Error> {
        if batches.len() <= 1 || !self.buckets.is_empty() {
            let mut out = Vec::with_capacity(batches.len());
            for inputs in batches {
                out.push(self.run(inputs)?);
            }
            return Ok(out);
        }
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        if let Executor::Planned(p) = &mut self.executor {
            let g = &self.graph;
            let (wave_dev, wave_cache) = p.wave_plans.get_or_insert_with(|| {
                let mut dev = p.device.clone();
                let _ = dev.knobs.set("cpu_trellis_a8:target_groups", 1);
                (dev, Cache::default())
            });
            let mut plans = Vec::with_capacity(batches.len());
            let mut can_batch = true;
            for inputs in batches {
                let refs: Vec<&Tensor> = inputs.iter().collect();
                let sizes = sizes_of(g, 0, &self.bounded, &refs)?;
                let (plan, bound) = wave_cache.upto_shared(g, 0, &sizes, &[], wave_dev)?;
                if !bound.is_empty() {
                    can_batch = false;
                    break;
                }
                plans.push(plan);
            }
            if can_batch {
                let refs: Vec<Vec<&Tensor>> = batches.iter().map(|b| b.iter().collect()).collect();
                let jobs: Vec<(&Plan, &[&Tensor])> = plans
                    .iter()
                    .zip(&refs)
                    .map(|(plan, r)| (plan.as_ref(), r.as_slice()))
                    .collect();
                if let Some(outs) = p.runner.run_many(&jobs)? {
                    return Ok(outs);
                }
            }
        }
        let mut out = Vec::with_capacity(batches.len());
        for inputs in batches {
            out.push(self.run(inputs)?);
        }
        Ok(out)
    }
}
