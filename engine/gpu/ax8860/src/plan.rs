//! Multi-stage AX8860P dispatch plan with zero-copy CMM chaining.

use std::time::Instant;

use tessera_gpukit::Error;
use tessera_gpukit::ax8860::{Context, Kernel};

/// One `.axmodel` execution stage inside a multi-layer plan.
#[derive(Clone)]
pub(crate) struct Stage {
    pub name: String,
    pub kernel: Kernel,
    pub inputs: Vec<u64>,
    pub outputs: Vec<u64>,
}

/// Ordered sequence of AX8860P stages sharing CMM buffers.
#[derive(Clone, Default)]
pub(crate) struct Plan {
    pub stages: Vec<Stage>,
}

impl Plan {
    /// Append a stage whose CMM buffers are pre-allocated.
    pub fn push(
        &mut self,
        name: impl Into<String>,
        kernel: Kernel,
        inputs: Vec<u64>,
        outputs: Vec<u64>,
    ) {
        self.stages.push(Stage {
            name: name.into(),
            kernel,
            inputs,
            outputs,
        });
    }

    /// Execute all stages sequentially, returning per-stage microseconds.
    pub fn run(&self, ctx: &Context) -> Result<Vec<f64>, Error> {
        let mut elapsed = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            let t0 = Instant::now();
            ctx.run_sync(&stage.kernel, &stage.inputs, &stage.outputs)?;
            elapsed.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        Ok(elapsed)
    }
}

/// Effective layer passes for a looped transformer architecture.
pub(crate) fn effective_passes(
    total_layers: usize,
    core_start: usize,
    core_end: usize,
    num_passes: usize,
) -> usize {
    let core = core_end.saturating_sub(core_start).min(total_layers);
    let non_core = total_layers.saturating_sub(core);
    non_core + core.saturating_mul(num_passes)
}

/// Projected token latency (ms) and throughput (tok/s).
pub(crate) fn project_token_rate(layer_us: f64, passes: usize) -> (f64, f64) {
    let total_ms = (layer_us * passes as f64) / 1e3;
    let tok_s = if total_ms > 0.0 { 1e3 / total_ms } else { 0.0 };
    (total_ms, tok_s)
}
