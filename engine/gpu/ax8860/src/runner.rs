//! Shared CMM pool and timing helpers for AX8860P.

use std::error::Error;
use std::time::Instant;

/// Microsecond timing summary for repeated NPU runs.
pub(crate) struct Timing {
    pub min_us: f64,
    pub med_us: f64,
    pub p95_us: f64,
    pub max_us: f64,
}

/// Runs warmup and timed iterations, returning latency percentiles in microseconds.
pub(crate) fn bench_sync<F>(
    warmup: usize,
    iters: usize,
    mut step: F,
) -> Result<Timing, Box<dyn Error>>
where
    F: FnMut() -> Result<(), Box<dyn Error>>,
{
    for _ in 0..warmup {
        step()?;
    }
    let n = iters.max(1);
    let mut times_us = Vec::with_capacity(n);
    for _ in 0..n {
        let t0 = Instant::now();
        step()?;
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times_us.sort_by(|a, b| a.total_cmp(b));
    Ok(Timing {
        min_us: times_us[0],
        med_us: times_us[times_us.len() / 2],
        p95_us: times_us[(times_us.len() * 95) / 100],
        max_us: times_us[times_us.len() - 1],
    })
}

/// Owned pool of AX8860P CMM allocations freed on drop.
pub(crate) struct CmmPool<'a> {
    ctx: &'a tessera_gpukit::ax8860::Context,
    ptrs: Vec<u64>,
}

impl<'a> CmmPool<'a> {
    pub(crate) fn new(ctx: &'a tessera_gpukit::ax8860::Context) -> Self {
        Self {
            ctx,
            ptrs: Vec::new(),
        }
    }

    pub(crate) fn alloc_cached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        let ptr = self.ctx.alloc_cached(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }

    pub(crate) fn alloc_uncached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        use tessera_gpukit::device::Device;
        let ptr = self.ctx.alloc(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }

    pub(crate) fn alloc_zeroed(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        use tessera_gpukit::device::Device;
        let ptr = self.alloc_cached(bytes)?;
        self.ctx.zero(ptr, bytes)?;
        self.ctx.flush_cache(ptr, bytes)?;
        Ok(ptr)
    }
}

impl Drop for CmmPool<'_> {
    fn drop(&mut self) {
        use tessera_gpukit::device::Device;
        for ptr in self.ptrs.drain(..) {
            self.ctx.free(ptr);
        }
    }
}

/// Frees all input and output CMM buffers.
pub(crate) fn free_io(ctx: &tessera_gpukit::ax8860::Context, inputs: &[u64], outputs: &[u64]) {
    use tessera_gpukit::device::Device;
    for &ptr in inputs.iter().chain(outputs) {
        ctx.free(ptr);
    }
}

/// Allocates and zeroes all input and output CMM buffers.
pub(crate) fn alloc_zeroed_io(
    ctx: &tessera_gpukit::ax8860::Context,
    model: &tessera_gpukit::ax8860::Kernel,
    cached: bool,
) -> Result<(Vec<u64>, Vec<u64>, u64, u64), tessera_gpukit::Error> {
    use tessera_gpukit::device::Device;
    let alloc_buf = |bytes: usize| -> Result<u64, tessera_gpukit::Error> {
        if cached {
            ctx.alloc_cached(bytes)
        } else {
            ctx.alloc(bytes)
        }
    };
    let alloc_list = |specs: &[tessera_gpukit::ax8860::IoSpec]| -> Result<(Vec<u64>, u64), tessera_gpukit::Error> {
        let mut ptrs = Vec::with_capacity(specs.len());
        let mut total = 0u64;
        for spec in specs {
            let bytes = spec.bytes.max(64);
            let ptr = alloc_buf(bytes as usize)?;
            ctx.zero(ptr, bytes as usize)?;
            ptrs.push(ptr);
            total += bytes;
        }
        Ok((ptrs, total))
    };
    let (inputs, total_in) = alloc_list(model.inputs())?;
    let (outputs, total_out) = match alloc_list(model.outputs()) {
        Ok(v) => v,
        Err(e) => {
            free_io(ctx, &inputs, &[]);
            return Err(e);
        }
    };
    Ok((inputs, outputs, total_in, total_out))
}
