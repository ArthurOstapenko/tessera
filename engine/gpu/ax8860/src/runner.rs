//! Shared bank, CMM pool, and timing helpers for AX8860P.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::time::Instant;

/// Bank entry in a `qwen4exp-banks.json` manifest.
pub struct BankEntry {
    pub file: String,
    pub offset: u64,
    pub bytes: u64,
}

/// Loads a bank offset manifest from JSON.
pub fn load_bank_map(json_path: &Path) -> Result<HashMap<String, BankEntry>, Box<dyn Error>> {
    let val: serde_json::Value = serde_json::from_slice(&std::fs::read(json_path)?)?;
    let default_file = val
        .get("file")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen4exp-banks.bin")
        .to_string();
    let banks = val
        .get("banks")
        .and_then(|v| v.as_object())
        .ok_or("missing banks object in qwen4exp-banks.json")?;
    let mut map = HashMap::with_capacity(banks.len());
    for (name, entry) in banks {
        let file = entry
            .get("file")
            .and_then(|v| v.as_str())
            .unwrap_or(&default_file)
            .to_string();
        let offset = entry
            .get("off")
            .or_else(|| entry.get("offset"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("missing off for bank {name}"))?;
        let bytes = entry
            .get("bytes")
            .or_else(|| entry.get("nbytes"))
            .or_else(|| entry.get("size"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("missing bytes for bank {name}"))?;
        map.insert(
            name.clone(),
            BankEntry {
                file,
                offset,
                bytes,
            },
        );
    }
    Ok(map)
}

/// Microsecond timing summary for repeated NPU runs.
pub struct Timing {
    pub min_us: f64,
    pub med_us: f64,
    pub p95_us: f64,
    pub max_us: f64,
}

/// Runs warmup and timed iterations, returning latency percentiles in microseconds.
pub fn bench_sync<F>(warmup: usize, iters: usize, mut step: F) -> Result<Timing, Box<dyn Error>>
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
#[cfg(feature = "ax8860")]
pub struct CmmPool<'a> {
    ctx: &'a tessera_gpukit::ax8860::Context,
    ptrs: Vec<u64>,
}

#[cfg(feature = "ax8860")]
impl<'a> CmmPool<'a> {
    pub fn new(ctx: &'a tessera_gpukit::ax8860::Context) -> Self {
        Self {
            ctx,
            ptrs: Vec::new(),
        }
    }

    pub fn alloc_cached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        let ptr = self.ctx.alloc_cached(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }

    pub fn alloc_uncached(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        use tessera_gpukit::device::Device;
        let ptr = self.ctx.alloc(bytes)?;
        self.ptrs.push(ptr);
        Ok(ptr)
    }
}

#[cfg(feature = "ax8860")]
impl Drop for CmmPool<'_> {
    fn drop(&mut self) {
        use tessera_gpukit::device::Device;
        for ptr in self.ptrs.drain(..) {
            self.ctx.free(ptr);
        }
    }
}

/// Frees all input and output CMM buffers.
#[cfg(feature = "ax8860")]
pub fn free_io(ctx: &tessera_gpukit::ax8860::Context, inputs: &[u64], outputs: &[u64]) {
    use tessera_gpukit::device::Device;
    for &ptr in inputs.iter().chain(outputs) {
        ctx.free(ptr);
    }
}

/// Parses `<kdir> [--iters N] [--warmup W]` CLI arguments.
#[cfg(feature = "ax8860")]
pub fn parse_kdir_args(
    usage: &str,
    default_iters: usize,
    default_warmup: usize,
    allow_dry_loop40: bool,
) -> Result<(String, usize, usize, bool), Box<dyn std::error::Error>> {
    let mut kdir: Option<String> = None;
    let mut iters = default_iters;
    let mut warmup = default_warmup;
    let mut dry_loop40 = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--iters" => iters = args.next().ok_or("missing value for --iters")?.parse()?,
            "--warmup" => warmup = args.next().ok_or("missing value for --warmup")?.parse()?,
            "--dry-run-loop40" if allow_dry_loop40 => dry_loop40 = true,
            other if kdir.is_none() => kdir = Some(other.to_string()),
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }
    let kdir = kdir.ok_or(usage)?;
    Ok((kdir, iters, warmup, dry_loop40))
}

/// Allocates and zeroes all input and output CMM buffers.
#[cfg(feature = "ax8860")]
pub fn alloc_zeroed_io(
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
