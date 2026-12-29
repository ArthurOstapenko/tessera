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

    pub fn alloc_zeroed(&mut self, bytes: usize) -> Result<u64, tessera_gpukit::Error> {
        use tessera_gpukit::device::Device;
        let ptr = self.alloc_cached(bytes)?;
        self.ctx.zero(ptr, bytes)?;
        self.ctx.flush_cache(ptr, bytes)?;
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

/// Streams `bytes` from `path` at `offset` into mapped CMM `dst_ptr`.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub fn stream_bank(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &Path,
    offset: u64,
    bytes: usize,
    dst_ptr: u64,
) -> Result<(), Box<dyn Error>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use tessera_gpukit::device::Device;

    let mapped = ctx.mapped(dst_ptr, bytes).ok_or("mapped pointer missing")?;
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let chunk_cap = 64usize * 1024 * 1024;
    let mut done = 0usize;
    while done < bytes {
        let step = (bytes - done).min(chunk_cap);
        let slice = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr().add(done), step) };
        file.read_exact(slice)?;
        done += step;
    }
    ctx.flush_cache(dst_ptr, bytes)?;
    Ok(())
}

/// Loads `path` and prints its input and output tensor specs.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub fn inspect_axmodel(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &Path,
) -> Result<(), Box<dyn Error>> {
    let data = std::fs::read(path)?;
    let model = ctx.load_axmodel(&data)?;
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.axmodel");
    println!(
        "AXMODEL {label} file_bytes={} inputs={} outputs={}",
        data.len(),
        model.inputs().len(),
        model.outputs().len()
    );
    for (i, spec) in model.inputs().iter().enumerate() {
        println!(
            "  in[{i:02}]  bytes={:12} shape={:?}",
            spec.bytes, spec.shape
        );
    }
    for (i, spec) in model.outputs().iter().enumerate() {
        println!(
            "  out[{i:02}] bytes={:12} shape={:?}",
            spec.bytes, spec.shape
        );
    }
    Ok(())
}

/// Returns `(key, inputs)` for the first present manifest kernel.
fn find_kernel_inputs(
    manifest: &serde_json::Value,
    candidates: &[&str],
) -> Result<(String, Vec<String>), Box<dyn Error>> {
    let kernels = manifest
        .get("kernels")
        .and_then(|v| v.as_object())
        .ok_or("missing kernels object in manifest.json")?;
    for &key in candidates {
        if let Some(k) = kernels.get(key) {
            let inputs = k
                .get("in")
                .or_else(|| k.get("inputs"))
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("missing inputs array for kernel {key}"))?;
            let mut out = Vec::with_capacity(inputs.len());
            for inp in inputs {
                out.push(
                    inp.get("name")
                        .and_then(|v| v.as_str())
                        .ok_or("input missing name")?
                        .to_string(),
                );
            }
            return Ok((key.to_string(), out));
        }
    }
    Err(format!("kernel missing from manifest: {candidates:?}").into())
}

/// Configuration for a two-stage (`stage` -> `head`) AX8860P benchmark.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub struct StageSpec<'a> {
    pub stage_file: &'a str,
    pub stage_keys: &'a [&'a str],
    pub head_file: &'a str,
    pub head_keys: &'a [&'a str],
    pub query_count: i32,
    pub valid_tokens: Option<i32>,
    pub fill_positions: bool,
    pub log_every: usize,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn fill_res_in(
    ctx: &tessera_gpukit::ax8860::Context,
    ptr: u64,
    bytes: usize,
) -> Result<(), Box<dyn Error>> {
    use tessera_gpukit::device::Device;
    let mapped = ctx.mapped(ptr, bytes).ok_or("mapped pointer missing")?;
    let slice = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), bytes) };
    for (j, slot) in slice.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *slot = (0.01f32 * (((j % 17) as f32) - 8.0)).to_le_bytes();
    }
    Ok(())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn alloc_zeroed_outputs(
    ctx: &tessera_gpukit::ax8860::Context,
    pool: &mut CmmPool<'_>,
    model: &tessera_gpukit::ax8860::Kernel,
) -> Result<(Vec<u64>, Vec<usize>), Box<dyn Error>> {
    use tessera_gpukit::device::Device;
    let mut ptrs = Vec::with_capacity(model.outputs().len());
    let mut sizes = Vec::with_capacity(model.outputs().len());
    for spec in model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = pool.alloc_cached(bytes)?;
        ctx.zero(ptr, bytes)?;
        ctx.flush_cache(ptr, bytes)?;
        ptrs.push(ptr);
        sizes.push(bytes);
    }
    Ok((ptrs, sizes))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn bind_stage_inputs(
    ctx: &tessera_gpukit::ax8860::Context,
    pool: &mut CmmPool<'_>,
    model: &tessera_gpukit::ax8860::Kernel,
    names: &[String],
    root: &Path,
    banks: &HashMap<String, BankEntry>,
    shared: &mut HashMap<String, u64>,
    stats: &mut (usize, u64, u64),
    spec_cfg: &StageSpec<'_>,
) -> Result<Vec<u64>, Box<dyn Error>> {
    use tessera_gpukit::device::Device;
    let mut ptrs = Vec::with_capacity(model.inputs().len());
    for (i, spec) in model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        let name = &names[i];
        if let Some(bank) = banks.get(name) {
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                ctx,
                &root.join(&bank.file),
                bank.offset,
                bank.bytes as usize,
                ptr,
            )?;
            shared.insert(name.clone(), ptr);
            stats.0 += 1;
            stats.1 += bank.bytes;
            if spec_cfg.log_every > 0 && stats.0.is_multiple_of(spec_cfg.log_every) {
                eprintln!(
                    "  streamed {} banks ({:.2} GiB)...",
                    stats.0,
                    (stats.1 as f64) / (1024.0 * 1024.0 * 1024.0)
                );
            }
            ptrs.push(ptr);
        } else {
            let ptr = if bytes > 256 * 1024 * 1024 {
                pool.alloc_uncached(bytes)?
            } else {
                pool.alloc_cached(bytes)?
            };
            if bytes <= 256 * 1024 * 1024 {
                ctx.zero(ptr, bytes)?;
                match name.as_str() {
                    "query_count" => ctx.upload(ptr, &spec_cfg.query_count.to_le_bytes())?,
                    "valid_tokens" => {
                        if let Some(v) = spec_cfg.valid_tokens {
                            ctx.upload(ptr, &v.to_le_bytes())?;
                        }
                    }
                    "kv_length" => ctx.upload(ptr, &1i32.to_le_bytes())?,
                    "positions" if spec_cfg.fill_positions => {
                        let pos: Vec<u8> = (0i32..8).flat_map(|v| v.to_le_bytes()).collect();
                        ctx.upload(ptr, &pos[..pos.len().min(bytes)])?;
                    }
                    "res_in" => fill_res_in(ctx, ptr, bytes)?,
                    _ => {}
                }
                ctx.flush_cache(ptr, bytes)?;
            }
            stats.2 += bytes as u64;
            ptrs.push(ptr);
        }
    }
    Ok(ptrs)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn bind_head_inputs(
    ctx: &tessera_gpukit::ax8860::Context,
    pool: &mut CmmPool<'_>,
    model: &tessera_gpukit::ax8860::Kernel,
    names: &[String],
    first_ptr: u64,
    root: &Path,
    banks: &HashMap<String, BankEntry>,
    shared: &HashMap<String, u64>,
    stats: &mut (usize, u64, u64),
) -> Result<Vec<u64>, Box<dyn Error>> {
    use tessera_gpukit::device::Device;
    let mut ptrs = Vec::with_capacity(model.inputs().len());
    for (i, spec) in model.inputs().iter().enumerate() {
        let name = &names[i];
        if i == 0 {
            ptrs.push(first_ptr);
        } else if let Some(&ptr) = shared.get(name) {
            ptrs.push(ptr);
        } else if let Some(bank) = banks.get(name) {
            let bytes = spec.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                ctx,
                &root.join(&bank.file),
                bank.offset,
                bank.bytes as usize,
                ptr,
            )?;
            stats.0 += 1;
            stats.1 += bank.bytes;
            ptrs.push(ptr);
        } else {
            let bytes = spec.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            ctx.zero(ptr, bytes)?;
            ctx.flush_cache(ptr, bytes)?;
            ptrs.push(ptr);
        }
    }
    Ok(ptrs)
}

/// Loaded two-stage (`stage` -> `head`) AX8860P benchmark harness.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub struct ChainedStage<'a> {
    pub stage_model: tessera_gpukit::ax8860::Kernel,
    pub head_model: tessera_gpukit::ax8860::Kernel,
    pub stage_in: Vec<u64>,
    pub stage_out: Vec<u64>,
    pub head_in: Vec<u64>,
    pub head_out: Vec<u64>,
    pub head_out_sizes: Vec<usize>,
    pub _pool: CmmPool<'a>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
impl<'a> ChainedStage<'a> {
    /// Loads stage + head models from `root` and binds buffers.
    pub fn open(
        ctx: &'a tessera_gpukit::ax8860::Context,
        root: &Path,
        spec: &StageSpec<'_>,
    ) -> Result<Self, Box<dyn Error>> {
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
        let banks = load_bank_map(&root.join("qwen4exp-banks.json"))?;
        let (stage_key, stage_names) = find_kernel_inputs(&manifest, spec.stage_keys)?;
        let (head_key, head_names) = find_kernel_inputs(&manifest, spec.head_keys)?;
        let mut pool = CmmPool::new(ctx);
        let mut shared: HashMap<String, u64> = HashMap::new();
        let mut stats = (0usize, 0u64, 0u64);
        let t_load = Instant::now();
        let stage_model = ctx.load_axmodel(&std::fs::read(root.join(spec.stage_file))?)?;
        let head_model = ctx.load_axmodel(&std::fs::read(root.join(spec.head_file))?)?;
        let stage_in = bind_stage_inputs(
            ctx,
            &mut pool,
            &stage_model,
            &stage_names,
            root,
            &banks,
            &mut shared,
            &mut stats,
            spec,
        )?;
        let (stage_out, _) = alloc_zeroed_outputs(ctx, &mut pool, &stage_model)?;
        let head_in = bind_head_inputs(
            ctx,
            &mut pool,
            &head_model,
            &head_names,
            stage_out[0],
            root,
            &banks,
            &shared,
            &mut stats,
        )?;
        let (head_out, head_out_sizes) = alloc_zeroed_outputs(ctx, &mut pool, &head_model)?;
        eprintln!(
            "loaded {stage_key}+{head_key} banks={} ({:.2} GiB) runtime_cache={:.2} GiB in {:.2}s",
            stats.0,
            (stats.1 as f64) / (1024.0 * 1024.0 * 1024.0),
            (stats.2 as f64) / (1024.0 * 1024.0 * 1024.0),
            t_load.elapsed().as_secs_f64()
        );
        Ok(Self {
            stage_model,
            head_model,
            stage_in,
            stage_out,
            head_in,
            head_out,
            head_out_sizes,
            _pool: pool,
        })
    }
}
