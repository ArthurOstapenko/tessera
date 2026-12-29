//! Drives Qwen4-35B `dec_loop40` chained into `dec_head` on AX8860P.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
use tessera_ax8860::runner::{CmmPool, bench_sync, load_bank_map};

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn find_kernel_inputs(
    manifest: &serde_json::Value,
    target: &str,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let kernels = manifest
        .get("kernels")
        .and_then(|v| v.as_object())
        .ok_or("missing kernels object in manifest.json")?;
    let k = kernels
        .get(target)
        .ok_or_else(|| format!("missing kernel {target} in manifest.json"))?;
    let inputs = k
        .get("in")
        .or_else(|| k.get("inputs"))
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing inputs array for kernel {target}"))?;
    let mut out = Vec::with_capacity(inputs.len());
    for inp in inputs {
        out.push(
            inp.get("name")
                .and_then(|v| v.as_str())
                .ok_or("input missing name")?
                .to_string(),
        );
    }
    Ok(out)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn stream_bank(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &std::path::Path,
    offset: u64,
    bytes: usize,
    dst_ptr: u64,
) -> Result<(), Box<dyn std::error::Error>> {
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

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use std::fs;
    use std::path::Path;
    use std::time::Instant;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let (kdir, iters, warmup, _) = tessera_ax8860::runner::parse_kdir_args(
        "usage: ax8860_qwen4_loop40 <kdir> [--iters N] [--warmup W]",
        10,
        2,
        false,
    )?;
    let root = Path::new(&kdir);

    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    let banks = load_bank_map(&root.join("qwen4exp-banks.json"))?;
    let loop_key = if manifest
        .get("kernels")
        .and_then(|k| k.get("dec_loop40"))
        .is_some()
    {
        "dec_loop40"
    } else {
        "dec_loop40_1m"
    };
    let loop_names = find_kernel_inputs(&manifest, loop_key)?;
    let head_names = find_kernel_inputs(&manifest, "dec_head")?;

    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    let mut pool = CmmPool::new(&ctx);
    let mut shared_banks: HashMap<String, u64> = HashMap::new();

    let t_load = Instant::now();
    let loop_blob = fs::read(root.join("dec_loop40_1m.axmodel"))?;
    let loop_model = ctx.load_axmodel(&loop_blob)?;
    drop(loop_blob);
    let head_blob = fs::read(root.join("dec_head.axmodel"))?;
    let head_model = ctx.load_axmodel(&head_blob)?;
    drop(head_blob);

    let mut loop_in = Vec::with_capacity(loop_model.inputs().len());
    let mut bank_count = 0usize;
    let mut bank_bytes = 0u64;
    let mut cache_bytes = 0u64;
    for (i, spec) in loop_model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        let name = &loop_names[i];
        if let Some(bank) = banks.get(name) {
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                &ctx,
                &root.join(&bank.file),
                bank.offset,
                bank.bytes as usize,
                ptr,
            )?;
            shared_banks.insert(name.clone(), ptr);
            bank_count += 1;
            bank_bytes += bank.bytes;
            if bank_count.is_multiple_of(20) {
                eprintln!(
                    "  streamed {bank_count} banks ({:.2} GiB)...",
                    (bank_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
                );
            }
            loop_in.push(ptr);
        } else {
            let ptr = if bytes > 256 * 1024 * 1024 {
                pool.alloc_uncached(bytes)?
            } else {
                pool.alloc_cached(bytes)?
            };
            if bytes <= 256 * 1024 * 1024 {
                ctx.zero(ptr, bytes)?;
                if name == "kv_length" || name == "query_count" {
                    ctx.upload(ptr, &1i32.to_le_bytes())?;
                } else if name == "res_in" {
                    let mapped = ctx.mapped(ptr, bytes).ok_or("mapped pointer missing")?;
                    let slice = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), bytes) };
                    for (j, slot) in slice.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        *slot = (0.01f32 * (((j % 17) as f32) - 8.0)).to_le_bytes();
                    }
                }
                ctx.flush_cache(ptr, bytes)?;
            }
            cache_bytes += bytes as u64;
            loop_in.push(ptr);
        }
    }

    let loop_out0 = pool.alloc_cached(loop_model.outputs()[0].bytes.max(64) as usize)?;
    ctx.zero(loop_out0, loop_model.outputs()[0].bytes.max(64) as usize)?;
    ctx.flush_cache(loop_out0, loop_model.outputs()[0].bytes.max(64) as usize)?;
    let loop_out = vec![loop_out0];

    let mut head_in = Vec::with_capacity(head_model.inputs().len());
    for (i, spec) in head_model.inputs().iter().enumerate() {
        let name = &head_names[i];
        if i == 0 {
            head_in.push(loop_out0);
        } else if let Some(&ptr) = shared_banks.get(name) {
            head_in.push(ptr);
        } else if let Some(bank) = banks.get(name) {
            let bytes = spec.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                &ctx,
                &root.join(&bank.file),
                bank.offset,
                bank.bytes as usize,
                ptr,
            )?;
            bank_count += 1;
            bank_bytes += bank.bytes;
            head_in.push(ptr);
        } else {
            let bytes = spec.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            ctx.zero(ptr, bytes)?;
            ctx.flush_cache(ptr, bytes)?;
            head_in.push(ptr);
        }
    }
    let head_out_sz = head_model.outputs()[0].bytes.max(64) as usize;
    let head_out0 = pool.alloc_cached(head_out_sz)?;
    ctx.zero(head_out0, head_out_sz)?;
    ctx.flush_cache(head_out0, head_out_sz)?;
    let head_out = vec![head_out0];

    eprintln!(
        "loaded banks={bank_count} ({:.2} GiB) runtime_cache={:.2} GiB in {:.2}s",
        (bank_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        (cache_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        t_load.elapsed().as_secs_f64()
    );

    let t = bench_sync(warmup, iters, || {
        ctx.run_sync(&loop_model, &loop_in, &loop_out)?;
        Ok(())
    })?;
    let (min_ms, med_ms, p95_ms) = (t.min_us / 1e3, t.med_us / 1e3, t.p95_us / 1e3);
    let tok_s = 1e3 / med_ms;

    let th0 = Instant::now();
    ctx.run_sync(&head_model, &head_in, &head_out)?;
    let head_ms = th0.elapsed().as_secs_f64() * 1e3;

    ctx.invalidate_cache(head_out0, head_out_sz)?;
    let mut raw = vec![0u8; head_out_sz];
    ctx.download(head_out0, &mut raw)?;

    let mut finite = 0usize;
    let mut nonzero = 0usize;
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
        let v = f32::from_le_bytes(*chunk);
        if v.is_finite() {
            finite += 1;
            if v != 0.0 {
                nonzero += 1;
            }
            if v > best_val {
                best_val = v;
                best_idx = idx;
            }
        }
    }
    println!(
        "LOOP40 device={} | min={min_ms:.2}ms med={med_ms:.2}ms p95={p95_ms:.2}ms ({tok_s:.2} tok/s) | head={head_ms:.2}ms | logits={} finite={finite} nonzero={nonzero} argmax={best_idx} max={best_val:.5}",
        plat.name,
        raw.len() / 4
    );
    Ok(())
}

#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
