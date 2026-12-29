//! Drives real Qwen4 `dec_head.axmodel` from `qwen4exp-banks.bin` on AX8860P.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
use tessera_ax8860::runner::{BankEntry, bench_sync, free_io, load_bank_map};

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn find_kernel_inputs(
    manifest: &serde_json::Value,
    target: &str,
) -> Result<Vec<(String, u64)>, Box<dyn std::error::Error>> {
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
        let name = inp
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or("input missing name")?
            .to_string();
        let bytes = inp
            .get("bytes")
            .or_else(|| inp.get("nbytes"))
            .or_else(|| inp.get("size"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        out.push((name, bytes));
    }
    Ok(out)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn check_loop40_bindings(
    manifest: &serde_json::Value,
    banks: &std::collections::HashMap<String, BankEntry>,
) -> Result<(), Box<dyn std::error::Error>> {
    let key = if manifest
        .get("kernels")
        .and_then(|k| k.get("dec_loop40"))
        .is_some()
    {
        "dec_loop40"
    } else {
        "dec_loop40_1m"
    };
    let inputs = find_kernel_inputs(manifest, key)?;
    let mut matched = 0usize;
    let mut runtime = 0usize;
    let mut matched_bytes = 0u64;
    for (name, bytes) in &inputs {
        if let Some(b) = banks.get(name) {
            if b.bytes == *bytes || *bytes == 0 {
                matched += 1;
                matched_bytes += b.bytes;
            } else {
                return Err(
                    format!("size mismatch for {name}: bank={} != {bytes}", b.bytes).into(),
                );
            }
        } else {
            runtime += 1;
        }
    }
    println!(
        "LOOP40 DRY-RUN key={key} total_in={} bank_matched={matched} ({:.2} GiB) runtime_cache={runtime}",
        inputs.len(),
        (matched_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn upload_bank_stream(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &std::path::Path,
    offset: u64,
    bytes: usize,
    dst_ptr: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use tessera_gpukit::device::Device;

    let mapped = ctx
        .mapped(dst_ptr, bytes)
        .ok_or("failed to get mapped CMM pointer")?;
    let slice = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), bytes) };
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(slice)?;
    ctx.flush_cache(dst_ptr, bytes)?;
    Ok(())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::fs;
    use std::path::Path;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let (kdir, iters, warmup, dry_loop40) = tessera_ax8860::runner::parse_kdir_args(
        "usage: ax8860_qwen4_dec_head <kdir> [--iters N] [--warmup W] [--dry-run-loop40]",
        20,
        5,
        true,
    )?;
    let root = Path::new(&kdir);

    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    let banks = load_bank_map(&root.join("qwen4exp-banks.json"))?;
    if dry_loop40 {
        check_loop40_bindings(&manifest, &banks)?;
    }

    let head_inputs = find_kernel_inputs(&manifest, "dec_head")?;
    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    let blob = fs::read(root.join("dec_head.axmodel"))?;
    let model = ctx.load_axmodel(&blob)?;
    if model.inputs().len() != head_inputs.len() {
        return Err(format!(
            "dec_head input count mismatch: model={} manifest={}",
            model.inputs().len(),
            head_inputs.len()
        )
        .into());
    }

    let mut in_ptrs = Vec::with_capacity(model.inputs().len());
    let mut bound_banks = 0usize;
    let mut bound_bytes = 0u64;
    for (i, spec) in model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = ctx.alloc_cached(bytes)?;
        let (ref name, _) = head_inputs[i];
        if let Some(bank) = banks.get(name) {
            if bank.bytes as usize > bytes {
                ctx.free(ptr);
                for p in in_ptrs {
                    ctx.free(p);
                }
                return Err(format!("bank {name} exceeds input[{i}] size").into());
            }
            upload_bank_stream(
                &ctx,
                &root.join(&bank.file),
                bank.offset,
                bank.bytes as usize,
                ptr,
            )?;
            bound_banks += 1;
            bound_bytes += bank.bytes;
        } else {
            ctx.zero(ptr, bytes)?;
            if i == 0 || i == 1 {
                let mapped = ctx.mapped(ptr, bytes).ok_or("mapped pointer missing")?;
                let slice = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), bytes) };
                for (j, slot) in slice.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let v = 0.01f32 * (((j % 17) as f32) - 8.0);
                    *slot = v.to_le_bytes();
                }
            }
            ctx.flush_cache(ptr, bytes)?;
        }
        in_ptrs.push(ptr);
    }

    let mut out_ptrs = Vec::with_capacity(model.outputs().len());
    let mut out_sizes = Vec::with_capacity(model.outputs().len());
    for spec in model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = ctx.alloc_cached(bytes)?;
        ctx.zero(ptr, bytes)?;
        ctx.flush_cache(ptr, bytes)?;
        out_ptrs.push(ptr);
        out_sizes.push(bytes);
    }

    let res = (|| -> Result<(), Box<dyn std::error::Error>> {
        let t = bench_sync(warmup, iters, || {
            ctx.run_sync(&model, &in_ptrs, &out_ptrs)?;
            Ok(())
        })?;
        let (min_us, med_us, p95_us) = (t.min_us, t.med_us, t.p95_us);

        let out0 = out_ptrs[0];
        let out_sz = out_sizes[0];
        ctx.invalidate_cache(out0, out_sz)?;
        let mut raw = vec![0u8; out_sz];
        ctx.download(out0, &mut raw)?;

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
        let n_logits = raw.len() / 4;
        println!(
            "DEC_HEAD device={} banks={bound_banks} ({:.2} GiB) | min={min_us:.1}us med={med_us:.1}us p95={p95_us:.1}us | logits={n_logits} finite={finite} nonzero={nonzero} argmax={best_idx} max={best_val:.5}",
            plat.name,
            (bound_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
        Ok(())
    })();

    free_io(&ctx, &in_ptrs, &out_ptrs);
    res
}

#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
