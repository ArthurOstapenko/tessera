//! Verifies Qwen4 AX8860P `.axmodel` latency and FP32 SQNR on silicon.

#[cfg(feature = "ax8860")]
struct Metrics {
    sqnr_db: f64,
    max_abs: f64,
    cos: f64,
}

#[cfg(feature = "ax8860")]
fn compare_f32(got: &[f32], want: &[f32]) -> Metrics {
    let n = got.len().min(want.len());
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_g = 0.0f64;
    let mut max_abs = 0.0f64;
    for i in 0..n {
        let g = f64::from(got[i]);
        let w = f64::from(want[i]);
        let d = g - w;
        sig += w * w;
        err += d * d;
        dot += g * w;
        norm_g += g * g;
        let a = d.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let sqnr_db = if err == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (sig / err).log10()
    };
    let denom = (sig * norm_g).sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 0.0 };
    Metrics {
        sqnr_db,
        max_abs,
        cos,
    }
}

#[cfg(feature = "ax8860")]
fn read_f32_file(path: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let raw = std::fs::read(path)?;
    if !raw.len().is_multiple_of(4) {
        return Err(format!("reference file {path} length is not a multiple of 4").into());
    }
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

#[cfg(feature = "ax8860")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use std::fs;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut model_path: Option<String> = None;
    let mut in_files: Vec<String> = Vec::new();
    let mut ref_path: Option<String> = None;
    let mut sim_path: Option<String> = None;
    let mut iters = 50usize;
    let mut warmup = 5usize;
    let mut cached = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_files.push(args.next().ok_or("missing value for --in")?),
            "--ref" => ref_path = Some(args.next().ok_or("missing value for --ref")?),
            "--sim" => sim_path = Some(args.next().ok_or("missing value for --sim")?),
            "--iters" => iters = args.next().ok_or("missing value for --iters")?.parse()?,
            "--warmup" => warmup = args.next().ok_or("missing value for --warmup")?.parse()?,
            "--cached" => cached = true,
            other if model_path.is_none() => model_path = Some(other.to_string()),
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }
    let model_path = model_path.ok_or(
        "usage: ax8860_qwen4_verify <model.axmodel> [--in file]... [--ref f32.bin] [--sim f32.bin] [--iters N] [--warmup W] [--cached]",
    )?;

    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    let blob = fs::read(&model_path)?;
    let model = ctx.load_axmodel(&blob)?;
    let alloc_buf = |bytes: usize| -> Result<u64, tessera_gpukit::Error> {
        if cached {
            ctx.alloc_cached(bytes)
        } else {
            ctx.alloc(bytes)
        }
    };

    let mut inputs = Vec::with_capacity(model.inputs().len());
    let mut total_in = 0u64;
    for (i, spec) in model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = alloc_buf(bytes)?;
        if let Some(path) = in_files.get(i) {
            let data = fs::read(path)?;
            if data.len() > bytes {
                ctx.free(ptr);
                for p in inputs {
                    ctx.free(p);
                }
                return Err(format!("input[{i}] file {path} exceeds {bytes} bytes").into());
            }
            ctx.zero(ptr, bytes)?;
            ctx.upload(ptr, &data)?;
        } else {
            ctx.zero(ptr, bytes)?;
        }
        if cached {
            ctx.flush_cache(ptr, bytes)?;
        }
        inputs.push(ptr);
        total_in += bytes as u64;
    }

    let mut outputs = Vec::with_capacity(model.outputs().len());
    let mut out_sizes = Vec::with_capacity(model.outputs().len());
    let mut total_out = 0u64;
    for spec in model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = alloc_buf(bytes)?;
        ctx.zero(ptr, bytes)?;
        if cached {
            ctx.flush_cache(ptr, bytes)?;
        }
        outputs.push(ptr);
        out_sizes.push(bytes);
        total_out += bytes as u64;
    }

    let res = (|| -> Result<(), Box<dyn std::error::Error>> {
        let t = tessera_ax8860::runner::bench_sync(warmup, iters, || {
            ctx.run_sync(&model, &inputs, &outputs)?;
            Ok(())
        })?;
        let (min_us, med_us, p95_us) = (t.min_us, t.med_us, t.p95_us);
        let eff_gbps = ((total_in + total_out) as f64) / (med_us * 1e3);
        let name = model_path.rsplit('/').next().unwrap_or(&model_path);
        println!(
            "VERIFY {name} | device={} cached={cached} in={total_in}B out={total_out}B | min={min_us:.1}us med={med_us:.1}us p95={p95_us:.1}us | eff={eff_gbps:.1} GB/s",
            plat.name
        );

        if let Some(&out0) = outputs.first() {
            let sz = out_sizes[0];
            if cached {
                ctx.invalidate_cache(out0, sz)?;
            }
            let mut raw = vec![0u8; sz];
            ctx.download(out0, &mut raw)?;
            let mut hw = Vec::with_capacity(sz / 4);
            for chunk in raw.as_chunks::<4>().0 {
                hw.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            let head = hw.len().min(5);
            println!("  hw[0..{head}]={:?}", &hw[..head]);
            if let Some(ref p) = ref_path {
                let want = read_f32_file(p)?;
                let m = compare_f32(&hw, &want);
                println!(
                    "  vs_ref: SQNR={:.2} dB max_abs={:.6} cos={:.6}",
                    m.sqnr_db, m.max_abs, m.cos
                );
            }
            if let Some(ref p) = sim_path {
                let want = read_f32_file(p)?;
                let m = compare_f32(&hw, &want);
                println!(
                    "  vs_sim: SQNR={:.2} dB max_abs={:.6} cos={:.6}",
                    m.sqnr_db, m.max_abs, m.cos
                );
            }
        }
        Ok(())
    })();

    tessera_ax8860::runner::free_io(&ctx, &inputs, &outputs);
    res
}

#[cfg(not(feature = "ax8860"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
