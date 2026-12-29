//! End-to-end Qwen4 AX8860P runner for NVFP4, NF4, and VQ3.

#[cfg(feature = "ax8860")]
use tessera_ax8860::runner::CmmPool;

#[cfg(feature = "ax8860")]
struct FormatResult {
    name: &'static str,
    bpw: f64,
    in_bytes: u64,
    out_bytes: u64,
    min_us: f64,
    med_us: f64,
    p95_us: f64,
}

#[cfg(feature = "ax8860")]
fn resolve_model(
    fmt: &str,
    work_dir: &std::path::Path,
    override_path: Option<&std::path::Path>,
    compile_cmd: Option<&str>,
) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    use std::process::Command;

    if let Some(p) = override_path {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("model path missing for {fmt}: {}", p.display()).into());
    }
    let target = work_dir.join(format!("{fmt}.axmodel"));
    if target.exists() {
        return Ok(target);
    }
    if let Some(cmd) = compile_cmd {
        std::fs::create_dir_all(work_dir)?;
        let status = Command::new("sh")
            .arg("-c")
            .arg(cmd)
            .env("AX_FMT", fmt)
            .env("AX_OUT", &target)
            .status()?;
        if !status.success() {
            return Err(format!("compile-cmd failed for {fmt}: {status}").into());
        }
        if target.exists() {
            return Ok(target);
        }
    }
    Err(format!(
        "model missing for {fmt}: expected {} (pass --{fmt} or --compile-cmd)",
        target.display()
    )
    .into())
}

#[cfg(feature = "ax8860")]
fn run_format(
    ctx: &tessera_gpukit::ax8860::Context,
    name: &'static str,
    bpw: f64,
    model_path: &std::path::Path,
    warmup: usize,
    iters: usize,
) -> Result<FormatResult, Box<dyn std::error::Error>> {
    use tessera_gpukit::device::Device;

    let blob = std::fs::read(model_path)?;
    let model = ctx.load_axmodel(&blob)?;
    drop(blob);

    let mut pool = CmmPool::new(ctx);
    let mut in_ptrs = Vec::with_capacity(model.inputs().len());
    let mut in_bytes = 0u64;
    for spec in model.inputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = pool.alloc_cached(bytes)?;
        ctx.zero(ptr, bytes)?;
        ctx.flush_cache(ptr, bytes)?;
        in_ptrs.push(ptr);
        in_bytes += bytes as u64;
    }
    let mut out_ptrs = Vec::with_capacity(model.outputs().len());
    let mut out_bytes = 0u64;
    for spec in model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = pool.alloc_cached(bytes)?;
        ctx.zero(ptr, bytes)?;
        ctx.flush_cache(ptr, bytes)?;
        out_ptrs.push(ptr);
        out_bytes += bytes as u64;
    }

    let t = tessera_ax8860::runner::bench_sync(warmup, iters, || {
        ctx.run_sync(&model, &in_ptrs, &out_ptrs)?;
        Ok(())
    })?;
    Ok(FormatResult {
        name,
        bpw,
        in_bytes,
        out_bytes,
        min_us: t.min_us,
        med_us: t.med_us,
        p95_us: t.p95_us,
    })
}

#[cfg(feature = "ax8860")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use std::path::PathBuf;
    use std::time::Duration;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut work_dir = PathBuf::from(".");
    let mut nvfp4_path: Option<PathBuf> = None;
    let mut nf4_path: Option<PathBuf> = None;
    let mut vq3_path: Option<PathBuf> = None;
    let mut compile_cmd: Option<String> = None;
    let mut warmup = 20usize;
    let mut iters = 200usize;
    let mut cooldown_s = 2u64;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--work-dir" => {
                work_dir = PathBuf::from(args.next().ok_or("missing value for --work-dir")?)
            }
            "--nvfp4" => {
                nvfp4_path = Some(PathBuf::from(
                    args.next().ok_or("missing value for --nvfp4")?,
                ))
            }
            "--nf4" => {
                nf4_path = Some(PathBuf::from(args.next().ok_or("missing value for --nf4")?))
            }
            "--vq3" => {
                vq3_path = Some(PathBuf::from(args.next().ok_or("missing value for --vq3")?))
            }
            "--compile-cmd" => {
                compile_cmd = Some(args.next().ok_or("missing value for --compile-cmd")?)
            }
            "--warmup" => warmup = args.next().ok_or("missing value for --warmup")?.parse()?,
            "--iters" => iters = args.next().ok_or("missing value for --iters")?.parse()?,
            "--cooldown" => {
                cooldown_s = args.next().ok_or("missing value for --cooldown")?.parse()?
            }
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }

    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    println!(
        "E2E device={} arch={} driver={} units={} warmup={warmup} iters={iters} cooldown={cooldown_s}s",
        plat.name, plat.arch, plat.driver, plat.units
    );

    let specs: [(&str, f64, Option<&std::path::Path>); 3] = [
        ("nvfp4", 4.50, nvfp4_path.as_deref()),
        ("nf4_fp8_lut", 4.25, nf4_path.as_deref()),
        ("vq3_267bpw", 2.67, vq3_path.as_deref()),
    ];

    let mut results = Vec::with_capacity(3);
    for (idx, (name, bpw, ov)) in specs.iter().enumerate() {
        let path = resolve_model(name, &work_dir, *ov, compile_cmd.as_deref())?;
        if idx > 0 && cooldown_s > 0 {
            std::thread::sleep(Duration::from_secs(cooldown_s));
        }
        let r = run_format(&ctx, name, *bpw, &path, warmup, iters)?;
        results.push(r);
    }

    let base_med = results[0].med_us;
    println!(
        "format       |  bpw |   in_MB |   out_KB |   min_us |   med_us |   p95_us | eff_GB/s | vs_nvfp4"
    );
    for r in &results {
        let eff_gbps = ((r.in_bytes + r.out_bytes) as f64) / (r.med_us * 1e3);
        let speedup = base_med / r.med_us;
        println!(
            "{:12} | {:4.2} | {:7.2} | {:8.2} | {:8.2} | {:8.2} | {:8.2} | {:8.2} | {:7.2}x",
            r.name,
            r.bpw,
            (r.in_bytes as f64) / (1024.0 * 1024.0),
            (r.out_bytes as f64) / 1024.0,
            r.min_us,
            r.med_us,
            r.p95_us,
            eff_gbps,
            speedup
        );
    }
    Ok(())
}

#[cfg(not(feature = "ax8860"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
