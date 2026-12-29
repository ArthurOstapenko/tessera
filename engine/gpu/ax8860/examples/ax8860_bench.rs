//! Multi-model AX8860P `.axmodel` latency and bandwidth realmark runner.

#[cfg(feature = "ax8860")]
struct BenchRow {
    name: String,
    in_bytes: u64,
    out_bytes: u64,
    min_us: f64,
    med_us: f64,
    p95_us: f64,
    max_us: f64,
}

#[cfg(feature = "ax8860")]
fn bench_one(
    ctx: &tessera_gpukit::ax8860::Context,
    model_path: &str,
    iters: usize,
    warmup: usize,
    cached: bool,
) -> Result<BenchRow, Box<dyn std::error::Error>> {
    use std::fs;

    let data = fs::read(model_path)?;
    let model = ctx.load_axmodel(&data)?;
    let (inputs, outputs, total_in, total_out) =
        tessera_ax8860::runner::alloc_zeroed_io(ctx, &model, cached)?;

    let res = tessera_ax8860::runner::bench_sync(warmup, iters, || {
        ctx.run_sync(&model, &inputs, &outputs)?;
        Ok(())
    });
    tessera_ax8860::runner::free_io(ctx, &inputs, &outputs);
    let t = res?;
    let (min, med, p95, max) = (t.min_us, t.med_us, t.p95_us, t.max_us);
    let name = model_path
        .rsplit('/')
        .next()
        .unwrap_or(model_path)
        .to_string();
    Ok(BenchRow {
        name,
        in_bytes: total_in,
        out_bytes: total_out,
        min_us: min,
        med_us: med,
        p95_us: p95,
        max_us: max,
    })
}

#[cfg(feature = "ax8860")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut iters = 100usize;
    let mut warmup = 10usize;
    let mut cached = false;
    let mut json = false;
    let mut models = Vec::new();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--iters" => {
                let val = args.next().ok_or("missing value for --iters")?;
                iters = val.parse()?;
            }
            "--warmup" => {
                let val = args.next().ok_or("missing value for --warmup")?;
                warmup = val.parse()?;
            }
            "--cached" => cached = true,
            "--json" => json = true,
            other => models.push(other.to_string()),
        }
    }
    if models.is_empty() {
        return Err(
            "usage: ax8860_bench [--iters N] [--warmup W] [--cached] [--json] <model.axmodel>..."
                .into(),
        );
    }

    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    if !json {
        println!(
            "device={} arch={} driver={} units={} iters={iters} warmup={warmup} cached={cached}",
            plat.name, plat.arch, plat.driver, plat.units
        );
    }

    for path in &models {
        let row = bench_one(&ctx, path, iters, warmup, cached)?;
        let eff_gbps = ((row.in_bytes + row.out_bytes) as f64) / (row.med_us * 1e3);
        if json {
            println!(
                "{{\"model\":\"{}\",\"in_bytes\":{},\"out_bytes\":{},\"min_us\":{:.2},\"med_us\":{:.2},\"p95_us\":{:.2},\"max_us\":{:.2},\"eff_gbps\":{eff_gbps:.2},\"cached\":{cached}}}",
                row.name,
                row.in_bytes,
                row.out_bytes,
                row.min_us,
                row.med_us,
                row.p95_us,
                row.max_us
            );
        } else {
            println!(
                "BENCH {:32} | in={:9}B out={:7}B | min={:7.1}us med={:7.1}us p95={:7.1}us max={:7.1}us | eff={eff_gbps:6.1} GB/s",
                row.name,
                row.in_bytes,
                row.out_bytes,
                row.min_us,
                row.med_us,
                row.p95_us,
                row.max_us
            );
        }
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
