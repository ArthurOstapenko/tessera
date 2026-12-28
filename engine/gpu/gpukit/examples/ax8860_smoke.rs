//! Smoke test for the pure-Rust AX8860P backend in `tessera-gpukit`.

#[cfg(feature = "ax8860")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use std::fs;
    use std::time::Instant;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let args: Vec<String> = env::args().collect();
    let Some(model_path) = args.get(1) else {
        return Err("usage: ax8860_smoke <model.axmodel> [iters] [warmup]".into());
    };
    let iters: usize = args.get(2).map_or(Ok(50), |s| s.parse())?;
    let warmup: usize = args.get(3).map_or(Ok(5), |s| s.parse())?;

    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    println!(
        "device={} arch={} driver={} units={}",
        plat.name, plat.arch, plat.driver, plat.units
    );

    let data = fs::read(model_path)?;
    let model = ctx.load_axmodel(&data)?;

    let mut inputs = Vec::with_capacity(model.inputs().len());
    let mut total_in = 0u64;
    for spec in model.inputs() {
        let bytes = spec.bytes.max(64);
        let ptr = ctx.alloc(bytes as usize)?;
        ctx.zero(ptr, bytes as usize)?;
        inputs.push(ptr);
        total_in += bytes;
    }

    let mut outputs = Vec::with_capacity(model.outputs().len());
    let mut total_out = 0u64;
    for spec in model.outputs() {
        let bytes = spec.bytes.max(64);
        let ptr = ctx.alloc(bytes as usize)?;
        ctx.zero(ptr, bytes as usize)?;
        outputs.push(ptr);
        total_out += bytes;
    }

    let run_result = (|| -> Result<(), Box<dyn std::error::Error>> {
        for _ in 0..warmup {
            ctx.run_sync(&model, &inputs, &outputs)?;
        }
        let mut times_us = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            ctx.run_sync(&model, &inputs, &outputs)?;
            times_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        times_us.sort_by(|a, b| a.total_cmp(b));
        let min = times_us[0];
        let med = times_us[times_us.len() / 2];
        let p95 = times_us[(times_us.len() * 95) / 100];
        let eff_gbps = ((total_in + total_out) as f64) / (med * 1e3);
        let name = model_path.rsplit('/').next().unwrap_or(model_path);
        println!(
            "SMOKE {name} | in={total_in}B out={total_out}B | min={min:.1}us med={med:.1}us p95={p95:.1}us | eff={eff_gbps:.1} GB/s"
        );
        Ok(())
    })();

    for ptr in inputs {
        ctx.free(ptr);
    }
    for ptr in outputs {
        ctx.free(ptr);
    }
    run_result
}

#[cfg(not(feature = "ax8860"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
