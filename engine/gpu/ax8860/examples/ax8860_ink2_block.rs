//! Runs an Inkling-2 looped MoE block on AX8860P.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn effective_passes(total: usize, core_start: usize, core_end: usize, num_passes: usize) -> usize {
    let core = core_end.saturating_sub(core_start).min(total);
    let non_core = total.saturating_sub(core);
    non_core + core.saturating_mul(num_passes)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::time::Instant;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut args = env::args().skip(1);
    let Some(model_dir) = args.next() else {
        return Err(
            "usage: ax8860_ink2_block <model_dir> <fused_moe.axmodel> [iters] [fused_layers]"
                .into(),
        );
    };
    let Some(axmodel_path) = args.next() else {
        return Err(
            "usage: ax8860_ink2_block <model_dir> <fused_moe.axmodel> [iters] [fused_layers]"
                .into(),
        );
    };
    let iters: usize = args.next().map_or(Ok(50), |s| s.parse())?;
    let fused_layers: usize = args.next().map_or(Ok(4), |s| s.parse())?;

    let cfg: serde_json::Value =
        serde_json::from_slice(&fs::read(Path::new(&model_dir).join("config.json"))?)?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    let total_layers = text["num_hidden_layers"].as_u64().unwrap_or(24) as usize;
    let loop_cfg = text.get("loop_config");
    let core_start = loop_cfg.and_then(|v| v["core_start"].as_u64()).unwrap_or(6) as usize;
    let core_end = loop_cfg.and_then(|v| v["core_end"].as_u64()).unwrap_or(18) as usize;
    let num_passes = loop_cfg.and_then(|v| v["num_passes"].as_u64()).unwrap_or(3) as usize;
    let passes = effective_passes(total_layers, core_start, core_end, num_passes);
    let stages = passes.div_ceil(fused_layers.max(1));

    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    let blob = fs::read(&axmodel_path)?;
    let model = ctx.load_axmodel(&blob)?;

    let mut inputs = Vec::with_capacity(model.inputs().len());
    for spec in model.inputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = ctx.alloc(bytes)?;
        ctx.zero(ptr, bytes)?;
        inputs.push(ptr);
    }
    let mut outputs = Vec::with_capacity(model.outputs().len());
    for spec in model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = ctx.alloc(bytes)?;
        ctx.zero(ptr, bytes)?;
        outputs.push(ptr);
    }

    let res = (|| -> Result<(), Box<dyn std::error::Error>> {
        for _ in 0..5 {
            for _ in 0..stages {
                ctx.run_sync(&model, &inputs, &outputs)?;
            }
        }
        let mut block_us = Vec::with_capacity(iters.max(1));
        for _ in 0..iters.max(1) {
            let t0 = Instant::now();
            for _ in 0..stages {
                ctx.run_sync(&model, &inputs, &outputs)?;
            }
            block_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        block_us.sort_by(|a, b| a.total_cmp(b));
        let med_us = block_us[block_us.len() / 2];
        let min_us = block_us[0];
        let p95_us = block_us[(block_us.len() * 95) / 100];
        let ms_per_tok = med_us / 1e3;
        let tok_s = 1e6 / med_us;
        let name = axmodel_path.rsplit('/').next().unwrap_or(&axmodel_path);
        println!(
            "BLOCK {name} | device={} layers={total_layers} passes={passes} fused={fused_layers} stages={stages} | min={min_us:.1}us med={med_us:.1}us p95={p95_us:.1}us ({ms_per_tok:.2} ms/tok, {tok_s:.1} tok/s)",
            plat.name
        );
        Ok(())
    })();

    tessera_ax8860::runner::free_io(&ctx, &inputs, &outputs);
    res
}

#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
