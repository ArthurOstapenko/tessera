//! Benchmarks Qwen4 `verify8` spec-decode and inspects `dfl_step` IO specs.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::path::Path;
    use std::time::Instant;
    use tessera_ax8860::runner::{ChainedStage, StageSpec, inspect_axmodel, parse_kdir_args};
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let (kdir, iters, warmup, _) = parse_kdir_args(
        "usage: ax8860_qwen4_verify8 <kdir> [--iters N] [--warmup W]",
        10,
        2,
        false,
    )?;
    let root = Path::new(&kdir);
    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    let chain = ChainedStage::open(
        &ctx,
        root,
        &StageSpec {
            stage_file: "verify8_loop40_1m.axmodel",
            stage_keys: &["ver_loop40", "verify8_loop40_1m"],
            head_file: "verify8_head.axmodel",
            head_keys: &["ver_head", "verify8_head"],
            query_count: 8,
            valid_tokens: Some(8),
            fill_positions: true,
            log_every: 0,
        },
    )?;

    for _ in 0..warmup {
        ctx.run_sync(&chain.stage_model, &chain.stage_in, &chain.stage_out)?;
    }
    let mut times_us = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        let t0 = Instant::now();
        ctx.run_sync(&chain.stage_model, &chain.stage_in, &chain.stage_out)?;
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times_us.sort_by(|a, b| a.total_cmp(b));
    let min_ms = times_us[0] / 1e3;
    let med_ms = times_us[times_us.len() / 2] / 1e3;
    let p95_ms = times_us[(times_us.len() * 95) / 100] / 1e3;

    let th0 = Instant::now();
    ctx.run_sync(&chain.head_model, &chain.head_in, &chain.head_out)?;
    let head_ms = th0.elapsed().as_secs_f64() * 1e3;
    let round_ms = med_ms + head_ms;

    println!(
        "VERIFY8 device={} | loop40 min={min_ms:.2}ms med={med_ms:.2}ms p95={p95_ms:.2}ms | head={head_ms:.2}ms | round={round_ms:.2}ms",
        plat.name
    );
    for accept in [1.95f64, 2.5, 3.0, 4.0, 8.0] {
        println!(
            "  at {accept:.2} tok/round -> {:.2} tok/s ({:.2} ms/tok)",
            accept * 1e3 / round_ms,
            round_ms / accept
        );
    }
    if chain.head_out.len() >= 2 {
        let sz = chain.head_out_sizes[1];
        ctx.invalidate_cache(chain.head_out[1], sz)?;
        let mut raw = vec![0u8; sz];
        ctx.download(chain.head_out[1], &mut raw)?;
        let ids: Vec<i32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .take(8)
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        println!("  top_ids={ids:?}");
    }

    if let Some(parent) = root.parent() {
        let dfl_path = parent.join("pack_fused/dfl_step_fused_mxfp8.axmodel");
        if dfl_path.exists() {
            inspect_axmodel(&ctx, &dfl_path)?;
        }
    }
    Ok(())
}

#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
