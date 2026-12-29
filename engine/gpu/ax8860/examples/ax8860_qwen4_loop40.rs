//! Drives Qwen4-35B `dec_loop40` chained into `dec_head` on AX8860P.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::path::Path;
    use std::time::Instant;
    use tessera_ax8860::runner::{ChainedStage, StageSpec, bench_sync, parse_kdir_args};
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let (kdir, iters, warmup, _) = parse_kdir_args(
        "usage: ax8860_qwen4_loop40 <kdir> [--iters N] [--warmup W]",
        10,
        2,
        false,
    )?;
    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    let spec = StageSpec {
        stage_file: "dec_loop40_1m.axmodel",
        stage_keys: &["dec_loop40", "dec_loop40_1m"],
        head_file: "dec_head.axmodel",
        head_keys: &["dec_head"],
        query_count: 1,
        valid_tokens: None,
        fill_positions: false,
        log_every: 20,
    };
    let chain = ChainedStage::open(&ctx, Path::new(&kdir), &spec)?;

    let t = bench_sync(warmup, iters, || {
        ctx.run_sync(&chain.stage_model, &chain.stage_in, &chain.stage_out)?;
        Ok(())
    })?;
    let (min_ms, med_ms, p95_ms) = (t.min_us / 1e3, t.med_us / 1e3, t.p95_us / 1e3);
    let tok_s = 1e3 / med_ms;

    let th0 = Instant::now();
    ctx.run_sync(&chain.head_model, &chain.head_in, &chain.head_out)?;
    let head_ms = th0.elapsed().as_secs_f64() * 1e3;

    ctx.invalidate_cache(chain.head_out[0], chain.head_out_sizes[0])?;
    let mut raw = vec![0u8; chain.head_out_sizes[0]];
    ctx.download(chain.head_out[0], &mut raw)?;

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
