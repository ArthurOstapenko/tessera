//! Benchmarks Qwen4 DFlash `dfl_step` and full 3-kernel spec round.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
use tessera_ax8860::runner::{BankEntry, CmmPool, stream_bank};

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct PackMap {
    entries: Vec<BankEntry>,
    by_name: std::collections::HashMap<String, usize>,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn parse_pack_entries(json_path: &std::path::Path) -> Result<PackMap, Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    let val: serde_json::Value = serde_json::from_slice(&std::fs::read(json_path)?)?;
    let default_file = val
        .get("file")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let container = val
        .get("banks")
        .or_else(|| val.get("tensors"))
        .or_else(|| val.get("entries"));
    let mut entries = Vec::new();
    let mut by_name = HashMap::new();
    if let Some(obj) = container.and_then(|v| v.as_object()) {
        for (name, e) in obj {
            let file = e
                .get("file")
                .and_then(|v| v.as_str())
                .unwrap_or(&default_file)
                .to_string();
            let offset = e
                .get("off")
                .or_else(|| e.get("offset"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let bytes = e
                .get("bytes")
                .or_else(|| e.get("nbytes"))
                .or_else(|| e.get("size"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            by_name.insert(name.clone(), entries.len());
            entries.push(BankEntry {
                file,
                offset,
                bytes,
            });
        }
    } else if let Some(arr) = container.and_then(|v| v.as_array()) {
        for (idx, e) in arr.iter().enumerate() {
            let file = e
                .get("file")
                .and_then(|v| v.as_str())
                .unwrap_or(&default_file)
                .to_string();
            let offset = e
                .get("off")
                .or_else(|| e.get("offset"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let bytes = e
                .get("bytes")
                .or_else(|| e.get("nbytes"))
                .or_else(|| e.get("size"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let name = e
                .get("name")
                .and_then(|v| v.as_str())
                .map_or_else(|| idx.to_string(), ToString::to_string);
            by_name.insert(name, entries.len());
            entries.push(BankEntry {
                file,
                offset,
                bytes,
            });
        }
    }
    Ok(PackMap { entries, by_name })
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn bench_kernel_ms(
    ctx: &tessera_gpukit::ax8860::Context,
    model: &tessera_gpukit::ax8860::Kernel,
    inputs: &[u64],
    outputs: &[u64],
    warmup: usize,
    iters: usize,
) -> Result<(f64, f64, f64), Box<dyn std::error::Error>> {
    use std::time::Instant;
    for _ in 0..warmup {
        ctx.run_sync(model, inputs, outputs)?;
    }
    let mut times_us = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        let t0 = Instant::now();
        ctx.run_sync(model, inputs, outputs)?;
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times_us.sort_by(|a, b| a.total_cmp(b));
    Ok((
        times_us[0] / 1e3,
        times_us[times_us.len() / 2] / 1e3,
        times_us[(times_us.len() * 95) / 100] / 1e3,
    ))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use std::env;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::Instant;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut dfl_dir = PathBuf::from("/mnt/models/release_35b_v2_1228/pack_fused");
    let mut dfl_axmodel: Option<PathBuf> = None;
    let mut ver_head_axmodel: Option<PathBuf> = None;
    let mut kdir: Option<PathBuf> = None;
    let mut run_round = false;
    let mut kv_lengths: Vec<i32> = Vec::new();
    let mut iters = 20usize;
    let mut warmup = 5usize;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dfl-dir" => {
                dfl_dir = PathBuf::from(args.next().ok_or("missing value for --dfl-dir")?)
            }
            "--dfl-axmodel" => {
                dfl_axmodel = Some(PathBuf::from(
                    args.next().ok_or("missing value for --dfl-axmodel")?,
                ))
            }
            "--ver-head-axmodel" => {
                ver_head_axmodel = Some(PathBuf::from(
                    args.next().ok_or("missing value for --ver-head-axmodel")?,
                ))
            }
            "--kdir" => {
                kdir = Some(PathBuf::from(
                    args.next().ok_or("missing value for --kdir")?,
                ))
            }
            "--run-round" => run_round = true,
            "--kv-lengths" => {
                let raw = args.next().ok_or("missing value for --kv-lengths")?;
                for part in raw.split(',') {
                    kv_lengths.push(part.trim().parse()?);
                }
            }
            "--iters" => iters = args.next().ok_or("missing value for --iters")?.parse()?,
            "--warmup" => warmup = args.next().ok_or("missing value for --warmup")?.parse()?,
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }

    let dfl_path = dfl_axmodel.unwrap_or_else(|| dfl_dir.join("dfl_step_fused_mxfp8.axmodel"));
    let pack_path = dfl_dir.join("dflash_pack.json");
    let pack_entries = if pack_path.exists() {
        parse_pack_entries(&pack_path)?.entries
    } else {
        Vec::new()
    };
    println!(
        "DFLASH pack_entries={} model={}",
        pack_entries.len(),
        dfl_path.display()
    );

    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    let mut pool = CmmPool::new(&ctx);

    let dfl_blob = fs::read(&dfl_path)?;
    let dfl_model = ctx.load_axmodel(&dfl_blob)?;
    drop(dfl_blob);

    let mut dfl_in = Vec::with_capacity(dfl_model.inputs().len());
    for spec in dfl_model.inputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = if bytes > 256 * 1024 * 1024 {
            pool.alloc_uncached(bytes)?
        } else {
            let p = pool.alloc_cached(bytes)?;
            ctx.zero(p, bytes)?;
            ctx.flush_cache(p, bytes)?;
            p
        };
        dfl_in.push(ptr);
    }
    let mut dfl_out = Vec::with_capacity(dfl_model.outputs().len());
    for spec in dfl_model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = pool.alloc_cached(bytes)?;
        ctx.zero(ptr, bytes)?;
        ctx.flush_cache(ptr, bytes)?;
        dfl_out.push(ptr);
    }

    let (dfl_min, dfl_med, dfl_p95) =
        bench_kernel_ms(&ctx, &dfl_model, &dfl_in, &dfl_out, warmup, iters)?;
    let dfl_label = dfl_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dfl");
    println!(
        "DFL_STEP {dfl_label} device={} in={} out={} | min={dfl_min:.2}ms med={dfl_med:.2}ms p95={dfl_p95:.2}ms",
        plat.name,
        dfl_model.inputs().len(),
        dfl_model.outputs().len()
    );

    if let Some(ref kroot) = kdir {
        let head_path = ver_head_axmodel.unwrap_or_else(|| kroot.join("verify8_head.axmodel"));
        let head_blob = fs::read(&head_path)?;
        let head_model = ctx.load_axmodel(&head_blob)?;
        drop(head_blob);

        let banks_json = kroot.join("qwen4exp-banks.json");
        let pack = if banks_json.exists() {
            parse_pack_entries(&banks_json)?
        } else {
            PackMap {
                entries: Vec::new(),
                by_name: Default::default(),
            }
        };
        let (banks, by_name) = (pack.entries, pack.by_name);
        let manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(kroot.join("manifest.json"))?)?;
        let head_names: Vec<String> = if head_model.inputs().len() == 15 {
            [
                "res_in",
                "mixed",
                "final_hc_norm",
                "final_hc_down",
                "final_hc_down_scale",
                "final_hc_up",
                "final_hc_up_scale",
                "lm_head",
                "lm_head_scale",
                "b_proj",
                "b_proj_scale",
                "w_scr",
                "w_scr_scale",
                "w_scr_scale2",
                "perm_table",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect()
        } else {
            manifest["kernels"]["ver_head"]["in"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v["name"].as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default()
        };

        let mut shared_banks: HashMap<String, u64> = HashMap::new();
        let mut loop_model_opt = None;
        let mut loop_in = Vec::new();
        let mut loop_out = Vec::new();
        let mut kv_len_slot: Option<(u64, usize)> = None;
        if run_round || !kv_lengths.is_empty() {
            let loop_blob = fs::read(kroot.join("verify8_loop40_1m.axmodel"))?;
            let lm = ctx.load_axmodel(&loop_blob)?;
            drop(loop_blob);
            let ver_names: Vec<String> = manifest["kernels"]["ver_loop40"]["in"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v["name"].as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default();
            for (i, spec) in lm.inputs().iter().enumerate() {
                let bytes = spec.bytes.max(64) as usize;
                let name = ver_names.get(i).map(String::as_str).unwrap_or("");
                if let Some(&idx) = by_name.get(name) {
                    let b = &banks[idx];
                    if b.bytes as usize <= bytes {
                        let ptr = pool.alloc_cached(bytes)?;
                        let fp = if b.file.is_empty() {
                            Path::new(kroot).join("qwen4exp-banks.bin")
                        } else {
                            Path::new(kroot).join(&b.file)
                        };
                        stream_bank(&ctx, &fp, b.offset, b.bytes as usize, ptr)?;
                        shared_banks.insert(name.to_string(), ptr);
                        loop_in.push(ptr);
                        continue;
                    }
                }
                let ptr = if bytes > 256 * 1024 * 1024 {
                    pool.alloc_uncached(bytes)?
                } else {
                    let p = pool.alloc_cached(bytes)?;
                    ctx.zero(p, bytes)?;
                    if name == "valid_tokens" || name == "query_count" {
                        ctx.upload(p, &8i32.to_le_bytes())?;
                    } else if name == "kv_length" {
                        ctx.upload(p, &1i32.to_le_bytes())?;
                        kv_len_slot = Some((p, bytes));
                    }
                    ctx.flush_cache(p, bytes)?;
                    p
                };
                loop_in.push(ptr);
            }
            let out0_sz = lm.outputs()[0].bytes.max(64) as usize;
            let out0 = pool.alloc_cached(out0_sz)?;
            ctx.zero(out0, out0_sz)?;
            ctx.flush_cache(out0, out0_sz)?;
            loop_out.push(out0);
            loop_model_opt = Some(lm);
        }

        let mut head_in = Vec::with_capacity(head_model.inputs().len());
        for (i, spec) in head_model.inputs().iter().enumerate() {
            let bytes = spec.bytes.max(64) as usize;
            let loop_out_sz = loop_model_opt
                .as_ref()
                .map_or(0, |m| m.outputs()[0].bytes.max(64) as usize);
            if i == 0 && !loop_out.is_empty() && bytes <= loop_out_sz {
                head_in.push(loop_out[0]);
                continue;
            }
            if let Some(name) = head_names.get(i) {
                if let Some(&shared) = shared_banks.get(name) {
                    head_in.push(shared);
                    continue;
                }
                if let Some(&idx) = by_name.get(name) {
                    let b = &banks[idx];
                    if b.bytes as usize <= bytes {
                        let ptr = pool.alloc_cached(bytes)?;
                        let file_path = if b.file.is_empty() {
                            Path::new(kroot).join("qwen4exp-banks.bin")
                        } else {
                            Path::new(kroot).join(&b.file)
                        };
                        stream_bank(&ctx, &file_path, b.offset, b.bytes as usize, ptr)?;
                        head_in.push(ptr);
                        continue;
                    }
                    eprintln!(
                        "  note: ver_head in[{i:02}] {name} size {bytes} < bank {}, zeroed",
                        b.bytes
                    );
                }
            }
            let ptr = pool.alloc_cached(bytes)?;
            ctx.zero(ptr, bytes)?;
            ctx.flush_cache(ptr, bytes)?;
            head_in.push(ptr);
        }
        let mut head_out = Vec::with_capacity(head_model.outputs().len());
        for spec in head_model.outputs() {
            let bytes = spec.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            ctx.zero(ptr, bytes)?;
            ctx.flush_cache(ptr, bytes)?;
            head_out.push(ptr);
        }
        let (h_min, h_med, h_p95) =
            bench_kernel_ms(&ctx, &head_model, &head_in, &head_out, warmup, iters)?;
        let h_label = head_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("head");
        println!(
            "VER_HEAD {h_label} device={} in={} out={} | min={h_min:.2}ms med={h_med:.2}ms p95={h_p95:.2}ms",
            plat.name,
            head_model.inputs().len(),
            head_model.outputs().len()
        );
        if let Some(ref lm) = loop_model_opt {
            let sweep = if kv_lengths.is_empty() {
                vec![1i32]
            } else {
                kv_lengths.clone()
            };
            for kv_len in sweep {
                if let Some((ptr, sz)) = kv_len_slot {
                    ctx.upload(ptr, &kv_len.to_le_bytes())?;
                    ctx.flush_cache(ptr, sz)?;
                }
                for _ in 0..warmup {
                    ctx.run_sync(lm, &loop_in, &loop_out)?;
                    ctx.run_sync(&head_model, &head_in, &head_out)?;
                    ctx.run_sync(&dfl_model, &dfl_in, &dfl_out)?;
                }
                let mut r_us = Vec::with_capacity(iters.max(1));
                for _ in 0..iters.max(1) {
                    let t0 = Instant::now();
                    ctx.run_sync(lm, &loop_in, &loop_out)?;
                    ctx.run_sync(&head_model, &head_in, &head_out)?;
                    ctx.run_sync(&dfl_model, &dfl_in, &dfl_out)?;
                    r_us.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                r_us.sort_by(|a, b| a.total_cmp(b));
                let r_min = r_us[0] / 1e3;
                let r_med = r_us[r_us.len() / 2] / 1e3;
                let r_p95 = r_us[(r_us.len() * 95) / 100] / 1e3;
                println!(
                    "ROUND WALL kv={kv_len:6} | min={r_min:.2}ms med={r_med:.2}ms p95={r_p95:.2}ms -> @1.95: {:.2} tok/s | @2.50: {:.2} tok/s | @3.00: {:.2} tok/s",
                    1.95 * 1e3 / r_med,
                    2.50 * 1e3 / r_med,
                    3.00 * 1e3 / r_med
                );
            }
        } else {
            let round_ms = 18.71 + h_med + dfl_med;
            println!(
                "ROUND EST (18.71 + {h_med:.2} + {dfl_med:.2}) = {round_ms:.2} ms -> @1.95: {:.2} tok/s | @2.50: {:.2} tok/s | @3.00: {:.2} tok/s | @4.00: {:.2} tok/s",
                1.95 * 1e3 / round_ms,
                2.50 * 1e3 / round_ms,
                3.00 * 1e3 / round_ms,
                4.00 * 1e3 / round_ms
            );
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
