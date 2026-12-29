//! Inspects Qwen4 bank metadata, CMM roundtrip, and model IO specs.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn print_bank_summary(json_path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let val: serde_json::Value = serde_json::from_slice(&std::fs::read(json_path)?)?;
    if let Some(obj) = val.as_object() {
        let keys: Vec<&str> = obj.keys().map(String::as_str).collect();
        println!("BANKS json={} top_keys={keys:?}", json_path.display());
        if let Some(banks) = obj.get("banks").and_then(|v| v.as_array()) {
            println!("  bank_count={}", banks.len());
            for (i, b) in banks.iter().take(24).enumerate() {
                let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("unnamed");
                let dtype = b
                    .get("dtype")
                    .or_else(|| b.get("fmt"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                let offset = b.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
                let bytes = b
                    .get("bytes")
                    .or_else(|| b.get("nbytes"))
                    .or_else(|| b.get("size"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                println!("  [{i:02}] {name} dtype={dtype} off={offset} bytes={bytes}");
            }
        } else {
            for (k, v) in obj.iter().take(16) {
                let kind = if v.is_array() {
                    format!("array({})", v.as_array().map_or(0, Vec::len))
                } else if v.is_object() {
                    format!("object({})", v.as_object().map_or(0, serde_json::Map::len))
                } else {
                    v.to_string()
                };
                println!("  {k}: {kind}");
            }
        }
    }
    Ok(())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn roundtrip_bank_file(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &std::path::Path,
    max_bytes: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::fs::File;
    use std::io::Read;
    use std::time::Instant;
    use tessera_gpukit::device::Device;

    let meta = std::fs::metadata(path)?;
    let take = (meta.len() as usize).min(max_bytes);
    let mut host = vec![0u8; take];
    let mut file = File::open(path)?;
    file.read_exact(&mut host)?;

    let ptr = ctx.alloc_cached(take)?;
    let res = (|| -> Result<(), Box<dyn std::error::Error>> {
        let phy = ctx.phys_addr(ptr)?;
        let t0 = Instant::now();
        ctx.upload(ptr, &host)?;
        ctx.flush_cache(ptr, take)?;
        let up_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut verify = vec![0u8; take];
        let t1 = Instant::now();
        ctx.invalidate_cache(ptr, take)?;
        ctx.download(ptr, &mut verify)?;
        let dn_us = t1.elapsed().as_secs_f64() * 1e6;

        let mut diffs = 0usize;
        for (a, b) in host.iter().zip(verify.iter()) {
            if a != b {
                diffs += 1;
            }
        }
        let up_gbps = (take as f64) / (up_us * 1e3);
        let dn_gbps = (take as f64) / (dn_us * 1e3);
        let label = path.file_name().and_then(|n| n.to_str()).unwrap_or("bank");
        println!(
            "CMM BANK {label} file_bytes={} tested={take} phy={phy:#x} diffs={diffs} up={up_us:.1}us ({up_gbps:.2} GB/s) dn={dn_us:.1}us ({dn_gbps:.2} GB/s)",
            meta.len()
        );
        if diffs != 0 {
            return Err(format!("bank CMM mismatch: {diffs} differing bytes").into());
        }
        Ok(())
    })();
    ctx.free(ptr);
    res
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn inspect_axmodel(
    ctx: &tessera_gpukit::ax8860::Context,
    path: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let data = std::fs::read(path)?;
    let model = ctx.load_axmodel(&data)?;
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.axmodel");
    println!(
        "AXMODEL {label} file_bytes={} inputs={} outputs={}",
        data.len(),
        model.inputs().len(),
        model.outputs().len()
    );
    for (i, spec) in model.inputs().iter().enumerate() {
        println!(
            "  in[{i:02}]  bytes={:12} shape={:?}",
            spec.bytes, spec.shape
        );
    }
    for (i, spec) in model.outputs().iter().enumerate() {
        println!(
            "  out[{i:02}] bytes={:12} shape={:?}",
            spec.bytes, spec.shape
        );
    }
    Ok(())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use std::path::Path;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut kdir: Option<String> = None;
    let mut chunk_bytes = 64usize * 1024 * 1024;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--chunk-bytes" => {
                chunk_bytes = args
                    .next()
                    .ok_or("missing value for --chunk-bytes")?
                    .parse()?;
            }
            other if kdir.is_none() => kdir = Some(other.to_string()),
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }
    let kdir = kdir.ok_or("usage: ax8860_qwen4_banks <kdir> [--chunk-bytes N]")?;
    let root = Path::new(&kdir);

    let json_path = root.join("qwen4exp-banks.json");
    if json_path.exists() {
        print_bank_summary(&json_path)?;
    }

    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    println!(
        "device={} arch={} driver={} units={}",
        plat.name, plat.arch, plat.driver, plat.units
    );

    let gdn_path = root.join("qwen4exp-gdn-nvfp4.bin");
    let banks_path = root.join("qwen4exp-banks.bin");
    if gdn_path.exists() {
        roundtrip_bank_file(&ctx, &gdn_path, chunk_bytes)?;
    }
    if banks_path.exists() {
        roundtrip_bank_file(&ctx, &banks_path, chunk_bytes)?;
    }

    let dec_path = root.join("dec_loop40_1m.axmodel");
    if dec_path.exists() {
        inspect_axmodel(&ctx, &dec_path)?;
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
