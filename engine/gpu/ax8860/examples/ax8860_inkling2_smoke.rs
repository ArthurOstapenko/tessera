//! Loads real `inkling-2-mini-exlr8-k2` tensors into AX8860P CMM and verifies roundtrip.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn read_safetensors_header(
    path: &std::path::Path,
) -> Result<(u64, serde_json::Map<String, serde_json::Value>), Box<dyn std::error::Error>> {
    use std::fs::File;
    use std::io::Read;

    let mut file = File::open(path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let val: serde_json::Value = serde_json::from_slice(&header_bytes)?;
    let map = val
        .as_object()
        .ok_or("safetensors header is not a JSON object")?
        .clone();
    Ok((8 + header_len, map))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
struct TensorEntry {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    start: u64,
    end: u64,
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn first_tensor(
    header: &serde_json::Map<String, serde_json::Value>,
) -> Result<TensorEntry, Box<dyn std::error::Error>> {
    for (name, meta) in header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = meta
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or("missing tensor dtype")?
            .to_string();
        let shape: Vec<u64> = meta
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or("missing tensor shape")?
            .iter()
            .filter_map(|v| v.as_u64())
            .collect();
        let offsets = meta
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or("missing tensor data_offsets")?;
        let start = offsets
            .first()
            .and_then(|v| v.as_u64())
            .ok_or("missing start offset")?;
        let end = offsets
            .get(1)
            .and_then(|v| v.as_u64())
            .ok_or("missing end offset")?;
        return Ok(TensorEntry {
            name: name.clone(),
            dtype,
            shape,
            start,
            end,
        });
    }
    Err("safetensors file is empty".into())
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use std::fs::{self, File};
    use std::io::{Read, Seek, SeekFrom};
    use std::path::Path;
    use std::time::Instant;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let args: Vec<String> = env::args().collect();
    let Some(model_dir) = args.get(1) else {
        return Err("usage: ax8860_inkling2_smoke <model_dir> [layer] [--cached]".into());
    };
    let use_cached = args.iter().any(|a| a == "--cached");
    let layer: usize = args
        .get(2)
        .filter(|a| *a != "--cached")
        .map_or(Ok(0), |s| s.parse())?;
    let root = Path::new(model_dir);

    let cfg: serde_json::Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    let hidden = text["hidden_size"].as_u64().unwrap_or(0);
    let layers = text["num_hidden_layers"].as_u64().unwrap_or(0);
    let experts = text["n_routed_experts"].as_u64().unwrap_or(0);
    let active = text["num_experts_per_tok"].as_u64().unwrap_or(0);
    println!(
        "model=inkling2_loop hidden={hidden} layers={layers} experts={experts} active={active}"
    );

    let nonexp_path = root.join("model-nonexperts.safetensors");
    let (_, nonexp_hdr) = read_safetensors_header(&nonexp_path)?;
    let ne = first_tensor(&nonexp_hdr)?;
    println!(
        "nonexperts tensors={} sample={} dtype={} shape={:?} bytes={}",
        nonexp_hdr.len().saturating_sub(1),
        ne.name,
        ne.dtype,
        ne.shape,
        ne.end - ne.start
    );

    let k2_path = root.join(format!("experts/exlr8-layer-{layer:03}.k2.safetensors"));
    let (k2_base, k2_hdr) = read_safetensors_header(&k2_path)?;
    let t = first_tensor(&k2_hdr)?;
    let t_bytes = (t.end - t.start) as usize;
    println!(
        "k2_layer={layer:03} tensors={} target={} dtype={} shape={:?} bytes={t_bytes}",
        k2_hdr.len().saturating_sub(1),
        t.name,
        t.dtype,
        t.shape
    );

    let mut host = vec![0u8; t_bytes];
    let mut file = File::open(&k2_path)?;
    file.seek(SeekFrom::Start(k2_base + t.start))?;
    file.read_exact(&mut host)?;

    let ctx = Context::new(0)?;
    let plat = ctx.platform();
    println!(
        "device={} arch={} driver={} units={}",
        plat.name, plat.arch, plat.driver, plat.units
    );

    let mode = if use_cached { "cached" } else { "uncached" };
    let ptr = if use_cached {
        ctx.alloc_cached(t_bytes)?
    } else {
        ctx.alloc(t_bytes)?
    };
    let res = (|| -> Result<(), Box<dyn std::error::Error>> {
        let phy = ctx.phys_addr(ptr)?;
        let t0 = Instant::now();
        ctx.upload(ptr, &host)?;
        if use_cached {
            ctx.flush_cache(ptr, t_bytes)?;
        }
        let up_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut verify = vec![0u8; t_bytes];
        let t1 = Instant::now();
        if use_cached {
            ctx.invalidate_cache(ptr, t_bytes)?;
        }
        ctx.download(ptr, &mut verify)?;
        let dn_us = t1.elapsed().as_secs_f64() * 1e6;

        let mut diffs = 0usize;
        for (a, b) in host.iter().zip(verify.iter()) {
            if a != b {
                diffs += 1;
            }
        }
        let up_gbps = (t_bytes as f64) / (up_us * 1e3);
        let dn_gbps = (t_bytes as f64) / (dn_us * 1e3);
        println!(
            "CMM ROUNDTRIP ({mode}) phy={phy:#x} bytes={t_bytes} diffs={diffs} up={up_us:.1}us ({up_gbps:.2} GB/s) dn={dn_us:.1}us ({dn_gbps:.2} GB/s)"
        );
        if diffs != 0 {
            return Err(format!("CMM roundtrip mismatch: {diffs} differing bytes").into());
        }
        Ok(())
    })();
    ctx.free(ptr);
    res
}

#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
