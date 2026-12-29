//! EXLR8 K2 to AX8860P LUT transcoder and SQNR probe.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
const NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.09105004,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

#[cfg(all(feature = "ax8860", target_os = "linux"))]
const LM16_LEVELS: [f32; 16] = [
    -1.0000, -0.7523, -0.5944, -0.4682, -0.3596, -0.2610, -0.1684, -0.0802, 0.0802, 0.1684, 0.2610,
    0.3596, 0.4682, 0.5944, 0.7523, 1.0000,
];

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn read_tensor_range(
    path: &std::path::Path,
    name: &str,
    rel_off: u64,
    take: usize,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};

    let mut file = File::open(path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    let mut hdr_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut hdr_bytes)?;
    let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)?;
    let entry = hdr
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let offsets = entry
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or("missing data_offsets")?;
    let start = offsets[0].as_u64().ok_or("bad start")?;
    let end = offsets[1].as_u64().ok_or("bad end")?;
    let avail = (end - start).saturating_sub(rel_off) as usize;
    let count = avail.min(take);
    let mut out = vec![0u8; count];
    file.seek(SeekFrom::Start(8 + header_len + start + rel_off))?;
    file.read_exact(&mut out)?;
    Ok(out)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let fexp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | fexp | (mant << 13))
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn nearest_idx(val: f32, levels: &[f32; 16]) -> u8 {
    let mut best_i = 0u8;
    let mut best_d = (val - levels[0]).abs();
    for (i, &lv) in levels.iter().enumerate().skip(1) {
        let d = (val - lv).abs();
        if d < best_d {
            best_d = d;
            best_i = i as u8;
        }
    }
    best_i
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn accumulate_lut4(
    weights: &[f32],
    levels: &[f32; 16],
    group_size: usize,
    pack_out: Option<&mut (Vec<u8>, Vec<f32>)>,
) -> (f64, f64) {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    let mut g = 0usize;
    let pack = pack_out;
    while g < weights.len() {
        let end = (g + group_size).min(weights.len());
        let mut amax = 0.0f32;
        for &w in &weights[g..end] {
            amax = amax.max(w.abs());
        }
        let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        if let Some((_, scales)) = pack {
            scales.push(amax);
        }
        let mut pair_byte = 0u8;
        for (off, &w) in weights[g..end].iter().enumerate() {
            let idx = nearest_idx(w * inv, levels);
            let wf = f64::from(w);
            let df = wf - f64::from(levels[idx as usize] * amax);
            sig += wf * wf;
            err += df * df;
            if let Some((nib, _)) = pack {
                if off.is_multiple_of(2) {
                    pair_byte = idx;
                } else {
                    pair_byte |= idx << 4;
                    nib.push(pair_byte);
                }
            }
        }
        g = end;
    }
    (sig, err)
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn sqnr_from_acc(sig: f64, err: f64) -> f32 {
    if err == 0.0 {
        f32::INFINITY
    } else {
        (10.0 * (sig / err).log10()) as f32
    }
}

#[cfg(all(feature = "ax8860", target_os = "linux"))]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use std::fs::{self, File};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::time::Instant;
    use tessera_mem::trellis::{self, Codebook};

    let mut model_dir: Option<String> = None;
    let mut layer = 0usize;
    let mut n_experts = 1usize;
    let mut projs = vec!["gate".to_string(), "up".to_string(), "down".to_string()];
    let mut write_nf4: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--layer" => layer = args.next().ok_or("missing value for --layer")?.parse()?,
            "--experts" => n_experts = args.next().ok_or("missing value for --experts")?.parse()?,
            "--all-experts" => n_experts = 128,
            "--projs" => {
                let raw = args.next().ok_or("missing value for --projs")?;
                projs = raw.split(',').map(|s| s.trim().to_string()).collect();
            }
            "--write-nf4" => {
                write_nf4 = Some(PathBuf::from(
                    args.next().ok_or("missing value for --write-nf4")?,
                ))
            }
            other if model_dir.is_none() => model_dir = Some(other.to_string()),
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }
    let model_dir = model_dir.ok_or(
        "usage: ax8860_k2_transcode <model_dir> [--layer N] [--experts M|--all-experts] [--projs gate,up,down] [--write-nf4 dir]",
    )?;
    let root = Path::new(&model_dir);
    let k2_path = root.join(format!("experts/exlr8-layer-{layer:03}.k2.safetensors"));
    let idx_path = root.join(format!("experts/exlr8-layer-{layer:03}.index.safetensors"));
    if let Some(ref dir) = write_nf4 {
        fs::create_dir_all(dir)?;
    }

    let mut tot_elems = 0u64;
    let mut tot_nf4_sig = 0.0f64;
    let mut tot_nf4_err = 0.0f64;
    let mut tot_lm_sig = 0.0f64;
    let mut tot_lm_err = 0.0f64;
    let t_all = Instant::now();

    for proj in &projs {
        let (rows, width) = (1152usize, 2304usize);
        let row_bytes = width * 2 / 8;
        let expert_bytes = rows * row_bytes;
        let codes = read_tensor_range(
            &k2_path,
            &format!("trellis.{proj}.pmcgx"),
            0,
            n_experts * expert_bytes,
        )?;
        let (su_name, sv_name, su_is_block) = if proj == "down" {
            (
                format!("k2.{proj}.suh"),
                format!("k2.{proj}.sv_block"),
                false,
            )
        } else {
            (
                format!("k2.{proj}.su_block"),
                format!("k2.{proj}.svh"),
                true,
            )
        };
        let su_stride = if su_is_block { width / 128 } else { rows };
        let sv_stride = if su_is_block { rows } else { width / 128 };
        let su_raw = read_tensor_range(&idx_path, &su_name, 0, n_experts * su_stride * 2)?;
        let sv_raw = read_tensor_range(&idx_path, &sv_name, 0, n_experts * sv_stride * 2)?;

        let mut nf4_sig = 0.0f64;
        let mut nf4_err = 0.0f64;
        let mut lm_sig = 0.0f64;
        let mut lm_err = 0.0f64;
        let mut p_elems = 0u64;
        let mut packed_buf = write_nf4.as_ref().map(|_| (Vec::new(), Vec::new()));
        let mut suh = vec![0.0f32; width];
        let mut decoded = vec![0.0f32; rows * width];
        let t_proj = Instant::now();

        for e in 0..n_experts {
            if su_is_block {
                for blk in 0..su_stride {
                    let pos = (e * su_stride + blk) * 2;
                    let s = f16_to_f32(u16::from_le_bytes([su_raw[pos], su_raw[pos + 1]]));
                    for c in 0..128usize {
                        suh[blk * 128 + c] = s;
                    }
                }
            } else {
                for (c, slot) in suh.iter_mut().enumerate().take(width) {
                    let pos = (e * su_stride + (c % su_stride)) * 2;
                    *slot = f16_to_f32(u16::from_le_bytes([su_raw[pos], su_raw[pos + 1]]));
                }
            }
            let e_off = e * expert_bytes;
            for r in 0..rows {
                let sv_idx = if su_is_block {
                    r
                } else {
                    (r / 64).min(sv_stride - 1)
                };
                let spos = (e * sv_stride + sv_idx) * 2;
                let svh = f16_to_f32(u16::from_le_bytes([sv_raw[spos], sv_raw[spos + 1]]));
                let rc = &codes[e_off + r * row_bytes..e_off + (r + 1) * row_bytes];
                let dst = &mut decoded[r * width..(r + 1) * width];
                trellis::decode_row(2, Codebook::Pmcgx, rc, &suh, svh, dst)
                    .ok_or("trellis::decode_row failed")?;
            }
            let (ns, ne) = accumulate_lut4(&decoded, &NF4_LEVELS, 128, packed_buf.as_mut());
            let (ls, le) = accumulate_lut4(&decoded, &LM16_LEVELS, 128, None);
            nf4_sig += ns;
            nf4_err += ne;
            lm_sig += ls;
            lm_err += le;
            p_elems += decoded.len() as u64;
        }
        let proj_ms = t_proj.elapsed().as_secs_f64() * 1e3;
        let mb_s = ((p_elems as f64) * 2.0 / 1e6) / (proj_ms / 1e3);
        println!(
            "K2 PROJ layer={layer:03} proj={proj:4} experts={n_experts:3} elems={p_elems:10} | NF4={:.2} dB | LM16={:.2} dB | {proj_ms:7.1} ms ({mb_s:6.1} MB/s BF16)",
            sqnr_from_acc(nf4_sig, nf4_err),
            sqnr_from_acc(lm_sig, lm_err)
        );
        if let (Some(dir), Some((nib, scales))) = (write_nf4.as_ref(), packed_buf) {
            let wp = dir.join(format!("layer{layer:03}_{proj}_w_nf4.bin"));
            let sp = dir.join(format!("layer{layer:03}_{proj}_sc_nf4.bin"));
            File::create(&wp)?.write_all(&nib)?;
            let mut sf = File::create(&sp)?;
            for s in scales {
                sf.write_all(&s.to_le_bytes())?;
            }
        }
        tot_elems += p_elems;
        tot_nf4_sig += nf4_sig;
        tot_nf4_err += nf4_err;
        tot_lm_sig += lm_sig;
        tot_lm_err += lm_err;
    }

    let tot_ms = t_all.elapsed().as_secs_f64() * 1e3;
    let tot_mb_s = ((tot_elems as f64) * 2.0 / 1e6) / (tot_ms / 1e3);
    println!(
        "K2 TOTAL layer={layer:03} experts={n_experts:3} elems={tot_elems} | NF4={:.2} dB | LM16={:.2} dB | {tot_ms:.1} ms ({tot_mb_s:.1} MB/s BF16)",
        sqnr_from_acc(tot_nf4_sig, tot_nf4_err),
        sqnr_from_acc(tot_lm_sig, tot_lm_err)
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
