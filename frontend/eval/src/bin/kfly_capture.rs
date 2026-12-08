//! Capture served-EXLR8 Hy4 DFly2 training shards.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use tessera_bundle::Overrides;
use tessera_engine::{Engine, Pins, PleStore, Recipe, Row, Steps};

type Failure = Box<dyn std::error::Error + Send + Sync>;

const NUM_KV_LAYERS: usize = 5;
const KV_DIM: usize = 576;
const HID_DIM: usize = 3072;
const LAYER_TAP_STRIDE: usize = KV_DIM + 1; // 576 kv + 1 router top-1 expert id
const TOTAL_TAP_WIDTH: usize = NUM_KV_LAYERS * LAYER_TAP_STRIDE + HID_DIM; // 5957

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

struct TensorEntry<'a> {
    name: &'a str,
    dtype: &'a str,
    shape: Vec<usize>,
    bytes: &'a [u8],
}

fn write_safetensors(path: &Path, entries: &[TensorEntry<'_>]) -> Result<(), Failure> {
    let mut header_map = serde_json::Map::new();
    let mut offset: usize = 0;
    for e in entries {
        let end = offset + e.bytes.len();
        header_map.insert(
            e.name.to_string(),
            serde_json::json!({
                "dtype": e.dtype,
                "shape": e.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    let tmp = path.with_extension("safetensors.tmp");
    {
        let f = File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        w.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&header_bytes)?;
        for e in entries {
            w.write_all(e.bytes)?;
        }
        w.flush()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

fn as_bytes<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

struct InputCorpus {
    n_rows: usize,
    seq_len: usize,
    n_anchors: usize,
    ids: Vec<u32>,
    anchors: Vec<u32>,
}

fn read_input_bin(path: &Path) -> Result<InputCorpus, Failure> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic != b"KFLYIN01" {
        return Err(format!("bad magic in {}: {:?}", path.display(), magic).into());
    }
    let mut hdr = [0u8; 12];
    f.read_exact(&mut hdr)?;
    let n_rows = u32::from_le_bytes(hdr[0..4].try_into()?) as usize;
    let seq_len = u32::from_le_bytes(hdr[4..8].try_into()?) as usize;
    let n_anchors = u32::from_le_bytes(hdr[8..12].try_into()?) as usize;

    let mut ids = vec![0u32; n_rows * seq_len];
    let mut anchors = vec![0u32; n_rows * n_anchors];
    for r in 0..n_rows {
        let id_slice = &mut ids[r * seq_len..(r + 1) * seq_len];
        let mut buf = vec![0u8; seq_len * 4];
        f.read_exact(&mut buf)?;
        for (i, ch) in buf.as_chunks::<4>().0.iter().enumerate() {
            id_slice[i] = u32::from_le_bytes(*ch);
        }
        let anc_slice = &mut anchors[r * n_anchors..(r + 1) * n_anchors];
        let mut abuf = vec![0u8; n_anchors * 4];
        f.read_exact(&mut abuf)?;
        for (i, ch) in abuf.as_chunks::<4>().0.iter().enumerate() {
            anc_slice[i] = u32::from_le_bytes(*ch);
        }
    }
    Ok(InputCorpus {
        n_rows,
        seq_len,
        n_anchors,
        ids,
        anchors,
    })
}

struct SplitJob {
    prefix: String,
    input_bin: PathBuf,
    out_dir: PathBuf,
}

fn run() -> Result<(), Failure> {
    let mut model_dir = PathBuf::new();
    let mut manifest: Option<String> = Some("bit350-v3".to_string());
    let mut splits: Vec<SplitJob> = Vec::new();
    let mut shard_rows: usize = 8;
    let mut chunk: usize = 2048;
    let mut k_draft: usize = 5;
    let mut kv_dtype: Option<String> = Some("fp8".to_string());

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" => model_dir = PathBuf::from(it.next().ok_or("--model")?),
            "--manifest" => manifest = Some(it.next().ok_or("--manifest")?),
            "--split" => {
                let spec = it.next().ok_or("--split")?;
                let parts: Vec<&str> = spec.splitn(3, ':').collect();
                if parts.len() != 3 {
                    return Err(
                        format!("--split must be prefix:input_bin:out_dir, got {spec}").into(),
                    );
                }
                splits.push(SplitJob {
                    prefix: parts[0].to_string(),
                    input_bin: PathBuf::from(parts[1]),
                    out_dir: PathBuf::from(parts[2]),
                });
            }
            "--shard-rows" => shard_rows = it.next().ok_or("--shard-rows")?.parse()?,
            "--chunk" => chunk = it.next().ok_or("--chunk")?.parse()?,
            "--horizon" => k_draft = it.next().ok_or("--horizon")?.parse()?,
            "--kv-dtype" => kv_dtype = Some(it.next().ok_or("--kv-dtype")?),
            other => return Err(format!("unknown arg: {other}").into()),
        }
    }
    if model_dir.as_os_str().is_empty() || splits.is_empty() {
        return Err("usage: kfly-capture --model <dir> --split prefix:in.bin:out_dir ...".into());
    }

    let mut loaded_splits = Vec::new();
    let mut max_seq = 0usize;
    let mut total_pending_shards = 0usize;
    for sp in splits {
        fs::create_dir_all(&sp.out_dir)?;
        let corpus = read_input_bin(&sp.input_bin)?;
        max_seq = max_seq.max(corpus.seq_len);
        let n_shards = corpus.n_rows.div_ceil(shard_rows);
        let pending: Vec<usize> = (0..n_shards)
            .filter(|&s| {
                !sp.out_dir
                    .join(format!("{}_{s:04}.safetensors", sp.prefix))
                    .is_file()
            })
            .collect();
        total_pending_shards += pending.len();
        eprintln!(
            "[kfly-capture] split={} rows={} seq_len={} pending_shards={}/{}",
            sp.prefix,
            corpus.n_rows,
            corpus.seq_len,
            pending.len(),
            n_shards
        );
        loaded_splits.push((sp, corpus, pending));
    }

    let w_block = k_draft + 1;
    if total_pending_shards == 0 {
        eprintln!("[kfly-capture] all shards already exist across all splits!");
        return Ok(());
    }

    let tap_layers: [u64; 11] = [69, 73, 77, 81, 85, 111, 115, 119, 123, 127, 43];
    let t_load = Instant::now();
    let settings = tessera_frontend_settings::read();
    let loaded = tessera_bundle::load_tapped(
        &model_dir,
        [1, max_seq as u64],
        &[],
        Steps::Plain,
        &Overrides::default(),
        manifest.as_deref(),
        &tap_layers,
    )?;
    let mut pins = loaded
        .pins
        .unwrap_or_else(|| Pins::all(tessera_engine::form::BF16_FORM));
    if let Some(ref kd) = kv_dtype
        && let Some(form) = tessera_engine::form::named(kd)
    {
        pins = pins.kept(form);
    }
    let recipe = Recipe {
        pins,
        config: loaded.config,
        ..Recipe::default()
    };
    let mut engine = Engine::open(loaded.graph, max_seq, &recipe, &settings)?;
    if let Some(ple) = loaded.ple {
        engine.set_ple(PleStore::open(ple)?);
    }
    (loaded.weights).each(|at, w| engine.load_weight(at, w))?;
    engine.ready()?;
    eprintln!(
        "[kfly-capture] manifest={:?} ready on {} in {:.1}s",
        manifest,
        engine.device(),
        t_load.elapsed().as_secs_f64()
    );

    let t_cap = Instant::now();
    let mut total_done_rows = 0usize;

    for (sp, corpus, pending) in loaded_splits {
        if pending.is_empty() {
            continue;
        }
        let s_len = corpus.seq_len;
        let m_a = corpus.n_anchors;
        eprintln!(
            "[kfly-capture] === START SPLIT {} ({} pending shards) ===",
            sp.prefix,
            pending.len()
        );
        for s_idx in pending {
            let r_start = s_idx * shard_rows;
            let r_end = (r_start + shard_rows).min(corpus.n_rows);
            let b = r_end - r_start;

            let mut a_buf = vec![0i32; b * m_a];
            let mut tin_buf = vec![0i32; b * m_a * w_block];
            let mut pred_buf = vec![0i32; b * m_a * k_draft];
            let mut x0_buf = vec![0u16; b * m_a * HID_DIM];
            let mut ht_buf = vec![0u16; b * m_a * k_draft * HID_DIM];
            let mut x1_buf = vec![0u16; b * NUM_KV_LAYERS * s_len * KV_DIM];
            let mut r1_buf = vec![0u16; b * NUM_KV_LAYERS * s_len];

            for local_i in 0..b {
                let row_i = r_start + local_i;
                let row_ids = &corpus.ids[row_i * s_len..(row_i + 1) * s_len];
                let row_anc = &corpus.anchors[row_i * m_a..(row_i + 1) * m_a];

                engine.seed_ple(0, &[]);

                let mut full_preds = vec![0u32; s_len];
                let mut full_taps = vec![0f32; s_len * TOTAL_TAP_WIDTH];

                let mut pos = 0usize;
                while pos < s_len {
                    let end = (pos + chunk).min(s_len);
                    let rows: Vec<Row> = (pos..end)
                        .map(|p| Row {
                            token: row_ids[p],
                            position: p as u32,
                            slot: 0,
                        })
                        .collect();
                    let (preds, taps) = engine.step_taps(&rows)?;
                    let n = end - pos;
                    if taps.len() != n * TOTAL_TAP_WIDTH {
                        return Err(format!(
                            "tap width mismatch: got {} expected {} ({} * {})",
                            taps.len(),
                            n * TOTAL_TAP_WIDTH,
                            n,
                            TOTAL_TAP_WIDTH
                        )
                        .into());
                    }
                    full_preds[pos..end].copy_from_slice(&preds[..n]);
                    full_taps[pos * TOTAL_TAP_WIDTH..end * TOTAL_TAP_WIDTH].copy_from_slice(&taps);
                    pos = end;
                }

                let x1_row_base = local_i * NUM_KV_LAYERS * s_len * KV_DIM;
                let r1_row_base = local_i * NUM_KV_LAYERS * s_len;
                for p in 0..s_len {
                    let row_off = p * TOTAL_TAP_WIDTH;
                    for l in 0..NUM_KV_LAYERS {
                        let l_off = row_off + l * LAYER_TAP_STRIDE;
                        let dst_kv = x1_row_base + (l * s_len + p) * KV_DIM;
                        for d in 0..KV_DIM {
                            x1_buf[dst_kv + d] = f32_to_bf16(full_taps[l_off + d]);
                        }
                        let exp_id = full_taps[l_off + KV_DIM].round().clamp(0.0, 65535.0) as u16;
                        r1_buf[r1_row_base + l * s_len + p] = exp_id;
                    }
                }

                let hid_off_in_row = NUM_KV_LAYERS * LAYER_TAP_STRIDE;
                for (ai, &anc_u32) in row_anc.iter().enumerate() {
                    let anc = anc_u32 as usize;
                    a_buf[local_i * m_a + ai] = anc as i32;
                    let tin_dst = (local_i * m_a + ai) * w_block;
                    for w in 0..w_block {
                        tin_buf[tin_dst + w] = row_ids[anc + w] as i32;
                    }
                    let pred_dst = (local_i * m_a + ai) * k_draft;
                    for k in 0..k_draft {
                        pred_buf[pred_dst + k] = full_preds[anc + k] as i32;
                    }
                    let x0_src = (anc - 1) * TOTAL_TAP_WIDTH + hid_off_in_row;
                    let x0_dst = (local_i * m_a + ai) * HID_DIM;
                    for d in 0..HID_DIM {
                        x0_buf[x0_dst + d] = f32_to_bf16(full_taps[x0_src + d]);
                    }
                    let ht_base = (local_i * m_a + ai) * k_draft * HID_DIM;
                    for k in 0..k_draft {
                        let h_src = (anc + k) * TOTAL_TAP_WIDTH + hid_off_in_row;
                        let h_dst = ht_base + k * HID_DIM;
                        for d in 0..HID_DIM {
                            ht_buf[h_dst + d] = f32_to_bf16(full_taps[h_src + d]);
                        }
                    }
                }
                total_done_rows += 1;
            }

            let shard_path = sp
                .out_dir
                .join(format!("{}_{s_idx:04}.safetensors", sp.prefix));
            let entries = [
                TensorEntry {
                    name: "a",
                    dtype: "I32",
                    shape: vec![b, m_a],
                    bytes: as_bytes(&a_buf),
                },
                TensorEntry {
                    name: "t_in",
                    dtype: "I32",
                    shape: vec![b, m_a, w_block],
                    bytes: as_bytes(&tin_buf),
                },
                TensorEntry {
                    name: "pred_t",
                    dtype: "I32",
                    shape: vec![b, m_a, k_draft],
                    bytes: as_bytes(&pred_buf),
                },
                TensorEntry {
                    name: "x0",
                    dtype: "BF16",
                    shape: vec![b, m_a, HID_DIM],
                    bytes: as_bytes(&x0_buf),
                },
                TensorEntry {
                    name: "h_t",
                    dtype: "BF16",
                    shape: vec![b, m_a, k_draft, HID_DIM],
                    bytes: as_bytes(&ht_buf),
                },
                TensorEntry {
                    name: "x1",
                    dtype: "BF16",
                    shape: vec![b, NUM_KV_LAYERS, s_len, KV_DIM],
                    bytes: as_bytes(&x1_buf),
                },
                TensorEntry {
                    name: "r1",
                    dtype: "U16",
                    shape: vec![b, NUM_KV_LAYERS, s_len],
                    bytes: as_bytes(&r1_buf),
                },
            ];
            write_safetensors(&shard_path, &entries)?;
            let elapsed = t_cap.elapsed().as_secs_f64();
            let rate = total_done_rows as f64 / elapsed.max(1e-6);
            eprintln!(
                "[kfly-capture] {} | done_rows={} | {:.2} rows/s ({:.0} tok/s)",
                shard_path.file_name().unwrap().to_string_lossy(),
                total_done_rows,
                rate,
                rate * s_len as f64
            );
        }
    }

    eprintln!(
        "[kfly-capture] COMPLETE! total_rows={} in {:.1}s",
        total_done_rows,
        t_cap.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> ExitCode {
    // SAFETY: called on the main thread before spawning workers.
    unsafe { tessera_engine::configure_heap() };
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("kfly-capture: {e}");
            ExitCode::FAILURE
        }
    }
}
