//! GGUF tokenizer, PLE lookup, and chat prompt encoding.

pub(super) const TOKEN_EMBD_OFFSET: u64 = 39_891_066_880;
pub(super) const TOKEN_EMBD_ROW_BYTES: u64 = 4096;
pub(super) const TOKEN_EMBD_VOCAB: u64 = 248_320;
pub(super) const ROPE_POSITIONS: usize = 32_768;
pub(super) const ROPE_ROW_F32_BYTES: usize = 128;
pub(super) const ROPE_HALF_BYTES: usize = ROPE_POSITIONS * ROPE_ROW_F32_BYTES;
pub(super) const BOS_TOKEN_ID: u32 = 248_044;
pub(super) const EOS_TOKEN_ID: u32 = 248_046;

pub(super) use crate::bpe::Vocab;

pub(super) const PLE_OFFSET: u64 = 18_130_579_456;

pub(super) struct PleConfig {
    heads_per_ngram: usize,
    pub(super) row_elems: usize,
    multipliers: Vec<i64>,
    pub(super) offsets: Vec<i64>,
    vocab_sizes: Vec<i64>,
}

impl PleConfig {
    pub(super) fn from_json(path: &std::path::Path) -> Option<Self> {
        let val: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        let ple = val.get("ple").unwrap_or(&val);
        let heads_per_ngram = ple
            .get("heads_per_ngram")
            .and_then(|v| v.as_u64())
            .unwrap_or(8) as usize;
        let row_elems = ple.get("row_elems").and_then(|v| v.as_u64()).unwrap_or(128) as usize;
        let parse_i64_vec = |key: &str| -> Vec<i64> {
            ple.get(key)
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
                .unwrap_or_default()
        };
        let multipliers = parse_i64_vec("layer_multipliers");
        let offsets = parse_i64_vec("head_offsets");
        let vocab_sizes = parse_i64_vec("head_vocab_sizes");
        if multipliers.len() < 2 || offsets.is_empty() || offsets.len() != vocab_sizes.len() {
            return None;
        }
        Some(Self {
            heads_per_ngram,
            row_elems,
            multipliers,
            offsets,
            vocab_sizes,
        })
    }

    pub(super) fn fill_row_ids(&self, history: &[u32], out: &mut Vec<u64>) {
        out.clear();
        let cur = i64::from(*history.last().unwrap_or(&0));
        let prev1 = if history.len() >= 2 {
            i64::from(history[history.len() - 2])
        } else {
            i64::from(BOS_TOKEN_ID)
        };
        let prev2 = if history.len() >= 3 {
            i64::from(history[history.len() - 3])
        } else {
            i64::from(BOS_TOKEN_ID)
        };
        let two = cur.wrapping_mul(self.multipliers[0]) ^ prev1.wrapping_mul(self.multipliers[1]);
        let m2 = self.multipliers.get(2).copied().unwrap_or(0);
        let three = two ^ prev2.wrapping_mul(m2);
        for (h, (&off, &vsz)) in self.offsets.iter().zip(self.vocab_sizes.iter()).enumerate() {
            let raw = if h < self.heads_per_ngram { two } else { three } as u64;
            let idx = (off as u64).wrapping_add(raw % (vsz.max(1) as u64));
            out.push(idx);
        }
    }
}

pub(super) fn f32_row_bf16(src: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, chunk) in src.as_chunks::<4>().0.iter().take(32).enumerate() {
        let bits = u32::from_le_bytes(*chunk);
        let lsb = (bits >> 16) & 1;
        let bf16 = (bits.wrapping_add(0x7fff + lsb) >> 16) as u16;
        let bytes = bf16.to_le_bytes();
        out[2 * i] = bytes[0];
        out[2 * i + 1] = bytes[1];
    }
    out
}

pub(super) const IM_START_ID: u32 = 248_045;
pub(super) const IM_END_ID: u32 = 248_046;
pub(super) const THINK_START_ID: u32 = 248_068;
pub(super) const THINK_END_ID: u32 = 248_069;

pub(super) fn encode_chat_prompt(req: &serde_json::Value, vocab: &Vocab) -> Vec<u32> {
    if let Some(arr) = req.get("messages").and_then(|v| v.as_array())
        && !arr.is_empty()
    {
        let mut out = Vec::new();
        for msg in arr {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
            out.push(IM_START_ID);
            out.extend(vocab.encode(&format!("{role}\n{content}")));
            out.push(IM_END_ID);
            out.extend(vocab.encode("\n"));
        }
        out.push(IM_START_ID);
        out.extend(vocab.encode("assistant\n"));
        out.push(THINK_START_ID);
        out.extend(vocab.encode("\n\n"));
        out.push(THINK_END_ID);
        out.extend(vocab.encode("\n\n"));
        return out;
    }
    let raw = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    vocab.encode(raw)
}

pub(super) fn load_selector(
    explicit: Option<&std::path::Path>,
    pack_val: Option<&serde_json::Value>,
    pack_dir: &std::path::Path,
    banks_dir: Option<&std::path::Path>,
    model_rank: Option<usize>,
) -> Result<Option<crate::selector::Selector>, Box<dyn std::error::Error>> {
    use crate::selector::{CodebookOrder, Selector, parse_order};
    use std::path::PathBuf;

    let sel_meta = pack_val.and_then(|v| v.get("selector"));
    let meta_rank = sel_meta
        .and_then(|s| s.get("rank"))
        .and_then(|v| v.as_u64())
        .map(|r| r as usize);
    let meta_order = if let Some(arr) = sel_meta
        .and_then(|s| s.get("order"))
        .and_then(|v| v.as_array())
    {
        if arr.len() != 2 {
            return Err("selector order in dflash_pack.json must have 2 entries".into());
        }
        let a = arr[0].as_str().ok_or("selector order[0] must be string")?;
        let b = arr[1].as_str().ok_or("selector order[1] must be string")?;
        parse_order(a, b)?
    } else {
        CodebookOrder::PredFirst
    };

    struct Target {
        path: PathBuf,
        off: u64,
        rows: Option<usize>,
        rank: usize,
        order: CodebookOrder,
        tag: &'static str,
    }
    let target = if let Some(path) = explicit {
        let rank = meta_rank
            .or(model_rank)
            .ok_or("cannot determine selector rank for --dflash-selector")?;
        Some(Target {
            path: path.to_path_buf(),
            off: 0,
            rows: None,
            rank,
            order: meta_order,
            tag: "",
        })
    } else if let Some(meta) = sel_meta
        && let Some(raw_file) = meta.get("file").and_then(|v| v.as_str())
    {
        if let Some(dt) = meta.get("dtype").and_then(|v| v.as_str())
            && dt != "f16"
        {
            return Err(format!("unsupported selector dtype {dt} (expected f16)").into());
        }
        let p = PathBuf::from(raw_file);
        let resolved = if p.is_absolute() {
            p
        } else if pack_dir.join(&p).exists() {
            pack_dir.join(&p)
        } else if let Some(bdir) = banks_dir
            && bdir.join(&p).exists()
        {
            bdir.join(&p)
        } else {
            pack_dir.join(&p)
        };
        if !resolved.exists() {
            eprintln!(
                "  [init] dflash_selector missing at {}, falling back to dfl_out[05] argmax",
                resolved.display()
            );
            return Ok(None);
        }
        let off = meta.get("off").and_then(|v| v.as_u64()).unwrap_or(0);
        let rows = meta
            .get("rows")
            .and_then(|v| v.as_u64())
            .map(|r| r as usize);
        let rank = meta_rank
            .or(model_rank)
            .ok_or("missing selector rank in dflash_pack.json")?;
        Some(Target {
            path: resolved,
            off,
            rows,
            rank,
            order: meta_order,
            tag: "",
        })
    } else {
        let mut found = None;
        for dir in banks_dir.into_iter().chain(std::iter::once(pack_dir)) {
            let candidate = dir.join("dflash2-selector-f16.bin");
            if candidate.exists() {
                let rank = model_rank
                    .ok_or("cannot determine selector rank from dfl_step output[03] shape")?;
                found = Some(Target {
                    path: candidate,
                    off: 0,
                    rows: None,
                    rank,
                    order: CodebookOrder::PredFirst,
                    tag: " auto-discovered",
                });
                break;
            }
        }
        found
    };

    let Some(Target {
        path,
        off,
        rows,
        rank,
        order,
        tag,
    }) = target
    else {
        eprintln!("  [init] dflash_selector not found, falling back to dfl_out[05] argmax");
        return Ok(None);
    };
    let sel = Selector::from_file(&path, off, rows, rank, order)?;
    if let Some(mr) = model_rank
        && sel.rank() != mr
    {
        return Err(format!(
            "selector rank {} does not match model output[03] rank {mr}",
            sel.rank()
        )
        .into());
    }
    eprintln!(
        "  [init] dflash_selector{tag}={} rows={} rank={} order={:?}",
        path.display(),
        sel.vocab(),
        sel.rank(),
        sel.order()
    );
    Ok(Some(sel))
}

pub(super) fn load_pack_banks(
    json_path: &std::path::Path,
    default_bin: &str,
) -> Result<
    (
        serde_json::Value,
        std::collections::HashMap<String, crate::stage::BankMeta>,
    ),
    Box<dyn std::error::Error>,
> {
    use crate::stage::BankMeta;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    let val: serde_json::Value = serde_json::from_slice(&std::fs::read(json_path)?)?;
    let base_dir = json_path.parent().unwrap_or(Path::new("."));
    let default_file = val
        .get("file")
        .and_then(|v| v.as_str())
        .unwrap_or(default_bin);
    let mut map = HashMap::new();
    if let Some(obj) = val
        .get("banks")
        .or_else(|| val.get("tensors"))
        .and_then(|v| v.as_object())
    {
        for (name, entry) in obj {
            let rel = entry
                .get("file")
                .and_then(|v| v.as_str())
                .unwrap_or(default_file);
            let raw_path = PathBuf::from(rel);
            let path = if raw_path.is_absolute() {
                raw_path
            } else {
                base_dir.join(raw_path)
            };
            let offset = entry
                .get("off")
                .or_else(|| entry.get("offset"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("missing off for bank {name} in {}", json_path.display()))?;
            let bytes = entry
                .get("bytes")
                .or_else(|| entry.get("nbytes"))
                .or_else(|| entry.get("size"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| {
                    format!("missing bytes for bank {name} in {}", json_path.display())
                })?;
            if bytes > 0 {
                map.insert(
                    name.clone(),
                    BankMeta {
                        path,
                        offset,
                        bytes,
                    },
                );
            }
        }
    }
    Ok((val, map))
}

pub(super) fn discover_ver_pack(
    explicit: Option<&std::path::Path>,
    ver_head: Option<&std::path::Path>,
    kdir: &std::path::Path,
) -> Option<std::path::PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let head_path = ver_head?;
    let dir = head_path.parent()?;
    let stem = head_path.file_stem()?.to_string_lossy();
    let kdir_banks = kdir.join("qwen4exp-banks.json");
    let candidates = [
        dir.join(format!("{stem}.json")),
        dir.join(format!("{stem}_pack.json")),
        dir.join("ver_head_pack.json"),
        dir.join("qwen4exp-banks.json"),
    ];
    candidates
        .into_iter()
        .find(|cand| cand.exists() && *cand != kdir_banks)
}

pub(super) fn alloc_stream_bank(
    ctx: &tessera_gpukit::ax8860::Context,
    pool: &mut crate::runner::CmmPool<'_>,
    name: &str,
    meta: &crate::stage::BankMeta,
    alloc_bytes: usize,
) -> Result<u64, Box<dyn std::error::Error>> {
    use tessera_gpukit::device::Device;
    if !meta.path.exists() {
        return Err(format!(
            "bank tensor {name} backing file missing: {}",
            meta.path.display()
        )
        .into());
    }
    let ptr = pool.alloc_cached(alloc_bytes)?;
    let raw_bytes = meta.bytes as usize;
    if raw_bytes < alloc_bytes {
        ctx.zero(ptr, alloc_bytes)?;
    }
    crate::runner::stream_bank(ctx, &meta.path, meta.offset, raw_bytes, ptr)?;
    if raw_bytes < alloc_bytes {
        ctx.flush_cache(ptr, alloc_bytes)?;
    }
    Ok(ptr)
}
