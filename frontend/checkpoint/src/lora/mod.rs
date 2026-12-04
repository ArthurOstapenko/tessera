//! LoRA adapter loading and weight merging for checkpoints.

#[cfg(test)]
mod lora_test;

use crate::{Error as CpError, File, Offer, Slice, Stored};
use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_engine::{Bf16, F16, Filed};

type Failure = Box<dyn Error + Send + Sync>;

/// One LoRA file or folder and its scale.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraSpec {
    pub path: PathBuf,
    pub scale: f32,
}

impl LoraSpec {
    /// Parses `<path>` or `<path>:<scale>`.
    pub fn parse(spec: &str) -> Result<Self, String> {
        if spec.is_empty() {
            return Err("empty --lora spec".into());
        }
        if Path::new(spec).exists() {
            return Ok(Self {
                path: PathBuf::from(spec),
                scale: 1.0,
            });
        }
        if let Some((left, right)) = spec.rsplit_once(':')
            && !left.is_empty()
            && let Ok(scale) = right.parse::<f32>()
        {
            if !scale.is_finite() {
                return Err(format!("non-finite LoRA scale: {right}"));
            }
            return Ok(Self {
                path: PathBuf::from(left),
                scale,
            });
        }
        Ok(Self {
            path: PathBuf::from(spec),
            scale: 1.0,
        })
    }

    /// Resolves a file or directory to one safetensors path.
    pub fn resolve(&self) -> Result<PathBuf, Failure> {
        if self.path.is_file() {
            return Ok(self.path.clone());
        }
        if !self.path.is_dir() {
            return Err(format!("LoRA path not found: {}", self.path.display()).into());
        }
        let standard = self.path.join("pytorch_lora_weights.safetensors");
        if standard.is_file() {
            return Ok(standard);
        }
        let mut found: Vec<PathBuf> = std::fs::read_dir(&self.path)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        found.sort();
        match found.as_slice() {
            [one] => Ok(one.clone()),
            [] => Err(format!("no .safetensors file in {}", self.path.display()).into()),
            many => {
                let names: Vec<String> = many
                    .iter()
                    .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                    .collect();
                Err(format!(
                    "multiple LoRA files in {}: pass one directly ({})",
                    self.path.display(),
                    names.join(", ")
                )
                .into())
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SliceOp {
    Full,
    Third(usize),
    SwapHalves,
}

#[derive(Clone, Debug)]
enum Term {
    LowRank {
        file: usize,
        a: String,
        b: String,
        scale: f32,
        op: SliceOp,
    },
    Diff {
        file: usize,
        name: String,
        scale: f32,
    },
}

enum Part {
    Down,
    Up,
    Alpha,
    Diff,
}

#[derive(Default)]
struct RawEntry {
    down: Option<String>,
    up: Option<String>,
    alpha: Option<String>,
    diff: Option<String>,
}

struct MetaAlpha {
    default: Option<f32>,
    patterns: HashMap<String, f32>,
    rslora: bool,
}

impl MetaAlpha {
    fn read(file: &File) -> Self {
        let mut out = Self {
            default: None,
            patterns: HashMap::new(),
            rslora: false,
        };
        if let Some(raw) = file.meta("lora_adapter_metadata")
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(raw)
        {
            out.default = val
                .get("transformer.lora_alpha")
                .or_else(|| val.get("lora_alpha"))
                .and_then(serde_json::Value::as_f64)
                .map(|v| v as f32);
            out.rslora = val
                .get("transformer.use_rslora")
                .or_else(|| val.get("use_rslora"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let pats = val
                .get("transformer.alpha_pattern")
                .or_else(|| val.get("alpha_pattern"))
                .and_then(serde_json::Value::as_object);
            if let Some(map) = pats {
                for (k, v) in map {
                    if let Some(a) = v.as_f64() {
                        out.patterns.insert(k.clone(), a as f32);
                    }
                }
            }
        }
        if out.default.is_none()
            && let Some(raw) = file.meta("ss_network_alpha")
            && let Ok(a) = raw.parse::<f32>()
        {
            out.default = Some(a);
        }
        out
    }

    fn alpha_for(&self, stem: &str) -> Option<f32> {
        for (pat, &val) in &self.patterns {
            if stem == pat || stem.ends_with(&format!(".{pat}")) {
                return Some(val);
            }
        }
        self.default
    }
}

/// Strips wrapper prefixes from a LoRA tensor name.
fn strip_prefix(mut name: &str) -> &str {
    loop {
        if let Some(rest) = name.strip_prefix("base_model.model.") {
            name = rest;
        } else if let Some(rest) = name.strip_prefix("transformer.") {
            name = rest;
        } else if let Some(rest) = name.strip_prefix("diffusion_model.") {
            name = rest;
        } else {
            return name;
        }
    }
}

/// Splits a LoRA tensor name into stem and role.
fn parse_suffix(name: &str) -> Result<(&str, Part), Failure> {
    let unsupported = [
        ".dora_scale",
        ".lokr_",
        ".hada_",
        ".lora_B.bias",
        ".lora_up.bias",
        ".diff_b",
    ];
    for bad in unsupported {
        if name.contains(bad) {
            return Err(format!("unsupported LoRA tensor `{name}`").into());
        }
    }
    let pairs = [
        (".lora_A.weight", Part::Down),
        (".lora_B.weight", Part::Up),
        (".lora_down.weight", Part::Down),
        (".lora_up.weight", Part::Up),
        (".lora.down.weight", Part::Down),
        (".lora.up.weight", Part::Up),
        (".alpha", Part::Alpha),
        (".diff", Part::Diff),
    ];
    for (suffix, part) in pairs {
        if let Some(stem) = name.strip_suffix(suffix) {
            return Ok((stem, part));
        }
    }
    Err(format!("unrecognized LoRA tensor key `{name}`").into())
}

/// Normalizes a Kohya `lora_unet_` stem to BFL dots.
fn kohya_stem(stem: &str) -> Option<String> {
    let rest = stem.strip_prefix("lora_unet_")?;
    if let Some(tail) = rest.strip_prefix("double_blocks_") {
        let (idx, field) = tail.split_once('_')?;
        let mapped = match field {
            "img_attn_qkv" => "img_attn.qkv",
            "img_attn_proj" => "img_attn.proj",
            "txt_attn_qkv" => "txt_attn.qkv",
            "txt_attn_proj" => "txt_attn.proj",
            "img_mlp_0" => "img_mlp.0",
            "img_mlp_2" => "img_mlp.2",
            "txt_mlp_0" => "txt_mlp.0",
            "txt_mlp_2" => "txt_mlp.2",
            "img_attn_norm_query_norm" => "img_attn.norm.query_norm",
            "img_attn_norm_key_norm" => "img_attn.norm.key_norm",
            "txt_attn_norm_query_norm" => "txt_attn.norm.query_norm",
            "txt_attn_norm_key_norm" => "txt_attn.norm.key_norm",
            _ => return None,
        };
        return Some(format!("double_blocks.{idx}.{mapped}"));
    }
    if let Some(tail) = rest.strip_prefix("single_blocks_") {
        let (idx, field) = tail.split_once('_')?;
        let mapped = match field {
            "linear1" => "linear1",
            "linear2" => "linear2",
            "norm_query_norm" => "norm.query_norm",
            "norm_key_norm" => "norm.key_norm",
            _ => return None,
        };
        return Some(format!("single_blocks.{idx}.{mapped}"));
    }
    let top = match rest {
        "img_in" => "img_in",
        "txt_in" => "txt_in",
        "time_in_in_layer" => "time_in.in_layer",
        "time_in_out_layer" => "time_in.out_layer",
        "final_layer_linear" => "final_layer.linear",
        "final_layer_adaLN_modulation_1" => "final_layer.adaLN_modulation.1",
        "single_stream_modulation_lin" => "single_stream_modulation.lin",
        "double_stream_modulation_img_lin" => "double_stream_modulation_img.lin",
        "double_stream_modulation_txt_lin" => "double_stream_modulation_txt.lin",
        _ => return None,
    };
    Some(top.into())
}

/// Maps one LoRA stem to canonical Flux2 base weights.
fn flux2_targets(raw: &str) -> Vec<(String, SliceOp)> {
    let owned = kohya_stem(raw);
    let stem = owned.as_deref().unwrap_or(raw);
    if let Some(rest) = stem.strip_prefix("sformer_blocks.") {
        return vec![(format!("transformer_blocks.{rest}.weight"), SliceOp::Full)];
    }
    if let Some(rest) = stem.strip_prefix("double_blocks.")
        && let Some((idx, field)) = rest.split_once('.')
    {
        let p = format!("transformer_blocks.{idx}");
        return match field {
            "img_attn.qkv" => vec![
                (format!("{p}.attn.to_q.weight"), SliceOp::Third(0)),
                (format!("{p}.attn.to_k.weight"), SliceOp::Third(1)),
                (format!("{p}.attn.to_v.weight"), SliceOp::Third(2)),
            ],
            "txt_attn.qkv" => vec![
                (format!("{p}.attn.add_q_proj.weight"), SliceOp::Third(0)),
                (format!("{p}.attn.add_k_proj.weight"), SliceOp::Third(1)),
                (format!("{p}.attn.add_v_proj.weight"), SliceOp::Third(2)),
            ],
            "img_attn.proj" => vec![(format!("{p}.attn.to_out.0.weight"), SliceOp::Full)],
            "txt_attn.proj" => vec![(format!("{p}.attn.to_add_out.weight"), SliceOp::Full)],
            "img_attn.norm.query_norm" => vec![(format!("{p}.attn.norm_q.weight"), SliceOp::Full)],
            "img_attn.norm.key_norm" => vec![(format!("{p}.attn.norm_k.weight"), SliceOp::Full)],
            "txt_attn.norm.query_norm" => {
                vec![(format!("{p}.attn.norm_added_q.weight"), SliceOp::Full)]
            }
            "txt_attn.norm.key_norm" => {
                vec![(format!("{p}.attn.norm_added_k.weight"), SliceOp::Full)]
            }
            "img_mlp.0" => vec![(format!("{p}.ff.linear_in.weight"), SliceOp::Full)],
            "img_mlp.2" => vec![(format!("{p}.ff.linear_out.weight"), SliceOp::Full)],
            "txt_mlp.0" => vec![(format!("{p}.ff_context.linear_in.weight"), SliceOp::Full)],
            "txt_mlp.2" => vec![(format!("{p}.ff_context.linear_out.weight"), SliceOp::Full)],
            _ => vec![(format!("{stem}.weight"), SliceOp::Full)],
        };
    }
    if let Some(rest) = stem.strip_prefix("single_blocks.")
        && let Some((idx, field)) = rest.split_once('.')
    {
        let p = format!("single_transformer_blocks.{idx}.attn");
        return match field {
            "linear1" => vec![(format!("{p}.to_qkv_mlp_proj.weight"), SliceOp::Full)],
            "linear2" => vec![(format!("{p}.to_out.weight"), SliceOp::Full)],
            "norm.query_norm" => vec![(format!("{p}.norm_q.weight"), SliceOp::Full)],
            "norm.key_norm" => vec![(format!("{p}.norm_k.weight"), SliceOp::Full)],
            _ => vec![(format!("{stem}.weight"), SliceOp::Full)],
        };
    }
    let mapped = match stem {
        "img_in" => ("x_embedder.weight", SliceOp::Full),
        "txt_in" => ("context_embedder.weight", SliceOp::Full),
        "time_in.in_layer" => (
            "time_guidance_embed.timestep_embedder.linear_1.weight",
            SliceOp::Full,
        ),
        "time_in.out_layer" => (
            "time_guidance_embed.timestep_embedder.linear_2.weight",
            SliceOp::Full,
        ),
        "double_stream_modulation_img.lin" => {
            ("double_stream_modulation_img.linear.weight", SliceOp::Full)
        }
        "double_stream_modulation_txt.lin" => {
            ("double_stream_modulation_txt.linear.weight", SliceOp::Full)
        }
        "single_stream_modulation.lin" => ("single_stream_modulation.linear.weight", SliceOp::Full),
        "final_layer.linear" => ("proj_out.weight", SliceOp::Full),
        "final_layer.adaLN_modulation.1" => ("norm_out.linear.weight", SliceOp::SwapHalves),
        _ => return vec![(format!("{stem}.weight"), SliceOp::Full)],
    };
    vec![(mapped.0.into(), mapped.1)]
}

/// Reads a scalar float from a LoRA alpha tensor.
fn scalar_float(file: &File, name: &str) -> Result<f32, Failure> {
    if let Ok(v) = file.floats(name) {
        if v.len() == 1 {
            return Ok(v[0]);
        }
        return Err(format!("alpha tensor `{name}` has {} elements", v.len()).into());
    }
    let v = file.i64s(name)?;
    if v.len() == 1 {
        return Ok(v[0] as f32);
    }
    Err(format!("alpha tensor `{name}` has {} elements", v.len()).into())
}

/// Validates shapes and appends one LoRA's terms.
fn register_file(
    file_idx: usize,
    file: &File,
    user_scale: f32,
    base_shapes: &HashMap<String, Vec<usize>>,
    terms: &mut HashMap<String, Vec<Term>>,
) -> Result<usize, Failure> {
    let meta = MetaAlpha::read(file);
    let mut entries: HashMap<String, RawEntry> = HashMap::new();
    for slice in file.slices() {
        let stripped = strip_prefix(&slice.name);
        let (stem, part) = parse_suffix(stripped)?;
        let entry = entries.entry(stem.to_string()).or_default();
        match part {
            Part::Down => entry.down = Some(slice.name),
            Part::Up => entry.up = Some(slice.name),
            Part::Alpha => entry.alpha = Some(slice.name),
            Part::Diff => entry.diff = Some(slice.name),
        }
    }
    let mut added = 0usize;
    for (stem, entry) in entries {
        let targets = flux2_targets(&stem);
        if let Some(diff_name) = entry.diff {
            if targets.len() != 1 || targets[0].1 != SliceOp::Full {
                return Err(format!("unsupported split diff tensor `{diff_name}`").into());
            }
            let target = &targets[0].0;
            let base_shape = base_shapes
                .get(target)
                .ok_or_else(|| format!("LoRA diff `{diff_name}` targets missing `{target}`"))?;
            let diff_shape = file
                .shape(&diff_name)
                .ok_or_else(|| format!("missing shape for `{diff_name}`"))?;
            if diff_shape != base_shape.as_slice() {
                return Err(format!(
                    "LoRA diff `{diff_name}` shape {diff_shape:?} != `{target}` {base_shape:?}"
                )
                .into());
            }
            terms.entry(target.clone()).or_default().push(Term::Diff {
                file: file_idx,
                name: diff_name,
                scale: user_scale,
            });
            added += 1;
            continue;
        }
        let (a_name, b_name) = match (entry.down, entry.up) {
            (Some(a), Some(b)) => (a, b),
            (None, None) => continue,
            _ => return Err(format!("unpaired LoRA tensors for `{stem}`").into()),
        };
        let a_shape = file.shape(&a_name).unwrap_or_default();
        let b_shape = file.shape(&b_name).unwrap_or_default();
        if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] == 0 || a_shape[0] != b_shape[1] {
            return Err(
                format!("invalid LoRA shapes for `{stem}`: A={a_shape:?}, B={b_shape:?}").into(),
            );
        }
        let rank = a_shape[0];
        let in_dim = a_shape[1];
        let b_out = b_shape[0];
        let alpha = match entry.alpha.as_deref() {
            Some(name) => scalar_float(file, name)?,
            None => meta.alpha_for(&stem).unwrap_or(rank as f32),
        };
        let denom = if meta.rslora {
            (rank as f32).sqrt()
        } else {
            rank as f32
        };
        let scale = user_scale * alpha / denom;
        for (target, op) in targets {
            let base_shape = base_shapes
                .get(&target)
                .ok_or_else(|| format!("LoRA `{stem}` targets missing base weight `{target}`"))?;
            if base_shape.len() != 2 || base_shape[1] != in_dim {
                return Err(format!(
                    "LoRA `{stem}` in_dim {in_dim} mismatches `{target}` {base_shape:?}"
                )
                .into());
            }
            let out_dim = base_shape[0];
            let ok = match op {
                SliceOp::Full => b_out == out_dim,
                SliceOp::Third(_) => b_out == out_dim * 3,
                SliceOp::SwapHalves => b_out == out_dim && out_dim.is_multiple_of(2),
            };
            if !ok {
                return Err(format!(
                    "LoRA `{stem}` out_dim {b_out} mismatches `{target}` {base_shape:?}"
                )
                .into());
            }
            terms.entry(target).or_default().push(Term::LowRank {
                file: file_idx,
                a: a_name.clone(),
                b: b_name.clone(),
                scale,
                op,
            });
            added += 1;
        }
    }
    if added == 0 {
        return Err("no matching Flux2 weights in LoRA file".into());
    }
    Ok(added)
}

struct LowRankData {
    a: Vec<f32>,
    b: Vec<f32>,
    rank: usize,
    scale: f32,
    op: SliceOp,
}

enum LoadedTerm {
    LowRank(LowRankData),
    Diff { values: Vec<f32>, scale: f32 },
}

fn load_terms(files: &[File], terms: &[Term]) -> Result<Vec<LoadedTerm>, CpError> {
    let mut out = Vec::with_capacity(terms.len());
    for term in terms {
        match term {
            Term::LowRank {
                file,
                a,
                b,
                scale,
                op,
            } => {
                let f = &files[*file];
                let rank = f.shape(a).and_then(|s| s.first()).copied().unwrap_or(0);
                out.push(LoadedTerm::LowRank(LowRankData {
                    a: f.floats(a)?,
                    b: f.floats(b)?,
                    rank,
                    scale: *scale,
                    op: *op,
                }));
            }
            Term::Diff { file, name, scale } => {
                out.push(LoadedTerm::Diff {
                    values: files[*file].floats(name)?,
                    scale: *scale,
                });
            }
        }
    }
    Ok(out)
}

#[inline]
fn source_row(op: SliceOp, row: usize, out_rows: usize) -> usize {
    match op {
        SliceOp::Full => row,
        SliceOp::Third(part) => part * out_rows + row,
        SliceOp::SwapHalves => {
            let half = out_rows / 2;
            if row < half { row + half } else { row - half }
        }
    }
}

/// Accumulates one low-rank term into up to four rows.
fn add_lowrank(
    tile: &mut [f32],
    rows: usize,
    in_cols: usize,
    row_base: usize,
    out_rows: usize,
    lr: &LowRankData,
) {
    let (a, b, rank, scale, op) = (&lr.a, &lr.b, lr.rank, lr.scale, lr.op);
    if rows == 4 {
        let [b0, b1, b2, b3] = [
            source_row(op, row_base, out_rows) * rank,
            source_row(op, row_base + 1, out_rows) * rank,
            source_row(op, row_base + 2, out_rows) * rank,
            source_row(op, row_base + 3, out_rows) * rank,
        ];
        let (r01, r23) = tile.split_at_mut(2 * in_cols);
        let (r0, r1) = r01.split_at_mut(in_cols);
        let (r2, r3) = r23.split_at_mut(in_cols);
        for k in 0..rank {
            let [s0, s1, s2, s3] = [
                b[b0 + k] * scale,
                b[b1 + k] * scale,
                b[b2 + k] * scale,
                b[b3 + k] * scale,
            ];
            let a_row = &a[k * in_cols..(k + 1) * in_cols];
            for c in 0..in_cols {
                let av = a_row[c];
                r0[c] += s0 * av;
                r1[c] += s1 * av;
                r2[c] += s2 * av;
                r3[c] += s3 * av;
            }
        }
        return;
    }
    for i in 0..rows {
        let dst = &mut tile[i * in_cols..(i + 1) * in_cols];
        let b_off = source_row(op, row_base + i, out_rows) * rank;
        for k in 0..rank {
            let s = b[b_off + k] * scale;
            let a_row = &a[k * in_cols..(k + 1) * in_cols];
            for c in 0..in_cols {
                dst[c] += s * a_row[c];
            }
        }
    }
}

/// Applies all terms to a contiguous strip of rows.
fn apply_strip(
    tile: &mut [f32],
    rows: usize,
    in_cols: usize,
    row_base: usize,
    out_rows: usize,
    terms: &[LoadedTerm],
) {
    for term in terms {
        match term {
            LoadedTerm::LowRank(lr) => add_lowrank(tile, rows, in_cols, row_base, out_rows, lr),
            LoadedTerm::Diff { values, scale } => {
                let start = row_base * in_cols;
                let src = &values[start..start + rows * in_cols];
                for (dst, &v) in tile[..rows * in_cols].iter_mut().zip(src) {
                    *dst += *scale * v;
                }
            }
        }
    }
}

/// Merges terms into an f32 weight matrix in parallel.
fn merge_floats(w: &mut [f32], shape: &[usize], terms: &[LoadedTerm]) {
    if shape.len() != 2 {
        for term in terms {
            if let LoadedTerm::Diff { values, scale } = term {
                for (dst, &v) in w.iter_mut().zip(values) {
                    *dst += *scale * v;
                }
            }
        }
        return;
    }
    let (out_rows, in_cols) = (shape[0], shape[1]);
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(out_rows.div_ceil(16).max(1));
    let rows_per = out_rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk_idx, dst_chunk) in w.chunks_mut(rows_per * in_cols).enumerate() {
            let start_row = chunk_idx * rows_per;
            scope.spawn(move || {
                let chunk_rows = dst_chunk.len() / in_cols;
                let mut r = 0;
                while r < chunk_rows {
                    let take = (chunk_rows - r).min(4);
                    let slice = &mut dst_chunk[r * in_cols..(r + take) * in_cols];
                    apply_strip(slice, take, in_cols, start_row + r, out_rows, terms);
                    r += take;
                }
            });
        }
    });
}

#[inline]
fn widen_half(bytes: &[u8], dst: &mut [f32], bf16: bool) {
    let pairs = bytes.as_chunks::<2>().0;
    if bf16 {
        for (o, b) in dst.iter_mut().zip(pairs) {
            *o = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
        }
    } else {
        for (o, b) in dst.iter_mut().zip(pairs) {
            *o = f32::from(F16(u16::from_le_bytes(*b)));
        }
    }
}

#[inline]
fn narrow_half(src: &[f32], bytes: &mut [u8], bf16: bool) {
    let pairs = bytes.as_chunks_mut::<2>().0;
    if bf16 {
        for (b, &v) in pairs.iter_mut().zip(src) {
            *b = Bf16::from(v).0.to_le_bytes();
        }
    } else {
        for (b, &v) in pairs.iter_mut().zip(src) {
            *b = F16::from(v).0.to_le_bytes();
        }
    }
}

/// Merges terms into packed BF16 or F16 weight bytes.
fn merge_packed(raw: &mut [u8], shape: &[usize], terms: &[LoadedTerm], bf16: bool) {
    if shape.len() != 2 {
        let mut buf = vec![0.0f32; raw.len() / 2];
        widen_half(raw, &mut buf, bf16);
        merge_floats(&mut buf, shape, terms);
        narrow_half(&buf, raw, bf16);
        return;
    }
    let (out_rows, in_cols) = (shape[0], shape[1]);
    let row_bytes = in_cols * 2;
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(out_rows.div_ceil(16).max(1));
    let rows_per = out_rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk_idx, dst_chunk) in raw.chunks_mut(rows_per * row_bytes).enumerate() {
            let start_row = chunk_idx * rows_per;
            scope.spawn(move || {
                let chunk_rows = dst_chunk.len() / row_bytes;
                let mut tile = vec![0.0f32; 4 * in_cols];
                let mut r = 0;
                while r < chunk_rows {
                    let take = (chunk_rows - r).min(4);
                    let span = &mut dst_chunk[r * row_bytes..(r + take) * row_bytes];
                    let buf = &mut tile[..take * in_cols];
                    widen_half(span, buf, bf16);
                    apply_strip(buf, take, in_cols, start_row + r, out_rows, terms);
                    narrow_half(buf, span, bf16);
                    r += take;
                }
            });
        }
    });
}

/// Checkpoint wrapper that merges Flux2 LoRAs on read.
pub struct LoraOffer {
    base: Box<dyn Offer>,
    files: Vec<File>,
    terms: HashMap<String, Vec<Term>>,
    slices: HashMap<String, Slice>,
}

impl LoraOffer {
    /// Wraps `base` with one or more Flux2 LoRA adapters.
    pub fn open(base: Box<dyn Offer>, specs: &[LoraSpec]) -> Result<Self, Failure> {
        let base_slices = base.slices();
        let mut base_shapes = HashMap::with_capacity(base_slices.len());
        let mut slices = HashMap::with_capacity(base_slices.len());
        for s in base_slices {
            base_shapes.insert(s.name.clone(), s.shape.clone());
            slices.insert(s.name.clone(), s);
        }
        let mut files = Vec::with_capacity(specs.len());
        let mut terms: HashMap<String, Vec<Term>> = HashMap::new();
        for spec in specs {
            let path = spec.resolve()?;
            let file = File::open(&path)?;
            let idx = files.len();
            register_file(idx, &file, spec.scale, &base_shapes, &mut terms)?;
            files.push(file);
        }
        Ok(Self {
            base,
            files,
            terms,
            slices,
        })
    }
}

impl Offer for LoraOffer {
    fn slices(&self) -> Vec<Slice> {
        self.base.slices()
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.base.mixed_widths(name)
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        let mut w = self.base.floats(name)?;
        if let Some(terms) = self.terms.get(name) {
            let loaded = load_terms(&self.files, terms)?;
            let shape = &self.slices[name].shape;
            merge_floats(&mut w, shape, &loaded);
        }
        Ok(w)
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, CpError> {
        let mut raw = self.base.packed(name)?;
        if let Some(terms) = self.terms.get(name) {
            let slice = &self.slices[name];
            let bf16 = match slice.stored {
                k if k == Stored::BF16 => true,
                k if k == Stored::F16 => false,
                other => {
                    return Err(CpError::DType(format!(
                        "LoRA merge requires F32/BF16/F16, not {}",
                        other.name()
                    )));
                }
            };
            let loaded = load_terms(&self.files, terms)?;
            merge_packed(&mut raw, &slice.shape, &loaded, bf16);
        }
        Ok(raw)
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, CpError> {
        self.base.i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if self.terms.contains_key(name) {
            return None;
        }
        self.base.filed(name)
    }

    fn packed_rows(&self, name: &str, (first, count): (usize, usize)) -> Result<Vec<u8>, CpError> {
        if !self.terms.contains_key(name) {
            return self.base.packed_rows(name, (first, count));
        }
        let all = self.packed(name)?;
        let rows = self.slices[name].shape.first().copied().unwrap_or(0);
        if rows == 0 {
            return Ok(Vec::new());
        }
        let stride = all.len() / rows;
        Ok(all[first * stride..(first + count) * stride].to_vec())
    }

    fn origin(&self) -> Option<String> {
        self.base.origin()
    }

    fn notes(&self) -> Vec<String> {
        self.base.notes()
    }
}
