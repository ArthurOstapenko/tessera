//! Subsampling packing, RelPos attention helpers, and LID prompt lookup.

use super::EncoderConfig;
use std::collections::BTreeMap;

const MASK_NEG: f32 = -1e9;

/// Packed inputs for one `subsampling_program` launch.
#[derive(Clone, Debug)]
pub struct SubInputs {
    pub x0: Vec<f32>,
    pub p0_in: usize,
    pub ids0: Vec<u32>,
    pub mask1: Vec<f32>,
    pub n1: usize,
    pub pad1: Vec<f32>,
    pub pad1_rows: usize,
    pub ids1: Vec<u32>,
    pub mask2: Vec<f32>,
    pub n2: usize,
    pub pad2: Vec<f32>,
    pub pad2_rows: usize,
    pub ids2: Vec<u32>,
    pub mask3: Vec<f32>,
    pub frames: usize,
    pub c1_ids: Vec<u32>,
    pub c2_ids: Vec<u32>,
    pub valid_frames: usize,
    pub next_mel_cache: Vec<f32>,
}

fn conv_out_len(len: usize, left: usize, right: usize, k: usize, s: usize) -> usize {
    (len + left + right - k) / s + 1
}

/// Builds 3x3 stride-2 gather indices into `[sentinel; left_pad; current]`.
fn conv2d_ids(
    [t_in, f_in]: [usize; 2],
    [t_out, f_out]: [usize; 2],
    [t_left, t_zeros]: [usize; 2],
    f_left: usize,
    stride: usize,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(t_out * f_out * 9);
    for ot in 0..t_out {
        for of in 0..f_out {
            for kt in 0..3isize {
                let pt = (ot * stride) as isize + kt;
                let it = pt - t_zeros as isize;
                for kf in 0..3isize {
                    let inf = (of * stride) as isize + kf - f_left as isize;
                    let valid_t = it >= 0 && (it as usize) < (t_left + t_in);
                    let valid_f = inf >= 0 && (inf as usize) < f_in;
                    let id = if valid_t && valid_f {
                        (1 + (it as usize) * f_in + (inf as usize)) as u32
                    } else {
                        0
                    };
                    ids.push(id);
                }
            }
        }
    }
    ids
}

fn frame_mask(t_out: usize, valid_t: usize, f_out: usize) -> Vec<f32> {
    let mut mask = vec![0.0f32; t_out * f_out];
    let keep = valid_t.min(t_out);
    mask[..keep * f_out].fill(1.0);
    mask
}

fn tail_ids(total: usize, count: usize) -> Vec<u32> {
    let start = total.saturating_sub(count);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push((start + i) as u32);
    }
    out
}

/// Packs a full-utterance mel spectrogram for offline subsampling.
pub fn pack_offline(
    c: &EncoderConfig,
    mel: &[f32],
    total_mel: usize,
    valid_mel: usize,
) -> SubInputs {
    let (k, s) = (c.subsampling_kernel as usize, c.subsampling_stride as usize);
    let (left, right) = (k - 1, s - 1);
    let f0 = c.mel_bins as usize;
    let [f1, f2, f3] = c.sub_freq_dims().map(|v| v as usize);
    let ch = c.subsampling_channels as usize;

    let t1 = conv_out_len(total_mel, left, right, k, s);
    let t2 = conv_out_len(t1, left, right, k, s);
    let t3 = conv_out_len(t2, left, right, k, s);
    let v1 = conv_out_len(valid_mel, left, right, k, s);
    let v2 = conv_out_len(v1, left, right, k, s);
    let v3 = conv_out_len(v2, left, right, k, s);

    let p0_in = 1 + total_mel * f0;
    let mut x0 = Vec::with_capacity(p0_in);
    x0.push(0.0);
    x0.extend_from_slice(&mel[..total_mel * f0]);

    let ids0 = conv2d_ids([total_mel, f0], [t1, f1], [0, left], left, s);
    let ids1 = conv2d_ids([t1, f1], [t2, f2], [0, left], left, s);
    let ids2 = conv2d_ids([t2, f2], [t3, f3], [0, left], left, s);

    SubInputs {
        x0,
        p0_in,
        ids0,
        mask1: frame_mask(t1, v1, f1),
        n1: t1 * f1,
        pad1: vec![0.0; ch],
        pad1_rows: 1,
        ids1,
        mask2: frame_mask(t2, v2, f2),
        n2: t2 * f2,
        pad2: vec![0.0; ch],
        pad2_rows: 1,
        ids2,
        mask3: frame_mask(t3, v3, f3),
        frames: t3,
        c1_ids: tail_ids(t1 * f1, f1),
        c2_ids: tail_ids(t2 * f2, f2),
        valid_frames: v3,
        next_mel_cache: Vec::new(),
    }
}

/// Packs one cache-aware streaming mel chunk with causal Conv2d caches.
pub fn pack_stream(
    c: &EncoderConfig,
    mel: &[f32],
    t_mel: usize,
    is_first: bool,
    mel_cache: &[f32],
    cache1: &[f32],
    cache2: &[f32],
) -> SubInputs {
    let (k, s) = (c.subsampling_kernel as usize, c.subsampling_stride as usize);
    let f_left = k - 1;
    let t_cache = k - s;
    let t_zeros = if is_first { k - 1 - t_cache } else { 0 };
    let t_left_total = t_cache + t_zeros;
    let f0 = c.mel_bins as usize;
    let [f1, f2, f3] = c.sub_freq_dims().map(|v| v as usize);
    let ch = c.subsampling_channels as usize;

    let t1 = conv_out_len(t_mel, t_left_total, 0, k, s);
    let t2 = conv_out_len(t1, t_left_total, 0, k, s);
    let t3 = conv_out_len(t2, t_left_total, 0, k, s);

    let p0_in = 1 + (t_cache + t_mel) * f0;
    let mut x0 = Vec::with_capacity(p0_in);
    x0.push(0.0);
    if is_first {
        x0.resize(1 + t_cache * f0, 0.0);
    } else {
        x0.extend_from_slice(&mel_cache[..t_cache * f0]);
    }
    x0.extend_from_slice(&mel[..t_mel * f0]);

    let next_mel_cache = if t_mel >= t_cache {
        mel[(t_mel - t_cache) * f0..t_mel * f0].to_vec()
    } else {
        let mut next = vec![0.0; t_cache * f0];
        let keep = t_cache - t_mel;
        if !is_first {
            next[..keep * f0].copy_from_slice(&mel_cache[t_mel * f0..t_cache * f0]);
        }
        next[keep * f0..].copy_from_slice(&mel[..t_mel * f0]);
        next
    };

    let pad1_rows = 1 + t_cache * f1;
    let mut pad1 = vec![0.0; pad1_rows * ch];
    if !is_first {
        pad1[ch..].copy_from_slice(&cache1[..t_cache * f1 * ch]);
    }
    let pad2_rows = 1 + t_cache * f2;
    let mut pad2 = vec![0.0; pad2_rows * ch];
    if !is_first {
        pad2[ch..].copy_from_slice(&cache2[..t_cache * f2 * ch]);
    }

    let ids0 = conv2d_ids([t_mel, f0], [t1, f1], [t_cache, t_zeros], f_left, s);
    let ids1 = conv2d_ids([t1, f1], [t2, f2], [t_cache, t_zeros], f_left, s);
    let ids2 = conv2d_ids([t2, f2], [t3, f3], [t_cache, t_zeros], f_left, s);

    SubInputs {
        x0,
        p0_in,
        ids0,
        mask1: vec![1.0; t1 * f1],
        n1: t1 * f1,
        pad1,
        pad1_rows,
        ids1,
        mask2: vec![1.0; t2 * f2],
        n2: t2 * f2,
        pad2,
        pad2_rows,
        ids2,
        mask3: vec![1.0; t3 * f3],
        frames: t3,
        c1_ids: tail_ids(t1 * f1, t_cache * f1),
        c2_ids: tail_ids(t2 * f2, t_cache * f2),
        valid_frames: t3,
        next_mel_cache,
    }
}

/// Sinusoidal relative positional encodings `[q_len + k_len - 1, hidden]`.
pub fn rel_pos_embed(q_len: usize, k_len: usize, hidden: usize) -> Vec<f32> {
    let rows = q_len + k_len - 1;
    let half = hidden / 2;
    let mut inv = Vec::with_capacity(half);
    for j in 0..half {
        let exp = -((2 * j) as f64) / (hidden as f64) * 10_000.0f64.ln();
        inv.push(exp.exp());
    }
    let mut out = vec![0.0f32; rows * hidden];
    for r in 0..rows {
        let pos = (k_len as isize - 1 - r as isize) as f64;
        let dst = &mut out[r * hidden..(r + 1) * hidden];
        for j in 0..half {
            let (s, c) = (pos * inv[j]).sin_cos();
            dst[2 * j] = s as f32;
            dst[2 * j + 1] = c as f32;
        }
    }
    out
}

/// Relative-shift `Take` indices `[heads, q_len, k_len]`.
pub fn rel_shift_ids(heads: usize, q_len: usize, k_len: usize) -> Vec<u32> {
    let per_head = q_len * k_len;
    let mut one = Vec::with_capacity(per_head);
    for q in 0..q_len {
        let base = q_len - 1 - q;
        for k in 0..k_len {
            one.push((base + k) as u32);
        }
    }
    let mut out = Vec::with_capacity(heads * per_head);
    for _ in 0..heads {
        out.extend_from_slice(&one);
    }
    out
}

/// Offline `chunked_limited` additive mask `[1, frames, 1 + frames]`.
pub fn offline_mask(frames: usize, valid: usize, left_ctx: usize, lookahead: usize) -> Vec<f32> {
    let k_len = 1 + frames;
    let chunk = lookahead + 1;
    let left_chunks = left_ctx / chunk;
    let mut out = vec![MASK_NEG; frames * k_len];
    for q in 0..frames {
        let q_chunk = q / chunk;
        for k in 0..valid.min(frames) {
            let k_chunk = k / chunk;
            if q_chunk >= k_chunk && (q_chunk - k_chunk) <= left_chunks {
                out[q * k_len + 1 + k] = 0.0;
            }
        }
    }
    out
}

/// Streaming additive mask `[1, q_len, cache_cap + q_len]`.
pub fn stream_mask(q_len: usize, cache_cap: usize, valid_cache: usize) -> Vec<f32> {
    let k_len = cache_cap + q_len;
    let start = cache_cap.saturating_sub(valid_cache);
    let mut out = vec![MASK_NEG; q_len * k_len];
    for q in 0..q_len {
        out[q * k_len + start..(q + 1) * k_len].fill(0.0);
    }
    out
}

/// One-hot prompt vector `[1, num_prompts]`.
pub fn prompt_one_hot(prompt_id: usize, num_prompts: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; num_prompts];
    if prompt_id < num_prompts {
        out[prompt_id] = 1.0;
    }
    out
}

/// Language-ID prompt dictionary parsed from `processor_config.json`.
#[derive(Clone, Debug)]
pub struct PromptDict {
    entries: BTreeMap<String, usize>,
    lower: BTreeMap<String, usize>,
    default_id: usize,
    default_name: String,
}

impl PromptDict {
    /// Parses `prompt_dictionary` from `processor_config.json`, or falls back.
    pub fn from_json(text: Option<&str>, default_id: usize) -> Result<Self, String> {
        let mut entries = BTreeMap::new();
        if let Some(raw) = text {
            let v: serde_json::Value =
                serde_json::from_str(raw).map_err(|e| format!("parse processor_config: {e}"))?;
            if let Some(obj) = v.get("prompt_dictionary").and_then(|d| d.as_object()) {
                for (k, val) in obj {
                    let id = val
                        .as_u64()
                        .ok_or_else(|| format!("prompt_dictionary[{k}] must be an integer"))?;
                    entries.insert(k.clone(), id as usize);
                }
            }
        }
        if entries.is_empty() {
            entries.insert("en".into(), 0);
            entries.insert("en-US".into(), 0);
            entries.insert("auto".into(), default_id);
        }
        let mut lower = BTreeMap::new();
        let mut default_name = "auto".to_string();
        for (k, &id) in &entries {
            lower.insert(k.to_ascii_lowercase(), id);
            if id == default_id && k == "auto" {
                default_name = k.clone();
            }
        }
        Ok(Self {
            entries,
            lower,
            default_id,
            default_name,
        })
    }

    /// Resolves an optional language code into a prompt index.
    pub fn resolve(&self, lang: Option<&str>) -> Result<usize, String> {
        let Some(raw) = lang.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(self.default_id);
        };
        if let Some(&id) = self.entries.get(raw) {
            return Ok(id);
        }
        let code = raw.to_ascii_lowercase();
        if let Some(&id) = self.lower.get(&code) {
            return Ok(id);
        }
        if code.contains('-') {
            return Err(format!("unsupported language `{raw}`"));
        }
        // A bare code takes its own region or agreeing regions.
        if let Some(&id) = self.lower.get(&format!("{code}-{code}")) {
            return Ok(id);
        }
        let at = format!("{code}-");
        let regions: Vec<_> = self
            .entries
            .iter()
            .filter(|(k, _)| k.to_ascii_lowercase().starts_with(&at))
            .collect();
        match regions.as_slice() {
            [] => Err(format!("unsupported language `{raw}`")),
            [(_, id), rest @ ..] if rest.iter().all(|(_, r)| r == id) => Ok(**id),
            many => {
                let keys: Vec<_> = many.iter().map(|(k, _)| k.as_str()).collect();
                Err(format!(
                    "language `{raw}` has several regions: use one of {}",
                    keys.join(", ")
                ))
            }
        }
    }

    /// Default prompt name (usually `"auto"`).
    pub fn default_name(&self) -> &str {
        &self.default_name
    }

    /// Sorted list of supported language keys.
    pub fn languages(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }
}

/// Computes the longest valid prefix without trailing UTF-8 replacement chars.
pub fn stable_prefix_len(text: &str, committed: usize) -> usize {
    if text.len() <= committed {
        return committed;
    }
    let mut end = text.len();
    while end > committed && text[..end].ends_with('\u{FFFD}') {
        end -= '\u{FFFD}'.len_utf8();
    }
    end
}
