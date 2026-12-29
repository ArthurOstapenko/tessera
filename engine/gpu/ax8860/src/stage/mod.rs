//! Two-stage head binding, output decoding, and bounded PLE cache.

use std::collections::HashMap;
use std::path::PathBuf;

use crate::selector::f16_lut;
use tessera_gpukit::ax8860::IoSpec;

/// Canonical 15-input order for `ver_head_2stage`.
pub(crate) const VER_HEAD_INPUTS: [&str; 15] = [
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
];

/// First screening bank slot in `ver_head_2stage`.
const VER_SCREEN_START: usize = 9;

/// Leading dynamic runtime inputs in `dfl_step_fused`.
pub(crate) const DFL_RUNTIME_INPUTS: usize = 9;

/// Raw Q8_0 PLE row width in bytes.
pub(crate) const PLE_ROW_BYTES: usize = 136;

/// Decoded BF16 PLE row width in bytes.
pub(crate) const PLE_BF16_BYTES: usize = 256;

/// Default bounded PLE cache capacity (~68 MB).
pub(crate) const DEFAULT_PLE_CACHE: usize = 262_144;

/// File offset and byte size for a weight bank tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BankMeta {
    pub(crate) path: PathBuf,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
}

/// Binding plan for one `ver_head_2stage` input slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HeadSlot {
    LoopOut,
    Shared(u64),
    Scratch(usize),
    Bank {
        name: String,
        meta: BankMeta,
        alloc_bytes: usize,
    },
}

/// Binding plan for one `dfl_step_fused` input slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DflSlot {
    Runtime(usize),
    Shared(u64),
    Bank {
        name: String,
        meta: BankMeta,
        alloc_bytes: usize,
    },
}

/// Decoded output layout of a verify or decode head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeadOutput {
    TokenIds { count: usize, width: usize },
    LogitsBf16 { rows: usize, vocab: usize },
    LogitsF32 { rows: usize, vocab: usize },
}

enum FoundBank {
    Shared(u64),
    Bank(BankMeta),
    Mismatch(String),
    Missing,
}

fn find_bank(
    key: &str,
    want_bytes: u64,
    exact: bool,
    primary: &HashMap<String, BankMeta>,
    secondary: Option<&HashMap<String, BankMeta>>,
    shared: &HashMap<String, (u64, usize)>,
    fallback: &HashMap<String, BankMeta>,
) -> FoundBank {
    let check_meta = |meta: &BankMeta| -> FoundBank {
        let ok = if exact {
            meta.bytes > 0 && meta.bytes == want_bytes
        } else {
            meta.bytes > 0 && (want_bytes == 0 || meta.bytes <= want_bytes)
        };
        if ok {
            FoundBank::Bank(meta.clone())
        } else {
            FoundBank::Mismatch(format!("{key} (bank {} != model {want_bytes})", meta.bytes))
        }
    };
    if let Some(meta) = primary.get(key) {
        return check_meta(meta);
    }
    if let Some(sec) = secondary
        && let Some(meta) = sec.get(key)
    {
        return check_meta(meta);
    }
    if let Some(&(ptr, sz)) = shared.get(key) {
        let want = want_bytes as usize;
        let ok = if exact {
            sz > 0 && sz == want
        } else {
            sz > 0 && sz >= want
        };
        if ok {
            return FoundBank::Shared(ptr);
        }
        return FoundBank::Mismatch(format!("{key} (shared {sz} != model {want_bytes})"));
    }
    if let Some(meta) = fallback.get(key) {
        return check_meta(meta);
    }
    FoundBank::Missing
}

/// Plans all 15 `ver_head_2stage` input slots without zero-filling banks.
pub(crate) fn plan_ver_head(
    specs: &[IoSpec],
    shared: &HashMap<String, (u64, usize)>,
    pack: &HashMap<String, BankMeta>,
    banks: &HashMap<String, BankMeta>,
    loop_out_sz: usize,
) -> Result<Vec<HeadSlot>, String> {
    if specs.len() != VER_HEAD_INPUTS.len() {
        return Err(format!(
            "ver_head_2stage expects {} inputs, got {}",
            VER_HEAD_INPUTS.len(),
            specs.len()
        ));
    }
    let mut plan = Vec::with_capacity(specs.len());
    let mut missing = Vec::new();
    let mut mismatches = Vec::new();

    for (i, spec) in specs.iter().enumerate() {
        let alloc_bytes = spec.bytes.max(64) as usize;
        if i == 0 {
            if (spec.bytes as usize) > loop_out_sz {
                return Err(format!(
                    "ver_head_2stage input[00] res_in needs {} bytes, loop_out has {loop_out_sz}",
                    spec.bytes
                ));
            }
            plan.push(HeadSlot::LoopOut);
            continue;
        }
        let key = if !spec.name.is_empty() {
            spec.name.as_str()
        } else {
            VER_HEAD_INPUTS[i]
        };
        if i == 1 {
            if let Some(&(ptr, sz)) = shared.get(key)
                && sz >= spec.bytes as usize
            {
                plan.push(HeadSlot::Shared(ptr));
            } else {
                plan.push(HeadSlot::Scratch(alloc_bytes));
            }
            continue;
        }
        let exact = i >= VER_SCREEN_START;
        match find_bank(key, spec.bytes, exact, pack, None, shared, banks) {
            FoundBank::Shared(ptr) => plan.push(HeadSlot::Shared(ptr)),
            FoundBank::Bank(meta) => plan.push(HeadSlot::Bank {
                name: key.to_string(),
                meta,
                alloc_bytes,
            }),
            FoundBank::Mismatch(msg) => mismatches.push(msg),
            FoundBank::Missing => missing.push(key.to_string()),
        }
    }

    if !missing.is_empty() || !mismatches.is_empty() {
        let mut parts = Vec::new();
        if !missing.is_empty() {
            parts.push(format!("missing: {}", missing.join(", ")));
        }
        if !mismatches.is_empty() {
            parts.push(format!("size mismatch: {}", mismatches.join(", ")));
        }
        return Err(format!(
            "ver_head_2stage bank binding failed ({}); provide banks via qwen4exp-banks.json or --ver-head-pack",
            parts.join(" | ")
        ));
    }
    Ok(plan)
}

/// Plans `dfl_step_fused` input slots and rejects missing weight banks.
pub(crate) fn plan_dfl_inputs(
    specs: &[IoSpec],
    runtime_count: usize,
    dfl_pack: &HashMap<String, BankMeta>,
    ver_pack: &HashMap<String, BankMeta>,
    shared: &HashMap<String, (u64, usize)>,
    banks: &HashMap<String, BankMeta>,
) -> Result<Vec<DflSlot>, String> {
    let mut plan = Vec::with_capacity(specs.len());
    let mut missing = Vec::new();
    let mut mismatches = Vec::new();

    for (i, spec) in specs.iter().enumerate() {
        let alloc_bytes = spec.bytes.max(64) as usize;
        if i < runtime_count {
            plan.push(DflSlot::Runtime(alloc_bytes));
            continue;
        }
        if spec.name.is_empty() {
            missing.push(format!("input[{i:02}] (unnamed)"));
            continue;
        }
        match find_bank(
            &spec.name,
            spec.bytes,
            true,
            dfl_pack,
            Some(ver_pack),
            shared,
            banks,
        ) {
            FoundBank::Shared(ptr) => plan.push(DflSlot::Shared(ptr)),
            FoundBank::Bank(meta) => plan.push(DflSlot::Bank {
                name: spec.name.clone(),
                meta,
                alloc_bytes,
            }),
            FoundBank::Mismatch(msg) => mismatches.push(msg),
            FoundBank::Missing => missing.push(spec.name.clone()),
        }
    }

    if !missing.is_empty() || !mismatches.is_empty() {
        let mut parts = Vec::new();
        if !missing.is_empty() {
            parts.push(format!("missing: {}", missing.join(", ")));
        }
        if !mismatches.is_empty() {
            parts.push(format!("size mismatch: {}", mismatches.join(", ")));
        }
        return Err(format!(
            "dfl_model bank binding failed ({})",
            parts.join(" | ")
        ));
    }
    Ok(plan)
}

/// Classifies head output[0] as direct token IDs or logits.
pub(crate) fn classify_head(
    spec: &IoSpec,
    dflash: bool,
    vocab: usize,
) -> Result<HeadOutput, String> {
    if vocab == 0 {
        return Err("head output vocab must be positive".to_string());
    }
    let raw_bytes = spec.bytes as usize;
    let max_rows = if dflash { 8usize } else { 1usize };
    let elems: Option<usize> = if !spec.shape.is_empty() && spec.shape.iter().all(|&d| d > 0) {
        spec.shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
    } else {
        None
    };

    if let Some(n) = elems {
        if n <= max_rows && raw_bytes == n * 4 {
            return Ok(HeadOutput::TokenIds { count: n, width: 4 });
        }
        if n <= max_rows && raw_bytes == n * 8 {
            return Ok(HeadOutput::TokenIds { count: n, width: 8 });
        }
        if n.is_multiple_of(vocab) {
            let rows = (n / vocab).clamp(1, max_rows);
            if raw_bytes == n * 2 {
                return Ok(HeadOutput::LogitsBf16 { rows, vocab });
            }
            if raw_bytes == n * 4 {
                return Ok(HeadOutput::LogitsF32 { rows, vocab });
            }
        }
    }

    if raw_bytes >= 4 && raw_bytes <= max_rows * 4 && raw_bytes.is_multiple_of(4) {
        return Ok(HeadOutput::TokenIds {
            count: raw_bytes / 4,
            width: 4,
        });
    }
    if dflash && raw_bytes == max_rows * vocab * 2 {
        return Ok(HeadOutput::LogitsBf16 {
            rows: max_rows,
            vocab,
        });
    }
    if raw_bytes >= vocab * 4 {
        let rows = (raw_bytes / (vocab * 4)).clamp(1, max_rows);
        return Ok(HeadOutput::LogitsF32 { rows, vocab });
    }
    if raw_bytes >= vocab * 2 {
        let rows = (raw_bytes / (vocab * 2)).clamp(1, max_rows);
        return Ok(HeadOutput::LogitsBf16 { rows, vocab });
    }
    Err(format!(
        "unsupported head output layout: bytes={raw_bytes} shape={:?} vocab={vocab}",
        spec.shape
    ))
}

/// Byte span to invalidate and read for a head output.
pub(crate) fn head_read_bytes(kind: HeadOutput) -> usize {
    match kind {
        HeadOutput::TokenIds { count, width } => count * width,
        HeadOutput::LogitsBf16 { rows, vocab } => rows * vocab * 2,
        HeadOutput::LogitsF32 { rows, vocab } => rows * vocab * 4,
    }
}

/// Decodes direct token IDs or runs argmax over logits.
pub(crate) fn decode_head(kind: HeadOutput, raw: &[u8]) -> Result<Vec<i32>, String> {
    let need = head_read_bytes(kind);
    if raw.len() < need {
        return Err(format!(
            "head output buffer too small: got {}, need {need}",
            raw.len()
        ));
    }
    match kind {
        HeadOutput::TokenIds { count, width: 4 } => {
            let mut ids = Vec::with_capacity(count);
            for chunk in raw[..need].as_chunks::<4>().0 {
                ids.push(i32::from_le_bytes(*chunk));
            }
            Ok(ids)
        }
        HeadOutput::TokenIds { count, width: 8 } => {
            let mut ids = Vec::with_capacity(count);
            for chunk in raw[..need].as_chunks::<8>().0 {
                ids.push(i64::from_le_bytes(*chunk) as i32);
            }
            Ok(ids)
        }
        HeadOutput::TokenIds { width, .. } => Err(format!("unsupported token ID width: {width}")),
        HeadOutput::LogitsBf16 { rows, vocab } => {
            let row_bytes = vocab * 2;
            let mut ids = Vec::with_capacity(rows);
            for r in 0..rows {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = 0i32;
                for (idx, chunk) in row.as_chunks::<2>().0.iter().enumerate() {
                    let v = f32::from_bits(u32::from(u16::from_le_bytes(*chunk)) << 16);
                    if v.is_finite() && v > best_v {
                        best_v = v;
                        best_i = idx as i32;
                    }
                }
                ids.push(best_i);
            }
            Ok(ids)
        }
        HeadOutput::LogitsF32 { rows, vocab } => {
            let row_bytes = vocab * 4;
            let mut ids = Vec::with_capacity(rows);
            for r in 0..rows {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = 0i32;
                for (idx, chunk) in row.as_chunks::<4>().0.iter().enumerate() {
                    let v = f32::from_le_bytes(*chunk);
                    if v.is_finite() && v > best_v {
                        best_v = v;
                        best_i = idx as i32;
                    }
                }
                ids.push(best_i);
            }
            Ok(ids)
        }
    }
}

/// Converts `f32` to round-to-nearest-even BF16 bytes.
#[cfg(any(test, not(target_arch = "aarch64")))]
pub(crate) fn f32_to_bf16(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let bf16 = (bits.wrapping_add(0x7fff + lsb) >> 16) as u16;
    bf16.to_le_bytes()
}

/// Decodes one 136-byte Q8_0 PLE row into 256 BF16 bytes.
#[inline]
pub(crate) fn decode_ple(raw: &[u8; PLE_ROW_BYTES], out: &mut [u8; PLE_BF16_BYTES]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { decode_ple_neon(raw, out) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let lut = f16_lut();
        let mut cursor = 0usize;
        for block in 0..4usize {
            let base = block * 34;
            let scale = lut[u16::from_le_bytes([raw[base], raw[base + 1]]) as usize];
            for &qb in &raw[base + 2..base + 34] {
                let v = f32::from(qb as i8) * scale;
                let bytes = f32_to_bf16(v);
                out[cursor] = bytes[0];
                out[cursor + 1] = bytes[1];
                cursor += 2;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn decode_ple_neon(raw: &[u8; PLE_ROW_BYTES], out: &mut [u8; PLE_BF16_BYTES]) {
    use std::arch::aarch64::*;
    let lut = f16_lut();
    let v_bias = vdupq_n_u32(0x7fff);
    let v_one = vdupq_n_u32(1);
    let out_u16 = out.as_mut_ptr() as *mut u16;
    let raw_ptr = raw.as_ptr();
    for block in 0..4usize {
        let base = block * 34;
        let bits = u16::from_le_bytes([raw[base], raw[base + 1]]);
        let v_scale = vdupq_n_f32(lut[bits as usize]);
        for half in 0..2usize {
            let q16 = unsafe { vld1q_s8(raw_ptr.add(base + 2 + half * 16) as *const i8) };
            let lo8 = vmovl_s8(vget_low_s8(q16));
            let hi8 = vmovl_s8(vget_high_s8(q16));
            let dst_base = block * 32 + half * 16;
            for (qi, s16) in [
                vget_low_s16(lo8),
                vget_high_s16(lo8),
                vget_low_s16(hi8),
                vget_high_s16(hi8),
            ]
            .into_iter()
            .enumerate()
            {
                let f = vmulq_f32(vcvtq_f32_s32(vmovl_s16(s16)), v_scale);
                let u = vreinterpretq_u32_f32(f);
                let lsb = vandq_u32(vshrq_n_u32::<16>(u), v_one);
                let rounded = vaddq_u32(u, vaddq_u32(v_bias, lsb));
                let bf16 = vshrn_n_u32::<16>(rounded);
                unsafe { vst1_u16(out_u16.add(dst_base + qi * 4), bf16) };
            }
        }
    }
}

struct PleEntry {
    row_id: u64,
    referenced: bool,
    bf16: [u8; PLE_BF16_BYTES],
}

/// Fixed-capacity clock-eviction cache of decoded BF16 PLE rows.
pub(crate) struct PleCache {
    cap: usize,
    hand: usize,
    entries: Vec<PleEntry>,
    index: HashMap<u64, usize>,
    #[cfg(test)]
    raw_buf: [u8; PLE_ROW_BYTES],
    #[cfg(test)]
    bf16_buf: [u8; PLE_BF16_BYTES],
    hits: u64,
    misses: u64,
}

impl PleCache {
    /// Creates a bounded PLE cache with `cap` decoded row slots.
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            cap,
            hand: 0,
            entries: Vec::new(),
            index: HashMap::new(),
            #[cfg(test)]
            raw_buf: [0u8; PLE_ROW_BYTES],
            #[cfg(test)]
            bf16_buf: [0u8; PLE_BF16_BYTES],
            hits: 0,
            misses: 0,
        }
    }

    /// Returns cached BF16 bytes on hit.
    #[inline]
    pub(crate) fn get_cached(&mut self, row_id: u64) -> Option<&[u8; PLE_BF16_BYTES]> {
        if let Some(&slot) = self.index.get(&row_id) {
            self.hits += 1;
            self.entries[slot].referenced = true;
            return Some(&self.entries[slot].bf16);
        }
        None
    }

    /// Inserts an already-decoded BF16 row into the cache on miss.
    pub(crate) fn insert_decoded(
        &mut self,
        row_id: u64,
        bf16: [u8; PLE_BF16_BYTES],
    ) -> Option<usize> {
        self.misses += 1;
        if self.cap == 0 {
            return None;
        }
        if let Some(&slot) = self.index.get(&row_id) {
            return Some(slot);
        }
        let slot = if self.entries.len() < self.cap {
            let idx = self.entries.len();
            self.entries.push(PleEntry {
                row_id,
                referenced: false,
                bf16,
            });
            idx
        } else {
            while self.entries[self.hand].referenced {
                self.entries[self.hand].referenced = false;
                self.hand = (self.hand + 1) % self.cap;
            }
            let idx = self.hand;
            self.hand = (self.hand + 1) % self.cap;
            let evicted = self.entries[idx].row_id;
            self.index.remove(&evicted);
            self.entries[idx] = PleEntry {
                row_id,
                referenced: false,
                bf16,
            };
            idx
        };
        self.index.insert(row_id, slot);
        Some(slot)
    }

    /// Returns cached BF16 row or loads and decodes on miss.
    #[cfg(test)]
    pub(crate) fn get_or_load<E>(
        &mut self,
        row_id: u64,
        mut load: impl FnMut(u64, &mut [u8; PLE_ROW_BYTES]) -> Result<(), E>,
    ) -> Result<&[u8; PLE_BF16_BYTES], E> {
        if let Some(&slot) = self.index.get(&row_id) {
            self.hits += 1;
            self.entries[slot].referenced = true;
            return Ok(&self.entries[slot].bf16);
        }
        load(row_id, &mut self.raw_buf)?;
        decode_ple(&self.raw_buf, &mut self.bf16_buf);
        let bf16 = self.bf16_buf;
        if let Some(slot) = self.insert_decoded(row_id, bf16) {
            Ok(&self.entries[slot].bf16)
        } else {
            Ok(&self.bf16_buf)
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn hits(&self) -> u64 {
        self.hits
    }

    pub(crate) fn misses(&self) -> u64 {
        self.misses
    }
}

/// Maps EOS state to OpenAI `finish_reason`.
pub(crate) fn finish_reason(hit_eos: bool) -> &'static str {
    if hit_eos { "stop" } else { "length" }
}

#[cfg(test)]
mod stage_test;
