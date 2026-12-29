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
pub(super) const PLE_ROW_BYTES: u64 = 136;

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

    pub(super) fn row_ids(&self, history: &[u32]) -> Vec<u64> {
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
        let mut out = Vec::with_capacity(self.offsets.len());
        for (h, (&off, &vsz)) in self.offsets.iter().zip(self.vocab_sizes.iter()).enumerate() {
            let raw = if h < self.heads_per_ngram { two } else { three } as u64;
            let idx = (off as u64).wrapping_add(raw % (vsz.max(1) as u64));
            out.push(idx);
        }
        out
    }
}

pub(super) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = 1u32;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e += 1;
        }
        let f_exp = 127 - 15 - (e - 1);
        return f32::from_bits(sign | (f_exp << 23) | ((m & 0x03ff) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

pub(super) fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let bf16 = (bits.wrapping_add(0x7fff + lsb) >> 16) as u16;
    bf16.to_le_bytes()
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
