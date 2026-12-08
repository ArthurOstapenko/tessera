//! Host RVQ quantizer and PCM conversion helpers for `modded_dac`.

use super::Config;

/// Pre-normalized codebook parameters for one RVQ stage.
#[derive(Clone, Debug)]
pub struct RvqStage {
    pub in_proj_w: Vec<f32>,
    pub in_proj_b: Vec<f32>,
    pub cb_norm: Vec<f32>,
    pub cb_norm_sq: Vec<f32>,
    pub vocab: usize,
    pub offset: usize,
}

/// Complete 10-stage RVQ tables for `encode_audio`.
#[derive(Clone, Debug)]
pub struct RvqWeights {
    pub stages: Vec<RvqStage>,
    pub projected_codes: Vec<f32>,
    pub latent: usize,
    pub codebook_dim: usize,
}

impl RvqStage {
    /// Builds a stage by L2-normalizing raw codebook rows.
    pub fn from_raw(
        in_proj_w: Vec<f32>,
        in_proj_b: Vec<f32>,
        codebook: &[f32],
        vocab: usize,
        dim: usize,
        offset: usize,
    ) -> Self {
        assert_eq!(codebook.len(), vocab * dim, "codebook shape mismatch");
        let mut cb_norm = vec![0.0f32; vocab * dim];
        let mut cb_norm_sq = vec![0.0f32; vocab];
        for k in 0..vocab {
            let src = &codebook[k * dim..(k + 1) * dim];
            let dst = &mut cb_norm[k * dim..(k + 1) * dim];
            let ss: f64 = src.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let denom = ss.sqrt().max(1e-12);
            let mut nsq = 0.0f64;
            for i in 0..dim {
                let v = (f64::from(src[i]) / denom) as f32;
                dst[i] = v;
                nsq += f64::from(v) * f64::from(v);
            }
            cb_norm_sq[k] = nsq as f32;
        }
        Self {
            in_proj_w,
            in_proj_b,
            cb_norm,
            cb_norm_sq,
            vocab,
            offset,
        }
    }
}

/// Encodes `[frames, latent]` into frame-major `[frames * codebooks]` codes.
pub fn rvq_encode(rvq: &RvqWeights, latent: &[f32], frames: usize) -> Vec<i32> {
    let d = rvq.latent;
    let dim = rvq.codebook_dim;
    let nq = rvq.stages.len();
    assert_eq!(latent.len(), frames * d, "latent length mismatch");
    let mut residual = latent.to_vec();
    let mut codes = vec![0i32; frames * nq];
    let mut ze = vec![0.0f32; dim];
    let mut e_norm = vec![0.0f32; dim];

    for (q, st) in rvq.stages.iter().enumerate() {
        for f in 0..frames {
            let res = &mut residual[f * d..(f + 1) * d];
            let mut ss = 0.0f32;
            for (i, z) in ze.iter_mut().enumerate() {
                let row = &st.in_proj_w[i * d..(i + 1) * d];
                let mut acc = st.in_proj_b[i];
                for (&r, &w) in res.iter().zip(row) {
                    acc += r * w;
                }
                *z = acc;
                ss += acc * acc;
            }
            let inv = 1.0 / ss.sqrt().max(1e-12);
            let mut ensq = 0.0f32;
            for (dst, &z) in e_norm.iter_mut().zip(&ze) {
                let v = z * inv;
                *dst = v;
                ensq += v * v;
            }
            let mut best_val = f32::NEG_INFINITY;
            let mut best_idx = 0usize;
            for k in 0..st.vocab {
                let ck = &st.cb_norm[k * dim..(k + 1) * dim];
                let mut dot = 0.0f32;
                for (&e, &c) in e_norm.iter().zip(ck) {
                    dot += e * c;
                }
                let neg_dist = -(ensq - 2.0 * dot + st.cb_norm_sq[k]);
                if neg_dist > best_val {
                    best_val = neg_dist;
                    best_idx = k;
                }
            }
            codes[f * nq + q] = best_idx as i32;
            let p_row = &rvq.projected_codes[(st.offset + best_idx) * d..][..d];
            for (r, &p) in res.iter_mut().zip(p_row) {
                *r -= p;
            }
        }
    }
    codes
}

/// Clamps frame-major codes and adds per-codebook table offsets.
pub fn offset_codes(cfg: &Config, codes: &[i32]) -> Vec<u32> {
    let nq = cfg.codebooks as usize;
    let sem_v = cfg.semantic_vocab as i32;
    let ac_v = cfg.acoustic_vocab as i32;
    assert!(
        codes.len().is_multiple_of(nq),
        "codes must align to codebooks"
    );
    let mut out = Vec::with_capacity(codes.len());
    for (idx, &raw) in codes.iter().enumerate() {
        let q = idx % nq;
        let (vocab, base) = if q == 0 {
            (sem_v, 0u32)
        } else {
            (
                ac_v,
                cfg.semantic_vocab as u32 + (q as u32 - 1) * cfg.acoustic_vocab as u32,
            )
        };
        let clamped = raw.clamp(0, vocab - 1) as u32;
        out.push(base + clamped);
    }
    out
}

/// Builds flat `(slots, positions)` arrays at upsample factor `scale`.
pub fn slot_axes(
    slots: &[usize],
    pos: &[u32],
    stride: usize,
    scale: usize,
) -> (Vec<u32>, Vec<u32>) {
    let rows = slots.len() * stride * scale;
    let mut s_out = Vec::with_capacity(rows);
    let mut p_out = Vec::with_capacity(rows);
    for &slot in slots {
        let base = pos[slot] * scale as u32;
        for t in 0..(stride * scale) {
            s_out.push(slot as u32);
            p_out.push(base + t as u32);
        }
    }
    (s_out, p_out)
}

/// Rounds `x` to bfloat16 (nearest-even) and promotes back to f32.
fn round_bf16(x: f32) -> f32 {
    let mut u = x.to_bits();
    if (u & 0x7f80_0000) == 0x7f80_0000 {
        return x;
    }
    let lsb = (u >> 16) & 1;
    u = u.wrapping_add(0x7fff + lsb) & 0xffff_0000;
    f32::from_bits(u)
}

/// Computes bf16-rounded interleaved RoPE `(cos, sin)` tables for `positions`.
pub fn rope_tables(positions: &[u32], head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|j| 1.0 / f64::from(theta).powf((2 * j) as f64 / head_dim as f64))
        .collect();
    let mut cos = Vec::with_capacity(positions.len() * half);
    let mut sin = Vec::with_capacity(positions.len() * half);
    for &p in positions {
        for &inv in &inv_freq {
            let ang = (f64::from(p) * inv) as f32;
            cos.push(round_bf16(ang.cos()));
            sin.push(round_bf16(ang.sin()));
        }
    }
    (cos, sin)
}

/// Converts unit-range float PCM to rounded signed 16-bit PCM.
pub fn f32_to_s16(pcm: &[f32]) -> Vec<i16> {
    pcm.iter()
        .map(|&y| (y.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16)
        .collect()
}
