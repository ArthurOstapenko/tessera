//! Index builders and split RVQ encoder for Qwen3-TTS 12Hz tokenizer.

use super::CodecConfig;
use crate::audio_codec::tail_ids_for;

/// Single Euclidean codebook table (`[vocab, dim]` row-major).
#[derive(Clone, Debug)]
pub struct CodebookTable {
    pub vocab: usize,
    pub dim: usize,
    pub vectors: Vec<f32>,
    half_norms: Vec<f32>,
}

impl CodebookTable {
    /// Builds a normalized codebook from EMA `embed_sum` and `cluster_usage`.
    pub fn from_ema(embed_sum: &[f32], cluster_usage: &[f32], vocab: usize, dim: usize) -> Self {
        assert_eq!(embed_sum.len(), vocab * dim);
        assert_eq!(cluster_usage.len(), vocab);
        let mut vectors = vec![0.0f32; vocab * dim];
        let mut half_norms = vec![0.0f32; vocab];
        for (v, &u) in cluster_usage.iter().enumerate() {
            let inv = 1.0 / u.max(1e-5);
            let src = &embed_sum[v * dim..(v + 1) * dim];
            let dst = &mut vectors[v * dim..(v + 1) * dim];
            let mut sq = 0.0f32;
            for (d, &s) in dst.iter_mut().zip(src) {
                let val = s * inv;
                *d = val;
                sq += val * val;
            }
            half_norms[v] = 0.5 * sq;
        }
        Self {
            vocab,
            dim,
            vectors,
            half_norms,
        }
    }

    /// Nearest centroid via `argmax_v (x . c_v - 0.5 * ||c_v||^2)`.
    fn nearest(&self, x: &[f32]) -> usize {
        let dim = self.dim;
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        let mut v = 0usize;
        while v + 4 <= self.vocab {
            let r0 = &self.vectors[v * dim..(v + 1) * dim];
            let r1 = &self.vectors[(v + 1) * dim..(v + 2) * dim];
            let r2 = &self.vectors[(v + 2) * dim..(v + 3) * dim];
            let r3 = &self.vectors[(v + 3) * dim..(v + 4) * dim];
            let (mut d0, mut d1, mut d2, mut d3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for k in 0..dim {
                let xk = x[k];
                d0 += xk * r0[k];
                d1 += xk * r1[k];
                d2 += xk * r2[k];
                d3 += xk * r3[k];
            }
            let scores = [
                d0 - self.half_norms[v],
                d1 - self.half_norms[v + 1],
                d2 - self.half_norms[v + 2],
                d3 - self.half_norms[v + 3],
            ];
            for (j, &s) in scores.iter().enumerate() {
                if s > best_score {
                    best_score = s;
                    best_idx = v + j;
                }
            }
            v += 4;
        }
        while v < self.vocab {
            let row = &self.vectors[v * dim..(v + 1) * dim];
            let mut d = 0.0f32;
            for (&a, &b) in x.iter().zip(row) {
                d += a * b;
            }
            let s = d - self.half_norms[v];
            if s > best_score {
                best_score = s;
                best_idx = v;
            }
            v += 1;
        }
        best_idx
    }
}

/// Split RVQ encoder tables (semantic plus acoustic).
#[derive(Clone, Debug)]
pub struct SplitRvq {
    pub hidden: usize,
    pub vq_dim: usize,
    pub sem_proj: Vec<f32>,
    pub sem_cb: CodebookTable,
    pub aco_proj: Vec<f32>,
    pub aco_cbs: Vec<CodebookTable>,
}

fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize, dst: &mut [f32]) {
    for (o, slot) in dst.iter_mut().enumerate().take(out_dim) {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0f32;
        for (&a, &b) in row.iter().zip(x) {
            acc += a * b;
        }
        *slot = acc;
    }
}

fn encode_slice(rvq: &SplitRvq, latent: &[f32], out: &mut [i32]) {
    let nq = 1 + rvq.aco_cbs.len();
    let frames = out.len() / nq;
    let mut sem_z = vec![0.0f32; rvq.vq_dim];
    let mut aco_res = vec![0.0f32; rvq.vq_dim];
    for f in 0..frames {
        let x = &latent[f * rvq.hidden..(f + 1) * rvq.hidden];
        matvec(&rvq.sem_proj, x, rvq.vq_dim, rvq.hidden, &mut sem_z);
        out[f * nq] = rvq.sem_cb.nearest(&sem_z) as i32;

        matvec(&rvq.aco_proj, x, rvq.vq_dim, rvq.hidden, &mut aco_res);
        for (q, cb) in rvq.aco_cbs.iter().enumerate() {
            let best = cb.nearest(&aco_res);
            out[f * nq + 1 + q] = best as i32;
            let vec = &cb.vectors[best * cb.dim..(best + 1) * cb.dim];
            for (r, &v) in aco_res.iter_mut().zip(vec) {
                *r -= v;
            }
        }
    }
}

/// Encodes `[frames, hidden]` Mimi latents into frame-major `[frames * nq]` codes.
pub fn rvq_encode(rvq: &SplitRvq, latent: &[f32], frames: usize) -> Vec<i32> {
    let nq = 1 + rvq.aco_cbs.len();
    assert_eq!(latent.len(), frames * rvq.hidden);
    let mut codes = vec![0i32; frames * nq];
    if frames == 0 {
        return codes;
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8)
        .min(frames);
    if threads <= 1 || frames < 4 {
        encode_slice(rvq, latent, &mut codes);
        return codes;
    }
    let chunk = frames.div_ceil(threads);
    std::thread::scope(|s| {
        for (ti, dst) in codes.chunks_mut(chunk * nq).enumerate() {
            let f0 = ti * chunk;
            let cnt = dst.len() / nq;
            let src = &latent[f0 * rvq.hidden..(f0 + cnt) * rvq.hidden];
            s.spawn(move || encode_slice(rvq, src, dst));
        }
    });
    codes
}

/// Offsets frame-major `[M * stride * nq]` codes into table indices.
pub fn offset_codes(cfg: &CodecConfig, codes: &[i32]) -> Vec<u32> {
    let nq = cfg.codebooks as usize;
    let vocab = cfg.codebook_size as usize;
    assert!(codes.len().is_multiple_of(nq));
    let mut out = Vec::with_capacity(codes.len());
    for frame in codes.chunks_exact(nq) {
        for (q, &code) in frame.iter().enumerate() {
            let c = (code.max(0) as usize).min(vocab - 1);
            out.push((q * vocab + c) as u32);
        }
    }
    out
}

/// Builds `[batch * tail_ids_per_batch]` flat gather indices for decoder conv tails.
pub fn tail_conv_ids(cfg: &CodecConfig, batch: usize, stride: usize) -> Vec<u32> {
    tail_ids_for(&cfg.tail_specs(), batch, stride)
}

/// Builds `[frames, 4]` gather indices for replicate-padded stride-2 conv.
pub fn down_ids(frames: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(frames * 4);
    for f in 0..frames {
        for j in 0..4 {
            ids.push((2 * f + j).saturating_sub(2) as u32);
        }
    }
    ids
}

/// Reflects an out-of-bounds index into `0..len`.
fn reflect_idx(mut idx: isize, len: usize) -> u32 {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    while idx < 0 || idx > last {
        if idx < 0 {
            idx = -idx;
        }
        if idx > last {
            idx = 2 * last - idx;
        }
    }
    idx as u32
}

/// Builds `[t_len, taps]` gather indices for reflect-padded symmetric Conv1d.
pub fn reflect_ids(t_len: usize, taps: usize, dilation: usize) -> Vec<u32> {
    assert!(taps % 2 == 1, "reflect_ids expects odd kernel size");
    let half = (taps / 2) as isize;
    let dil = dilation as isize;
    let mut ids = Vec::with_capacity(t_len * taps);
    for t in 0..t_len {
        let center = t as isize;
        for k in 0..taps {
            let offset = (k as isize - half) * dil;
            ids.push(reflect_idx(center + offset, t_len));
        }
    }
    ids
}
