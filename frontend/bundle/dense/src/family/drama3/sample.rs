//! Philox4x32-10 exp-race top-k/top-p and RAS window-16 sampler.

use tessera_engine::drama3::SpecialTokens;

pub(crate) const RAS_WINDOW: usize = 16;
const RAS_TEMP: f32 = 1.0;
const RAS_TOP_K: usize = 30;
const RAS_TOP_P: f32 = 0.95;
const RES_TOP_K_CAP: usize = 30;

/// Per-request sampling parameters for Drama-3 audio frames.
#[derive(Clone, Copy, Debug)]
pub struct FrameSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for FrameSampling {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.7,
            top_k: 30,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }
}

/// 16-entry circular main-token history ring for RAS redraws.
#[derive(Clone, Debug)]
pub(crate) struct RasRing {
    ring: [i32; RAS_WINDOW],
    pos: usize,
}

impl Default for RasRing {
    fn default() -> Self {
        Self {
            ring: [-1; RAS_WINDOW],
            pos: 0,
        }
    }
}

impl RasRing {
    pub(crate) fn init_from_prompt(&mut self, rows: &[i32], num_rows: usize, row_width: usize) {
        self.ring = [-1; RAS_WINDOW];
        let take = num_rows.min(RAS_WINDOW);
        for i in 0..take {
            self.ring[i] = rows[(num_rows - take + i) * row_width];
        }
        self.pos = take;
    }

    pub(crate) fn contains(&self, tok: i32) -> bool {
        self.ring.contains(&tok)
    }

    pub(crate) fn push(&mut self, tok: i32) {
        self.ring[self.pos % RAS_WINDOW] = tok;
        self.pos += 1;
    }
}

/// Standard 10-round Philox4x32 counter-based PRNG.
pub(crate) fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    const M0: u64 = 0xD251_1F53;
    const M1: u64 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    for _ in 0..10 {
        let p0 = M0 * u64::from(ctr[0]);
        let p1 = M1 * u64::from(ctr[2]);
        ctr = [
            ((p1 >> 32) as u32) ^ ctr[1] ^ key[0],
            p1 as u32,
            ((p0 >> 32) as u32) ^ ctr[3] ^ key[1],
            p0 as u32,
        ];
        key[0] = key[0].wrapping_add(W0);
        key[1] = key[1].wrapping_add(W1);
    }
    ctr
}

fn philox_exp1(seed: u64, frame: u32, cb_tag: u32, idx: u32) -> f32 {
    let key = [seed as u32, (seed >> 32) as u32];
    let ctr = [idx >> 2, frame, cb_tag, 0x5A3C_96E1];
    let r = philox4x32_10(ctr, key);
    let w = r[(idx & 3) as usize];
    let u = ((w >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0);
    -u.max(1e-7).ln()
}

fn argmax(logits: &[f32]) -> (f32, usize) {
    let (mut best_v, mut best_i) = (f32::NEG_INFINITY, 0usize);
    for (i, &v) in logits.iter().enumerate() {
        if i == 0 || v > best_v {
            (best_v, best_i) = (v, i);
        }
    }
    (best_v, best_i)
}

/// Deterministic top-k/top-p Philox4x32-10 exponential-race draw.
pub(crate) fn sample_row(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    frame: u32,
    cb_tag: u32,
) -> usize {
    let n = logits.len();
    if n <= 1 {
        return 0;
    }
    let (gmax, garg) = argmax(logits);
    if temp <= 1e-5 || top_k == 1 {
        return garg;
    }
    let inv_t = 1.0 / temp;
    let tot_e: f32 = logits.iter().map(|&v| ((v - gmax) * inv_t).exp()).sum();
    if !tot_e.is_finite() || tot_e <= 0.0 {
        return garg;
    }
    if top_k > 0 && top_k <= 128 {
        let k = top_k.min(n);
        let mut idx: Vec<usize> = (0..n).collect();
        let cmp = |&a: &usize, &b: &usize| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b));
        if k < n {
            idx.select_nth_unstable_by(k - 1, cmp);
            idx.truncate(k);
        }
        idx.sort_unstable_by(cmp);
        let probs: Vec<f32> = idx
            .iter()
            .map(|&i| ((logits[i] - gmax) * inv_t).exp() / tot_e)
            .collect();
        let (mut cum, mut kept_n) = (0.0f32, 0usize);
        for (r, &p) in probs.iter().enumerate() {
            cum += p;
            if r > 0 && top_p < 1.0 && cum > top_p {
                break;
            }
            kept_n = r + 1;
        }
        let kept_sum: f32 = probs[..kept_n].iter().sum();
        let (mut best_sc, mut best_id) = (-1.0f32, idx[0]);
        for r in 0..kept_n {
            let sc = (probs[r] / kept_sum) / philox_exp1(seed, frame, cb_tag, r as u32);
            if sc > best_sc {
                (best_sc, best_id) = (sc, idx[r]);
            }
        }
        return best_id;
    }
    let mut cutoff = f32::NEG_INFINITY;
    if top_p < 1.0 {
        let (mut lo, mut hi) = (gmax - 40.0 * temp, gmax);
        for _ in 0..20 {
            let mid = 0.5 * (lo + hi);
            let part: f32 = logits
                .iter()
                .filter(|&&v| v >= mid)
                .map(|&v| ((v - gmax) * inv_t).exp())
                .sum();
            if part / tot_e > top_p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        cutoff = hi;
    }
    let (mut best_sc, mut best_id) = (-1.0f32, garg);
    for (i, &v) in logits.iter().enumerate() {
        if i == garg || v >= cutoff {
            let p = ((v - gmax) * inv_t).exp() / tot_e;
            let sc = p / philox_exp1(seed, frame, cb_tag, i as u32);
            if sc > best_sc {
                (best_sc, best_id) = (sc, i);
            }
        }
    }
    best_id
}

/// Samples main token with RAS window-16 redraw.
pub(crate) fn sample_main_ras(
    logits: &[f32],
    cand_ids: &[u32],
    ras: &mut RasRing,
    sampling: &FrameSampling,
    frame: u32,
    special: &SpecialTokens,
    vocab: u64,
) -> (i32, i32, bool) {
    let raw = &logits[..cand_ids.len()];
    let mut adjusted = Vec::new();
    let eff: &[f32] =
        if (sampling.repetition_penalty - 1.0).abs() > 1e-6 && sampling.repetition_penalty > 0.0 {
            adjusted.extend_from_slice(raw);
            let rp = sampling.repetition_penalty;
            for (i, &id) in cand_ids.iter().enumerate() {
                if special.is_semantic(id) && ras.contains(id as i32) {
                    adjusted[i] = if adjusted[i] > 0.0 {
                        adjusted[i] / rp
                    } else {
                        adjusted[i] * rp
                    };
                }
            }
            &adjusted
        } else {
            raw
        };
    let c1 = sample_row(
        eff,
        sampling.temperature,
        sampling.top_k,
        sampling.top_p,
        sampling.seed,
        frame,
        0,
    );
    let mut tok = cand_ids[c1] as i32;
    if special.is_semantic(tok as u32) && sampling.temperature > 1e-5 && ras.contains(tok) {
        let c2 = sample_row(
            eff,
            RAS_TEMP,
            RAS_TOP_K,
            RAS_TOP_P,
            sampling.seed,
            frame,
            0x100,
        );
        tok = cand_ids[c2] as i32;
    }
    ras.push(tok);
    let is_sem = special.is_semantic(tok as u32);
    let c0 = (tok - special.semantic_start as i32).clamp(0, vocab as i32 - 1);
    (tok, c0, is_sem)
}

/// Samples residual codebook `cb_idx` (`1..=9`) with `top_k <= 30`.
pub(crate) fn sample_residual(
    logits: &[f32],
    sampling: &FrameSampling,
    frame: u32,
    cb_idx: u32,
) -> i32 {
    let eff_tk = match sampling.top_k {
        0 => RES_TOP_K_CAP,
        k => k.min(RES_TOP_K_CAP),
    };
    sample_row(
        logits,
        sampling.temperature,
        eff_tk,
        sampling.top_p,
        sampling.seed,
        frame,
        cb_idx,
    ) as i32
}
