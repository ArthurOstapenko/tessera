//! Philox4x32-10 exp-race top-k/top-p and RAS window-16 sampler.

use tessera_engine::SampleRow;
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

fn extract_top_k(logits: &[f32], k: usize, top: &mut [(f32, usize); 128]) {
    for (i, &v) in logits.iter().enumerate().take(k) {
        top[i] = (v, i);
    }
    let worst_of = |buf: &[(f32, usize)]| -> (usize, f32, usize) {
        let mut wi = 0usize;
        let (mut wv, mut wid) = buf[0];
        for (j, &(v, id)) in buf.iter().enumerate().skip(1) {
            if v < wv || (v == wv && id > wid) {
                (wi, wv, wid) = (j, v, id);
            }
        }
        (wi, wv, wid)
    };
    if k < logits.len() {
        let (mut wi, mut wv, mut wid) = worst_of(&top[..k]);
        for (i, &v) in logits.iter().enumerate().skip(k) {
            if v > wv || (v == wv && i < wid) {
                top[wi] = (v, i);
                (wi, wv, wid) = worst_of(&top[..k]);
            }
        }
    }
    top[..k].sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
}

fn draw_top_k(
    top: &[(f32, usize)],
    temp: f32,
    top_p: f32,
    seed: u64,
    frame: u32,
    cb_tag: u32,
) -> usize {
    let gmax = top[0].0;
    let inv_t = 1.0 / temp;
    let mut exps = [0.0f32; 128];
    let mut tot_e = 0.0f32;
    for (r, &(v, _)) in top.iter().enumerate() {
        let e = ((v - gmax) * inv_t).exp();
        exps[r] = e;
        tot_e += e;
    }
    if !tot_e.is_finite() || tot_e <= 0.0 {
        return top[0].1;
    }
    let (mut cum, mut kept_n) = (0.0f32, 0usize);
    for (r, &e) in exps[..top.len()].iter().enumerate() {
        cum += e / tot_e;
        if r > 0 && top_p < 1.0 && cum > top_p {
            break;
        }
        kept_n = r + 1;
    }
    let kept_sum: f32 = exps[..kept_n].iter().sum();
    let (mut best_sc, mut best_id) = (-1.0f32, top[0].1);
    for r in 0..kept_n {
        let sc = (exps[r] / kept_sum) / philox_exp1(seed, frame, cb_tag, r as u32);
        if sc > best_sc {
            (best_sc, best_id) = (sc, top[r].1);
        }
    }
    best_id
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
    if temp <= 1e-5 || top_k == 1 {
        return argmax(logits).1;
    }
    if top_k > 0 && top_k <= 128 {
        let k = top_k.min(n);
        let mut top = [(f32::NEG_INFINITY, usize::MAX); 128];
        extract_top_k(logits, k, &mut top);
        return draw_top_k(&top[..k], temp, top_p, seed, frame, cb_tag);
    }
    let (gmax, garg) = argmax(logits);
    let inv_t = 1.0 / temp;
    // Skip exp() below -25, negligible below f32 epsilon.
    let exp_floor = gmax - 25.0 * temp;
    let tot_e: f32 = logits
        .iter()
        .filter(|&&v| v > exp_floor)
        .map(|&v| ((v - gmax) * inv_t).exp())
        .sum();
    if !tot_e.is_finite() || tot_e <= 0.0 {
        return garg;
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
    let tok = if sampling.temperature > 1e-5
        && sampling.top_k > 1
        && sampling.top_k <= 128
        && eff.len() > 1
    {
        let k_max = sampling.top_k.max(RAS_TOP_K).min(eff.len());
        let mut top = [(f32::NEG_INFINITY, usize::MAX); 128];
        extract_top_k(eff, k_max, &mut top);
        let k1 = sampling.top_k.min(k_max);
        let c1 = draw_top_k(
            &top[..k1],
            sampling.temperature,
            sampling.top_p,
            sampling.seed,
            frame,
            0,
        );
        let mut tok = cand_ids[c1] as i32;
        if special.is_semantic(tok as u32) && ras.contains(tok) {
            let k2 = RAS_TOP_K.min(k_max);
            let c2 = draw_top_k(&top[..k2], RAS_TEMP, RAS_TOP_P, sampling.seed, frame, 0x100);
            tok = cand_ids[c2] as i32;
        }
        tok
    } else {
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
        tok
    };
    ras.push(tok);
    let is_sem = special.is_semantic(tok as u32);
    let c0 = (tok - special.semantic_start as i32).clamp(0, vocab as i32 - 1);
    (tok, c0, is_sem)
}

/// Deterministic Philox4x32-10 uniform float in `[0, 1)`.
fn philox_unit(seed: u64, frame: u32, cb_tag: u32) -> f32 {
    let key = [seed as u32, (seed >> 32) as u32];
    let r = philox4x32_10([0, frame, cb_tag, 0x5A3C_96E1], key);
    ((r[0] >> 8) as f32) * (1.0 / 16_777_216.0)
}

/// Device sampler row parameters for residual codebook `cb_idx`.
pub(crate) fn residual_sample_row(sampling: &FrameSampling, frame: u32, cb_idx: u32) -> SampleRow {
    let eff_tk = match sampling.top_k {
        0 => RES_TOP_K_CAP,
        k => k.min(RES_TOP_K_CAP),
    };
    let temp = if sampling.temperature <= 1e-5 || eff_tk == 1 {
        0.0
    } else {
        sampling.temperature
    };
    SampleRow::new(
        temp,
        sampling.top_p,
        0.0,
        philox_unit(sampling.seed, frame, cb_idx),
        eff_tk as u32,
    )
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
