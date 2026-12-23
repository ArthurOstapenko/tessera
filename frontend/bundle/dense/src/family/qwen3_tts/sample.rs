//! Sampling, logit processors, and deterministic PRNG for Qwen3-TTS.

use tessera_engine::SampleRow;

/// Sampling controls for Talker (`c0`) and Code Predictor (`c1..c15`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q3Sampling {
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub subtalker_dosample: bool,
    pub subtalker_temperature: f32,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f32,
    pub min_new_tokens: usize,
    pub max_new_tokens: usize,
    pub seed: u64,
}

impl Default for Q3Sampling {
    fn default() -> Self {
        Self {
            do_sample: true,
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            subtalker_dosample: true,
            subtalker_temperature: 0.9,
            subtalker_top_k: 50,
            subtalker_top_p: 1.0,
            min_new_tokens: 2,
            max_new_tokens: 2048,
            seed: 42,
        }
    }
}

impl Q3Sampling {
    /// Deterministic greedy decoding matching PyTorch `do_sample=False`.
    pub fn greedy(max_new_tokens: usize) -> Self {
        Self {
            do_sample: false,
            subtalker_dosample: false,
            repetition_penalty: 1.0,
            max_new_tokens,
            ..Self::default()
        }
    }
}

/// Small SplitMix64 generator for reproducible sampling.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    /// Uniform float in `[0, 1)`.
    pub(crate) fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0 / (1u64 << 24) as f32)
    }
}

/// Samples Talker semantic code `c0` with suppress band and rep-penalty.
pub(crate) fn sample_talker(
    logits: &[f32],
    history: &[u32],
    suppress: (usize, usize),
    eos: u32,
    step: usize,
    cfg: &Q3Sampling,
    rng: &mut Rng,
) -> u32 {
    let mut scores = logits.to_vec();
    if (cfg.repetition_penalty - 1.0).abs() > 1e-6 && cfg.repetition_penalty > 0.0 {
        let rp = cfg.repetition_penalty;
        let mut seen = vec![false; scores.len()];
        for &tok in history {
            let idx = tok as usize;
            if let Some(flag) = seen.get_mut(idx)
                && !*flag
            {
                *flag = true;
                let s = &mut scores[idx];
                *s = if *s < 0.0 { *s * rp } else { *s / rp };
            }
        }
    }
    let (lo, hi) = suppress;
    for (id, s) in scores.iter_mut().enumerate().take(hi).skip(lo) {
        if id != eos as usize {
            *s = f32::NEG_INFINITY;
        }
    }
    if step < cfg.min_new_tokens
        && let Some(s) = scores.get_mut(eos as usize)
    {
        *s = f32::NEG_INFINITY;
    }
    pick_token(
        &scores,
        cfg.do_sample,
        cfg.temperature,
        cfg.top_k,
        cfg.top_p,
        rng,
    )
}

/// Samples residual acoustic code `c1..c15` from Code Predictor logits.
pub(crate) fn sample_codebook(logits: &[f32], cfg: &Q3Sampling, rng: &mut Rng) -> u32 {
    pick_token(
        logits,
        cfg.subtalker_dosample,
        cfg.subtalker_temperature,
        cfg.subtalker_top_k,
        cfg.subtalker_top_p,
        rng,
    )
}

/// Device sampler row parameters matching `sample_codebook`.
pub(crate) fn codebook_sample_row(cfg: &Q3Sampling, rng: &mut Rng) -> SampleRow {
    if !cfg.subtalker_dosample || cfg.subtalker_temperature <= 1e-5 {
        SampleRow::new(0.0, 1.0, 0.0, 0.0, 0)
    } else {
        SampleRow::new(
            cfg.subtalker_temperature,
            cfg.subtalker_top_p,
            0.0,
            rng.next_f32(),
            cfg.subtalker_top_k as u32,
        )
    }
}

fn pick_token(
    logits: &[f32],
    do_sample: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Rng,
) -> u32 {
    if !do_sample || temperature <= 1e-5 {
        return argmax(logits);
    }
    let inv_t = 1.0 / temperature;
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 && top_k < pairs.len() {
        pairs.truncate(top_k);
    }
    let max_v = pairs[0].1;
    let mut probs: Vec<(u32, f32)> = pairs
        .into_iter()
        .map(|(id, v)| (id, (v - max_v).exp()))
        .collect();
    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    if total <= 0.0 || !total.is_finite() {
        return probs[0].0;
    }
    for (_, p) in &mut probs {
        *p /= total;
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let kept_sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if kept_sum > 0.0 {
            for (_, p) in &mut probs {
                *p /= kept_sum;
            }
        }
    }
    let mut r = rng.next_f32();
    for (id, p) in &probs {
        r -= *p;
        if r <= 0.0 {
            return *id;
        }
    }
    probs.last().map_or(0, |(id, _)| *id)
}

fn argmax(xs: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_id = i as u32;
        }
    }
    best_id
}
