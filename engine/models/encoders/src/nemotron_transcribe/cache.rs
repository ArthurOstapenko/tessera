//! Sortformer Arrival-Order Speaker Cache and FIFO queue state.

use super::CacheConfig;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Streaming Arrival-Order Speaker Cache for arbitrary-length diarization.
pub struct SpeakerCache {
    fifo_length: usize,
    update_period: usize,
    cache_length: usize,
    silence_frames: usize,
    score_threshold: f32,
    latest_boost: f32,
    num_speakers: usize,
    subsampling: usize,
    hidden: usize,
    min_positive: usize,
    n_strong: usize,
    n_weak: usize,
    embeds: Vec<f32>,
    probs: Vec<f32>,
    fifo: Vec<f32>,
    num_cache: usize,
    num_fifo: usize,
    compressed: bool,
}

impl SpeakerCache {
    /// Initializes an empty speaker cache from Sortformer `CacheConfig`.
    pub fn new(cfg: &CacheConfig, hidden: usize, num_speakers: usize, subsampling: usize) -> Self {
        let cache_length = cfg.cache_length as usize;
        let silence_frames = cfg.silence_frames as usize;
        let budget = (cache_length / num_speakers).saturating_sub(silence_frames) as f32;
        Self {
            fifo_length: cfg.fifo_length as usize,
            update_period: cfg.update_period as usize,
            cache_length,
            silence_frames,
            score_threshold: cfg.score_threshold,
            latest_boost: cfg.latest_boost,
            num_speakers,
            subsampling,
            hidden,
            min_positive: (budget * cfg.min_pos_rate).floor() as usize,
            n_strong: (budget * cfg.strong_rate).floor() as usize,
            n_weak: (budget * cfg.weak_rate).floor() as usize,
            embeds: Vec::new(),
            probs: Vec::new(),
            fifo: Vec::new(),
            num_cache: 0,
            num_fifo: 0,
            compressed: false,
        }
    }

    /// Cached plus FIFO frame count prepended to a chunk.
    pub fn cached_len(&self) -> usize {
        self.num_cache + self.num_fifo
    }

    /// Concatenated `[cache; fifo]` embeddings shaped `[cached_len, hidden]`.
    pub fn get_embeds(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity((self.num_cache + self.num_fifo) * self.hidden);
        self.append_embeds(&mut out);
        out
    }

    /// Appends concatenated `[cache; fifo]` embeddings to `out`.
    pub fn append_embeds(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(&self.embeds[..self.num_cache * self.hidden]);
        out.extend_from_slice(&self.fifo[..self.num_fifo * self.hidden]);
    }

    /// Updates FIFO and Arrival-Order Speaker Cache after one chunk forward.
    pub fn update(
        &mut self,
        chunk_input_embeds: &[f32],
        chunk_logits: &[f32],
        silence_embeds: &[f32],
        num_chunk_frames: usize,
        valid_mask: &[bool],
        num_lookback: usize,
    ) {
        let chunk_start = self.num_cache + self.num_fifo + num_lookback;
        let chunk_e = &chunk_input_embeds
            [chunk_start * self.hidden..(chunk_start + num_chunk_frames) * self.hidden];
        self.update_chunk(
            chunk_e,
            chunk_logits,
            silence_embeds,
            num_chunk_frames,
            valid_mask,
            num_lookback,
        );
    }

    /// Updates cache using only the new chunk embeddings `[num_chunk_frames, hidden]`.
    pub fn update_chunk(
        &mut self,
        chunk_e: &[f32],
        chunk_logits: &[f32],
        silence_embeds: &[f32],
        num_chunk_frames: usize,
        valid_mask: &[bool],
        num_lookback: usize,
    ) {
        let chunk_start = self.num_cache + self.num_fifo + num_lookback;
        let mut fifo_e = Vec::with_capacity((self.num_fifo + num_chunk_frames) * self.hidden);
        fifo_e.extend_from_slice(&self.fifo[..self.num_fifo * self.hidden]);
        fifo_e.extend_from_slice(chunk_e);
        let fifo_frames = self.num_fifo + num_chunk_frames;

        let popped = self.num_popped(fifo_frames);
        if popped > 0 {
            let ns = self.num_speakers;
            let mut fifo_p = Vec::with_capacity(fifo_frames * ns);
            self.pool_probs_into(
                chunk_logits,
                self.num_cache..self.num_cache + self.num_fifo,
                valid_mask,
                &mut fifo_p,
            );
            self.pool_probs_into(
                chunk_logits,
                chunk_start..chunk_start + num_chunk_frames,
                valid_mask,
                &mut fifo_p,
            );
            let mut c_e = Vec::with_capacity((self.num_cache + popped) * self.hidden);
            c_e.extend_from_slice(&self.embeds[..self.num_cache * self.hidden]);
            c_e.extend_from_slice(&fifo_e[..popped * self.hidden]);
            let mut c_p = Vec::with_capacity((self.num_cache + popped) * ns);
            if self.compressed {
                c_p.extend_from_slice(&self.probs[..self.num_cache * ns]);
            } else {
                self.pool_probs_into(chunk_logits, 0..self.num_cache, valid_mask, &mut c_p);
            }
            c_p.extend_from_slice(&fifo_p[..popped * ns]);
            fifo_e = fifo_e[popped * self.hidden..].to_vec();

            let mut c_frames = self.num_cache + popped;
            if c_frames > self.cache_length {
                let (ne, np) = self.compress(&c_e, &c_p, c_frames, silence_embeds);
                c_e = ne;
                c_p = np;
                c_frames = self.cache_length;
                self.compressed = true;
            }
            self.embeds = c_e;
            self.probs = c_p;
            self.num_cache = c_frames;
        }
        self.num_fifo = fifo_e.len() / self.hidden;
        self.fifo = fifo_e;
    }

    fn pool_probs_into(
        &self,
        logits: &[f32],
        range: std::ops::Range<usize>,
        mask: &[bool],
        out: &mut Vec<f32>,
    ) {
        let (ns, sub) = (self.num_speakers, self.subsampling);
        let inv = 1.0 / sub as f32;
        let base = out.len();
        out.resize(base + range.len() * ns, 0.0);
        for (i, f) in range.enumerate() {
            if !mask.get(f).copied().unwrap_or(true) {
                continue;
            }
            let dst = &mut out[base + i * ns..base + (i + 1) * ns];
            for k in 0..sub {
                let row = &logits[(f * sub + k) * ns..(f * sub + k + 1) * ns];
                for s in 0..ns {
                    dst[s] += sigmoid(row[s]) * inv;
                }
            }
        }
    }

    fn num_popped(&self, fifo_frames: usize) -> usize {
        if fifo_frames <= self.fifo_length {
            return 0;
        }
        self.update_period
            .max(fifo_frames - self.fifo_length)
            .min(fifo_frames)
    }

    fn frame_scores(&self, probs: &[f32], frames: usize) -> Vec<f32> {
        let (ns, thr) = (self.num_speakers, self.score_threshold);
        let ln_half = 0.5f32.ln();
        let mut scores = vec![f32::NEG_INFINITY; frames * ns];
        let mut pos_counts = vec![0usize; ns];
        for f in 0..frames {
            let row = &probs[f * ns..(f + 1) * ns];
            let mut sum_comp = 0.0f32;
            for &p in row {
                sum_comp += (1.0 - p).max(thr).ln();
            }
            for s in 0..ns {
                if row[s] > 0.5 {
                    let lp = row[s].max(thr).ln();
                    let lc = (1.0 - row[s]).max(thr).ln();
                    let sc = lp - lc + sum_comp - ln_half;
                    scores[f * ns + s] = sc;
                    if sc > 0.0 {
                        pos_counts[s] += 1;
                    }
                }
            }
        }
        for s in 0..ns {
            if pos_counts[s] >= self.min_positive {
                for f in 0..frames {
                    let sc = &mut scores[f * ns + s];
                    if *sc <= 0.0 {
                        *sc = f32::NEG_INFINITY;
                    }
                }
            }
        }
        scores
    }

    fn boost_col(scores: &mut [f32], frames: usize, ns: usize, count: usize, boost: f32) {
        if count == 0 {
            return;
        }
        let k = count.min(frames);
        let mut order: Vec<usize> = (0..frames).collect();
        for s in 0..ns {
            order.sort_by(|&a, &b| {
                scores[b * ns + s]
                    .total_cmp(&scores[a * ns + s])
                    .then_with(|| a.cmp(&b))
            });
            for &f in &order[..k] {
                scores[f * ns + s] += boost;
            }
        }
    }

    fn compress(
        &self,
        embeds: &[f32],
        probs: &[f32],
        frames: usize,
        silence: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let ns = self.num_speakers;
        let mut scores = self.frame_scores(probs, frames);
        for f in self.cache_length..frames {
            for s in 0..ns {
                scores[f * ns + s] += self.latest_boost;
            }
        }
        let ln_half = 0.5f32.ln();
        Self::boost_col(&mut scores, frames, ns, self.n_strong, -2.0 * ln_half);
        Self::boost_col(&mut scores, frames, ns, self.n_weak, -ln_half);

        let scored = frames + self.silence_frames;
        let sentinel = scored * ns;
        let mut flat = Vec::with_capacity(scored * ns);
        for s in 0..ns {
            for f in 0..frames {
                flat.push((scores[f * ns + s], s * scored + f));
            }
            for k in 0..self.silence_frames {
                flat.push((f32::INFINITY, s * scored + frames + k));
            }
        }
        flat.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut picked: Vec<usize> = flat[..self.cache_length]
            .iter()
            .map(|&(sc, idx)| {
                if sc == f32::NEG_INFINITY {
                    sentinel
                } else {
                    idx
                }
            })
            .collect();
        picked.sort_unstable();

        let mut new_e = Vec::with_capacity(self.cache_length * self.hidden);
        let mut new_p = Vec::with_capacity(self.cache_length * ns);
        for idx in picked {
            let fi = if idx == sentinel {
                frames
            } else {
                (idx % scored).min(frames)
            };
            if fi == frames {
                new_e.extend_from_slice(silence);
                new_p.extend(std::iter::repeat_n(0.0, ns));
            } else {
                new_e.extend_from_slice(&embeds[fi * self.hidden..(fi + 1) * self.hidden]);
                new_p.extend_from_slice(&probs[fi * ns..(fi + 1) * ns]);
            }
        }
        (new_e, new_p)
    }
}
