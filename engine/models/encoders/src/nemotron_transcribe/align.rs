//! CTC forced alignment, Hungarian speaker matching, and timestamp refinement.

/// One speaker activity interval in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct DiarSpan {
    pub speaker: usize,
    pub start: f64,
    pub end: f64,
}

/// One aligned word with speaker tag and `[start, end]` seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct AlignedWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub tag: Option<usize>,
}

/// Splits a transcript on `<spk:N>` tags into `(speaker_tag, text)` turns.
pub fn extract_speaker_turns(text: &str) -> Vec<(Option<usize>, String)> {
    let mut turns = Vec::new();
    let bytes = text.as_bytes();
    let mut cur_tag: Option<usize> = None;
    let mut seg_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<'
            && i + 6 <= bytes.len()
            && bytes[i + 1..i + 5].eq_ignore_ascii_case(b"spk:")
        {
            let mut j = i + 5;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 5 && j < bytes.len() && bytes[j] == b'>' {
                let prev = text[seg_start..i].trim();
                if !prev.is_empty() || cur_tag.is_some() {
                    turns.push((cur_tag, prev.to_string()));
                }
                cur_tag = text[i + 5..j].parse().ok();
                i = j + 1;
                seg_start = i;
                continue;
            }
        }
        i += 1;
    }
    let tail = text[seg_start..].trim();
    if !tail.is_empty() || turns.is_empty() {
        turns.push((cur_tag, tail.to_string()));
    }
    turns
}

/// Converts per-frame speaker logits into sorted activity intervals.
pub fn diarization_segments(
    logits: &[f32],
    valid_frames: usize,
    num_speakers: usize,
    threshold: f32,
    frame_sec: f64,
    audio_dur: f64,
) -> Vec<DiarSpan> {
    let logit_thr = if threshold <= 0.0 {
        f32::NEG_INFINITY
    } else if threshold >= 1.0 {
        f32::INFINITY
    } else {
        (threshold / (1.0 - threshold)).ln()
    };
    let mut out = Vec::new();
    for s in 0..num_speakers {
        let mut active_from: Option<usize> = None;
        for f in 0..=valid_frames {
            let on = f < valid_frames && logits[f * num_speakers + s] > logit_thr;
            match (active_from, on) {
                (None, true) => active_from = Some(f),
                (Some(st), false) => {
                    let start = st as f64 * frame_sec;
                    let end = (f as f64 * frame_sec).min(audio_dur);
                    if end > start {
                        out.push(DiarSpan {
                            speaker: s,
                            start,
                            end,
                        });
                    }
                    active_from = None;
                }
                _ => {}
            }
        }
    }
    out.sort_by(|a, b| {
        a.start
            .total_cmp(&b.start)
            .then_with(|| a.end.total_cmp(&b.end))
            .then_with(|| a.speaker.cmp(&b.speaker))
    });
    out
}

/// Linearly resamples `[src_frames, ns]` probabilities onto `dst_frames`.
pub fn resample_probs(probs: &[f32], src_frames: usize, dst_frames: usize, ns: usize) -> Vec<f32> {
    if src_frames == dst_frames || src_frames == 0 || dst_frames == 0 {
        return probs.to_vec();
    }
    let mut out = vec![0.0f32; dst_frames * ns];
    let scale = if dst_frames > 1 {
        (src_frames - 1) as f64 / (dst_frames - 1) as f64
    } else {
        0.0
    };
    for t in 0..dst_frames {
        let pos = t as f64 * scale;
        let lo = (pos.floor() as usize).min(src_frames - 1);
        let hi = (pos.ceil() as usize).min(src_frames - 1);
        let frac = (pos - lo as f64) as f32;
        for s in 0..ns {
            out[t * ns + s] = probs[lo * ns + s] * (1.0 - frac) + probs[hi * ns + s] * frac;
        }
    }
    out
}

#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    let x = x.max(-88.0);
    let kf = (x * std::f32::consts::LOG2_E).round();
    let r = x - kf * std::f32::consts::LN_2;
    let p = 1.0
        + r * (1.0
            + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r / 720.0)))));
    p * f32::from_bits(((kf as i32 + 127) as u32) << 23)
}

fn log_softmax_chunk(src_all: &[f32], dst_all: &mut [f32], vocab: usize) {
    for (src, dst) in src_all
        .chunks_exact(vocab)
        .zip(dst_all.chunks_exact_mut(vocab))
    {
        let (chunks, rem) = src.as_chunks::<8>();
        let mut m8 = [f32::NEG_INFINITY; 8];
        for c in chunks {
            for j in 0..8 {
                m8[j] = m8[j].max(c[j]);
            }
        }
        let mut max = m8.into_iter().fold(f32::NEG_INFINITY, f32::max);
        for &v in rem {
            max = max.max(v);
        }
        let mut s8 = [0.0f32; 8];
        for c in chunks {
            for j in 0..8 {
                s8[j] += exp_neg(c[j] - max);
            }
        }
        let mut sum: f32 = s8.iter().sum();
        for &v in rem {
            sum += exp_neg(v - max);
        }
        let lse = max + sum.ln();
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = v - lse;
        }
    }
}

/// Row-wise log-softmax over `[frames, vocab]` logits.
pub fn log_softmax_rows(logits: &[f32], frames: usize, vocab: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * vocab];
    if frames == 0 || vocab == 0 {
        return out;
    }
    let avail = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    let nt = ((frames * vocab) / 262_144).clamp(1, avail).min(frames);
    if nt == 1 {
        log_softmax_chunk(&logits[..frames * vocab], &mut out, vocab);
    } else {
        let chunk = frames.div_ceil(nt);
        std::thread::scope(|s| {
            let mut rem = out.as_mut_slice();
            let mut f0 = 0usize;
            while f0 < frames {
                let take = chunk.min(frames - f0);
                let (dst, rest) = rem.split_at_mut(take * vocab);
                rem = rest;
                let src = &logits[f0 * vocab..(f0 + take) * vocab];
                s.spawn(move || log_softmax_chunk(src, dst, vocab));
                f0 += take;
            }
        });
    }
    out
}

/// Exact Hungarian linear assignment minimizing cost `[rows, cols]`.
pub fn linear_sum_assignment(cost: &[f64], rows: usize, cols: usize) -> Vec<(usize, usize)> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let transposed = rows > cols;
    let (n, m) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let at = |i: usize, j: usize| -> f64 {
        if transposed {
            cost[j * cols + i]
        } else {
            cost[i * cols + j]
        }
    };
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=m {
                if !used[j] {
                    let cur = at(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut pairs = Vec::with_capacity(n);
    for (j, &pj) in p.iter().enumerate().take(m + 1).skip(1) {
        if pj > 0 {
            let (r, c) = (pj - 1, j - 1);
            pairs.push(if transposed { (c, r) } else { (r, c) });
        }
    }
    pairs.sort_unstable_by_key(|&(r, _)| r);
    pairs
}

/// Matches transcript speaker streams one-to-one to diarization speakers.
pub fn match_speakers(
    scores: &[f32],
    [frames, vocab, num_speakers]: [usize; 3],
    streams: &[Vec<u32>],
    speaker_probs: &[f32],
    threshold: f32,
    blank_id: u32,
) -> Vec<Option<usize>> {
    let n_tags = streams.len();
    if n_tags == 0 || num_speakers == 0 || frames == 0 {
        return vec![None; n_tags];
    }
    let mut uniq: Vec<u32> = streams
        .iter()
        .flat_map(|s| s.iter().copied())
        .filter(|&c| c != blank_id)
        .collect();
    uniq.sort_unstable();
    uniq.dedup();
    let u_len = uniq.len();
    let blank = blank_id as usize;
    let mut spk_cnt = vec![vec![0.0f64; u_len]; num_speakers];
    let mut prev_tok: Option<usize> = None;
    for f in 0..frames {
        let row = &scores[f * vocab..(f + 1) * vocab];
        let mut best_v = row[blank];
        let mut best_idx: Option<usize> = None;
        for (ui, &c) in uniq.iter().enumerate() {
            let v = row[c as usize];
            if v > best_v {
                best_v = v;
                best_idx = Some(ui);
            }
        }
        if let Some(ui) = best_idx
            && prev_tok != Some(ui)
        {
            for s in 0..num_speakers {
                if speaker_probs[f * num_speakers + s] >= threshold {
                    spk_cnt[s][ui] += 1.0;
                }
            }
        }
        prev_tok = best_idx;
    }
    let mut tag_cnt = vec![vec![0.0f64; u_len]; n_tags];
    let mut tag_sums = vec![0.0f64; n_tags];
    for (ti, st) in streams.iter().enumerate() {
        tag_sums[ti] = st.len() as f64;
        for &tok in st {
            if let Ok(ui) = uniq.binary_search(&tok) {
                tag_cnt[ti][ui] += 1.0;
            }
        }
    }
    let mut idf = vec![0.0f64; u_len];
    for ui in 0..u_len {
        let df = spk_cnt.iter().filter(|c| c[ui] > 0.0).count() as f64;
        idf[ui] = (num_speakers as f64 / (1.0 + df)).ln_1p();
    }
    let mut cost = vec![0.0f64; n_tags * num_speakers];
    for t in 0..n_tags {
        let t_sum = tag_sums[t];
        let t_norm = tag_cnt[t]
            .iter()
            .zip(&idf)
            .map(|(c, i)| c * i)
            .sum::<f64>()
            .sqrt();
        for s in 0..num_speakers {
            let s_sum: f64 = spk_cnt[s].iter().sum();
            let s_norm = spk_cnt[s]
                .iter()
                .zip(&idf)
                .map(|(c, i)| c * i)
                .sum::<f64>()
                .sqrt();
            let mut dot = 0.0f64;
            for ui in 0..u_len {
                if tag_cnt[t][ui] > 0.0 && spk_cnt[s][ui] > 0.0 {
                    dot += (tag_cnt[t][ui] * idf[ui]).sqrt() * (spk_cnt[s][ui] * idf[ui]).sqrt();
                }
            }
            let sim = dot / (t_norm * s_norm).max(1e-8)
                - 0.1 * ((t_sum + 1.0) / (s_sum + 1.0)).ln().abs();
            cost[t * num_speakers + s] = -sim;
        }
    }
    let mut out = vec![None; n_tags];
    for (t, s) in linear_sum_assignment(&cost, n_tags, num_speakers) {
        out[t] = Some(s);
    }
    out
}

/// Viterbi CTC forced alignment returning `(start, end)` per token.
pub fn ctc_forced_align(
    scores: &[f32],
    frames: usize,
    vocab: usize,
    target: &[u32],
    speaker_prob: &[f32],
    blank_id: u32,
) -> Option<Vec<(usize, usize)>> {
    if target.is_empty() {
        return Some(Vec::new());
    }
    let active: Vec<usize> = (0..frames).filter(|&f| speaker_prob[f] >= 0.01).collect();
    let repeats = target.windows(2).filter(|w| w[0] == w[1]).count();
    if active.len() < target.len() + repeats {
        return None;
    }
    let t_len = active.len();
    let s_len = 2 * target.len() + 1;
    let blank = blank_id as usize;
    let toks: Vec<usize> = target.iter().map(|&t| t as usize).collect();
    let skip_ok: Vec<bool> = (0..target.len())
        .map(|i| i > 0 && target[i] != target[i - 1])
        .collect();
    let mut prev = vec![f32::NEG_INFINITY; s_len];
    let mut curr = vec![f32::NEG_INFINITY; s_len];
    let mut back = vec![0u8; t_len * s_len];
    // Subtracting `row[blank]` per frame leaves all Viterbi paths invariant.
    let f0 = active[0];
    let row0 = &scores[f0 * vocab..(f0 + 1) * vocab];
    prev[0] = 0.0;
    if s_len > 1 {
        prev[1] = row0[toks[0]] - row0[blank] + speaker_prob[f0].max(1e-6).ln();
    }
    for ti in 1..t_len {
        curr.fill(f32::NEG_INFINITY);
        let f = active[ti];
        let row = &scores[f * vocab..(f + 1) * vocab];
        let bias = speaker_prob[f].max(1e-6).ln() - row[blank];
        let back_row = &mut back[ti * s_len..(ti + 1) * s_len];
        curr[0] = prev[0];
        for s in 1..s_len {
            let mut best = prev[s];
            let mut step = 0u8;
            if prev[s - 1] > best {
                best = prev[s - 1];
                step = 1;
            }
            if !s.is_multiple_of(2) && skip_ok[s / 2] && prev[s - 2] > best {
                best = prev[s - 2];
                step = 2;
            }
            if best.is_finite() {
                curr[s] = if s.is_multiple_of(2) {
                    best
                } else {
                    best + row[toks[s / 2]] + bias
                };
                back_row[s] = step;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let last_tok = s_len - 2;
    let mut state = if prev[s_len - 1] >= prev[last_tok] {
        s_len - 1
    } else {
        last_tok
    };
    if !prev[state].is_finite() {
        return None;
    }
    let mut path = vec![0usize; t_len];
    for ti in (0..t_len).rev() {
        path[ti] = state;
        if ti > 0 {
            state -= back[ti * s_len + state] as usize;
        }
    }
    let mut spans = vec![(usize::MAX, 0usize); target.len()];
    for (ti, &s) in path.iter().enumerate() {
        if s % 2 == 1 {
            let idx = s / 2;
            let f = active[ti];
            spans[idx].0 = spans[idx].0.min(f);
            spans[idx].1 = spans[idx].1.max(f + 1);
        }
    }
    if spans.iter().any(|&(a, b)| a == usize::MAX || a >= b) {
        return None;
    }
    Some(spans)
}

/// Snaps one speaker's aligned words to its diarization segments.
pub fn refine_word_timestamps(
    words: &mut [AlignedWord],
    segments: &[(f64, f64)],
    frame_dur: f64,
    max_word_frames: usize,
) {
    let limit = max_word_frames as f64 * frame_dur.min(0.08);
    let mut segs = segments.to_vec();
    segs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let seg_of: Vec<Option<usize>> = words
        .iter()
        .map(|w| {
            let idx = segs.partition_point(|&(st, _)| st <= w.start);
            (idx > 0 && w.start < segs[idx - 1].1).then_some(idx - 1)
        })
        .collect();
    for i in 0..words.len() {
        if let Some(s) = seg_of[i] {
            let first = i == 0 || seg_of[i - 1] != Some(s);
            let diff = words[i].start - segs[s].0;
            if first && diff > 0.0 && diff <= limit {
                words[i].start = segs[s].0;
            }
        }
    }
    for i in 0..words.len() {
        let end = match seg_of[i] {
            Some(s) if i + 1 == words.len() || seg_of[i + 1] != Some(s) => segs[s].1,
            _ if i + 1 < words.len() => words[i + 1].start,
            _ => words[i].end,
        };
        words[i].end = words[i].start.max(end.min(words[i].start + limit));
    }
}
