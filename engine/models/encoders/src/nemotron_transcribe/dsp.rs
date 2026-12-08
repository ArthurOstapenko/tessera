//! Pure-Rust NeMo streaming log-mel frontend and frame utilities.

use std::f64::consts::PI;

/// NeMo streaming feature extractor STFT constants.
pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 512;
const WIN_LEN: usize = 400;
pub const HOP_LEN: usize = 160;
pub const N_BINS: usize = N_FFT / 2 + 1;
pub const N_MELS: usize = 128;
const PREEMPH: f32 = 0.97;
const LOG_GUARD: f32 = 1.0 / ((1u32 << 24) as f32);

/// One online chunk window in encoder frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkSpan {
    pub ctx_start: usize,
    pub ctx_end: usize,
    pub out_start: usize,
    pub out_end: usize,
}

/// Rounds `v` to nearest-even BF16, returning its `f32` value.
pub fn round_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// Periodic=false Hann window (`WIN_LEN`) rounded to BF16.
pub fn default_hann_bf16() -> Vec<f32> {
    let denom = (WIN_LEN - 1) as f64;
    (0..WIN_LEN)
        .map(|n| round_bf16((0.5 * (1.0 - (2.0 * PI * n as f64 / denom).cos())) as f32))
        .collect()
}

/// Slaney Hz-to-mel frequency conversion.
pub fn hz_to_mel(hz: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let step = 6.4f64.ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / step
    } else {
        hz / f_sp
    }
}

/// Slaney mel-to-Hz frequency conversion.
pub fn mel_to_hz(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let step = 6.4f64.ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * ((mel - min_log_mel) * step).exp()
    } else {
        mel * f_sp
    }
}

/// Slaney-normalized mel filterbank `[N_MELS, N_BINS]` rounded to BF16.
pub fn default_mel_fb_bf16() -> Vec<f32> {
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(SAMPLE_RATE as f64 * 0.5));
    let pts: Vec<f64> = (0..N_MELS + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64))
        .collect();
    let mut fb = vec![0.0f32; N_MELS * N_BINS];
    for m in 0..N_MELS {
        let (fl, fc, fr) = (pts[m], pts[m + 1], pts[m + 2]);
        let norm = 2.0 / (fr - fl);
        for k in 0..N_BINS {
            let f = k as f64 * SAMPLE_RATE as f64 / N_FFT as f64;
            let up = (f - fl) / (fc - fl);
            let dn = (fr - f) / (fr - fc);
            let w = up.min(dn).max(0.0) * norm;
            fb[m * N_BINS + k] = round_bf16(w as f32);
        }
    }
    fb
}

/// In-place radix-2 Cooley-Tukey FFT for power-of-two `N_FFT`.
fn fft_radix2(re: &mut [f64; N_FFT], im: &mut [f64; N_FFT]) {
    let mut j = 0usize;
    for i in 1..N_FFT {
        let mut bit = N_FFT >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= N_FFT {
        let ang = -2.0 * PI / len as f64;
        let (w_re, w_im) = (ang.cos(), ang.sin());
        let half = len / 2;
        let mut i = 0usize;
        while i < N_FFT {
            let (mut ur, mut ui) = (1.0, 0.0);
            for k in 0..half {
                let (a, b) = (i + k, i + k + half);
                let tr = ur * re[b] - ui * im[b];
                let ti = ur * im[b] + ui * re[b];
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let nr = ur * w_re - ui * w_im;
                ui = ur * w_im + ui * w_re;
                ur = nr;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Computes unnormalized log-mel features padded to `subsampling`.
pub fn nemo_log_mel(
    pcm: &[f32],
    window: &[f32],
    mel_fb: &[f32],
    n_mels: usize,
    subsampling: usize,
) -> (Vec<f32>, usize, usize) {
    let valid_frames = pcm.len() / HOP_LEN;
    if valid_frames == 0 {
        return (Vec::new(), 0, 0);
    }
    let padded_frames = valid_frames.div_ceil(subsampling) * subsampling;
    let half = N_FFT / 2;
    let mut sig = vec![0.0f32; half + pcm.len() + half];
    sig[half] = pcm[0];
    for i in 1..pcm.len() {
        sig[half + i] = pcm[i] - PREEMPH * pcm[i - 1];
    }
    let w_pad = (N_FFT - window.len()) / 2;
    let mut out = vec![0.0f32; padded_frames * n_mels];
    let mut re = [0.0f64; N_FFT];
    let mut im = [0.0f64; N_FFT];
    let mut power = [0.0f32; N_BINS];
    for t in 0..valid_frames {
        re.fill(0.0);
        im.fill(0.0);
        let base = t * HOP_LEN;
        for (i, &w) in window.iter().enumerate() {
            re[w_pad + i] = (sig[base + w_pad + i] * w) as f64;
        }
        fft_radix2(&mut re, &mut im);
        for k in 0..N_BINS {
            let p = (re[k] * re[k] + im[k] * im[k]) as f32;
            power[k] = p;
        }
        let dst = &mut out[t * n_mels..(t + 1) * n_mels];
        for m in 0..n_mels {
            let row = &mel_fb[m * N_BINS..(m + 1) * N_BINS];
            let mut acc = 0.0f32;
            for k in 0..N_BINS {
                acc += row[k] * power[k];
            }
            dst[m] = (acc + LOG_GUARD).ln();
        }
    }
    (out, valid_frames, padded_frames)
}

/// Normalizes each mel bin over `0..valid_frames` using unbiased std.
pub fn normalize_per_feature(
    mel: &[f32],
    valid_frames: usize,
    padded_frames: usize,
    n_mels: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; padded_frames * n_mels];
    if valid_frames == 0 {
        return out;
    }
    let inv_n = 1.0 / valid_frames as f64;
    let inv_u = 1.0 / valid_frames.saturating_sub(1).max(1) as f64;
    for m in 0..n_mels {
        let mut sum = 0.0f64;
        for t in 0..valid_frames {
            sum += mel[t * n_mels + m] as f64;
        }
        let mean = sum * inv_n;
        let mut var = 0.0f64;
        for t in 0..valid_frames {
            let d = mel[t * n_mels + m] as f64 - mean;
            var += d * d;
        }
        let std = (var * inv_u).sqrt() as f32 + 1e-5;
        let mean = mean as f32;
        for t in 0..valid_frames {
            out[t * n_mels + m] = (mel[t * n_mels + m] - mean) / std;
        }
    }
    out
}

/// Projects stacked mel frames `[frames, in_dim]` by `weight [out_dim, in_dim]`.
pub fn project_pre_encode(
    stacked: &[f32],
    weight: &[f32],
    frames: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * out_dim];
    for f in 0..frames {
        let src = &stacked[f * in_dim..(f + 1) * in_dim];
        let dst = &mut out[f * out_dim..(f + 1) * out_dim];
        for r in 0..out_dim {
            let row = &weight[r * in_dim..(r + 1) * in_dim];
            let mut acc = 0.0f32;
            for c in 0..in_dim {
                acc += row[c] * src[c];
            }
            dst[r] = acc;
        }
    }
    out
}

/// Online chunk windows with left and right context frames.
pub fn chunk_windows(
    num_frames: usize,
    chunk_len: usize,
    left: usize,
    right: usize,
) -> Vec<ChunkSpan> {
    let step = chunk_len.max(1);
    let mut out = Vec::with_capacity(num_frames.div_ceil(step));
    let mut start = 0usize;
    while start < num_frames {
        let end = (start + step).min(num_frames);
        let ctx_start = start.saturating_sub(left);
        let ctx_end = (end + right).min(num_frames);
        out.push(ChunkSpan {
            ctx_start,
            ctx_end,
            out_start: start - ctx_start,
            out_end: end - ctx_start,
        });
        start = end;
    }
    out
}
