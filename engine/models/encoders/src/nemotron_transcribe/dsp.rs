//! Pure-Rust NeMo streaming log-mel frontend and frame utilities.

use std::f64::consts::PI;
use std::sync::OnceLock;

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

/// Periodic=false Hann window (`WIN_LEN`), optionally rounded to BF16.
pub(crate) fn hann_window(bf16: bool) -> Vec<f32> {
    let denom = (WIN_LEN - 1) as f64;
    let mut out = Vec::with_capacity(WIN_LEN);
    for n in 0..WIN_LEN {
        let v = (0.5 * (1.0 - (2.0 * PI * n as f64 / denom).cos())) as f32;
        out.push(if bf16 { round_bf16(v) } else { v });
    }
    out
}

/// Periodic=false Hann window (`WIN_LEN`) rounded to BF16.
pub fn default_hann_bf16() -> Vec<f32> {
    hann_window(true)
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

/// Slaney-normalized mel filterbank `[N_MELS, N_BINS]`.
pub(crate) fn mel_filterbank(bf16: bool) -> Vec<f32> {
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
            let w = (up.min(dn).max(0.0) * norm) as f32;
            fb[m * N_BINS + k] = if bf16 { round_bf16(w) } else { w };
        }
    }
    fb
}

/// Slaney-normalized mel filterbank `[N_MELS, N_BINS]` rounded to BF16.
pub fn default_mel_fb_bf16() -> Vec<f32> {
    mel_filterbank(true)
}

struct Fft512 {
    rev: [u16; N_FFT],
    wr: [f32; N_FFT],
    wi: [f32; N_FFT],
}

fn fft512() -> &'static Fft512 {
    static TAB: OnceLock<Fft512> = OnceLock::new();
    TAB.get_or_init(|| {
        let mut rev = [0u16; N_FFT];
        let shift = 16 - N_FFT.trailing_zeros();
        for (i, dst) in rev.iter_mut().enumerate() {
            *dst = (i as u16).reverse_bits() >> shift;
        }
        let mut wr = [0.0f32; N_FFT];
        let mut wi = [0.0f32; N_FFT];
        let mut half = 1usize;
        while half < N_FFT {
            let step = -PI / half as f64;
            for k in 0..half {
                let (s, c) = (step * k as f64).sin_cos();
                wr[half + k] = c as f32;
                wi[half + k] = s as f32;
            }
            half <<= 1;
        }
        Fft512 { rev, wr, wi }
    })
}

fn workers(units: usize, min_per_thread: usize) -> usize {
    let avail = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16);
    (units / min_per_thread.max(1)).clamp(1, avail)
}

/// Runs in-place 512-point radix-2 FFT on bit-reversed input arrays.
fn fft_stages(re: &mut [f32; N_FFT], im: &mut [f32; N_FFT], tab: &Fft512) {
    for i in (0..N_FFT).step_by(2) {
        let (ar, ai, br, bi) = (re[i], im[i], re[i + 1], im[i + 1]);
        (re[i], im[i], re[i + 1], im[i + 1]) = (ar + br, ai + bi, ar - br, ai - bi);
    }
    for i in (0..N_FFT).step_by(4) {
        let (r0, i0, r2, i2) = (re[i], im[i], re[i + 2], im[i + 2]);
        (re[i], im[i], re[i + 2], im[i + 2]) = (r0 + r2, i0 + i2, r0 - r2, i0 - i2);
        let (r1, i1, r3, i3) = (re[i + 1], im[i + 1], re[i + 3], im[i + 3]);
        (re[i + 1], im[i + 1], re[i + 3], im[i + 3]) = (r1 + i3, i1 - r3, r1 - i3, i1 + r3);
    }
    let mut half = 4usize;
    while half < N_FFT {
        let len = half * 2;
        let (wr, wi) = (&tab.wr[half..len], &tab.wi[half..len]);
        for i in (0..N_FFT).step_by(len) {
            let (lo_r, hi_r) = re[i..i + len].split_at_mut(half);
            let (lo_i, hi_i) = im[i..i + len].split_at_mut(half);
            for k in 0..half {
                let (ar, ai, br, bi) = (lo_r[k], lo_i[k], hi_r[k], hi_i[k]);
                let (cr, ci) = (wr[k], wi[k]);
                let tr = cr * br - ci * bi;
                let ti = cr * bi + ci * br;
                lo_r[k] = ar + tr;
                lo_i[k] = ai + ti;
                hi_r[k] = ar - tr;
                hi_i[k] = ai - ti;
            }
        }
        half = len;
    }
}

pub(crate) fn mel_spans(mel_fb: &[f32], n_mels: usize) -> Vec<(usize, usize)> {
    (0..n_mels)
        .map(|m| {
            let row = &mel_fb[m * N_BINS..(m + 1) * N_BINS];
            match row.iter().position(|&v| v != 0.0) {
                Some(lo) => {
                    let hi = row.iter().rposition(|&v| v != 0.0).unwrap_or(lo) + 1;
                    (lo, hi)
                }
                None => (0, 0),
            }
        })
        .collect()
}

fn apply_mel(power: &[f32; N_BINS], mel_fb: &[f32], spans: &[(usize, usize)], dst: &mut [f32]) {
    for (m, &(lo, hi)) in spans.iter().enumerate() {
        let row = &mel_fb[m * N_BINS + lo..m * N_BINS + hi];
        let mut acc = 0.0f32;
        for (&w, &p) in row.iter().zip(&power[lo..hi]) {
            acc += w * p;
        }
        dst[m] = (acc + LOG_GUARD).ln();
    }
}

pub(crate) fn mel_range(
    sig: &[f32],
    window: &[f32],
    mel_fb: &[f32],
    spans: &[(usize, usize)],
    range: (usize, usize),
    out: &mut [f32],
) {
    let tab = fft512();
    let n_mels = spans.len();
    let w_pad = (N_FFT - window.len()) / 2;
    let (start, end) = range;
    let mut re = [0.0f32; N_FFT];
    let mut im = [0.0f32; N_FFT];
    let mut pow_a = [0.0f32; N_BINS];
    let mut pow_b = [0.0f32; N_BINS];
    let mut t = start;
    while t < end {
        re.fill(0.0);
        im.fill(0.0);
        let has_b = t + 1 < end;
        let base_a = t * HOP_LEN + w_pad;
        if has_b {
            let base_b = (t + 1) * HOP_LEN + w_pad;
            for (i, &w) in window.iter().enumerate() {
                let r = tab.rev[w_pad + i] as usize;
                re[r] = sig[base_a + i] * w;
                im[r] = sig[base_b + i] * w;
            }
        } else {
            for (i, &w) in window.iter().enumerate() {
                re[tab.rev[w_pad + i] as usize] = sig[base_a + i] * w;
            }
        }
        fft_stages(&mut re, &mut im, tab);
        pow_a[0] = re[0] * re[0];
        pow_a[N_FFT / 2] = re[N_FFT / 2] * re[N_FFT / 2];
        if has_b {
            pow_b[0] = im[0] * im[0];
            pow_b[N_FFT / 2] = im[N_FFT / 2] * im[N_FFT / 2];
            for k in 1..N_FFT / 2 {
                let (r1, i1, r2, i2) = (re[k], im[k], re[N_FFT - k], im[N_FFT - k]);
                let (ar, ai, br, bi) = (r1 + r2, i1 - i2, i1 + i2, r2 - r1);
                pow_a[k] = 0.25 * (ar * ar + ai * ai);
                pow_b[k] = 0.25 * (br * br + bi * bi);
            }
            let off = (t - start) * n_mels;
            apply_mel(&pow_a, mel_fb, spans, &mut out[off..off + n_mels]);
            apply_mel(
                &pow_b,
                mel_fb,
                spans,
                &mut out[off + n_mels..off + 2 * n_mels],
            );
        } else {
            for k in 1..N_FFT / 2 {
                pow_a[k] = re[k] * re[k] + im[k] * im[k];
            }
            let off = (t - start) * n_mels;
            apply_mel(&pow_a, mel_fb, spans, &mut out[off..off + n_mels]);
        }
        t += 2;
    }
}

#[inline(always)]
fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Computes log-mel frames `0..valid_frames` into `out`, parallelizing large inputs.
pub(crate) fn mel_parallel(
    sig: &[f32],
    window: &[f32],
    mel_fb: &[f32],
    spans: &[(usize, usize)],
    valid_frames: usize,
    out: &mut [f32],
) {
    let n_mels = spans.len();
    let _ = fft512();
    let nt = workers(valid_frames / 2, 64);
    if nt == 1 {
        mel_range(sig, window, mel_fb, spans, (0, valid_frames), out);
        return;
    }
    let grain = 64usize;
    let queue = std::sync::Mutex::new((0usize, &mut out[..valid_frames * n_mels]));
    std::thread::scope(|s| {
        for _ in 0..nt {
            s.spawn(|| {
                loop {
                    let (f0, take, dst) = {
                        let mut g = queue.lock().unwrap();
                        if g.0 >= valid_frames {
                            break;
                        }
                        let f0 = g.0;
                        let take = grain.min(valid_frames - f0);
                        g.0 += take;
                        let rem = std::mem::take(&mut g.1);
                        let (dst, rest) = rem.split_at_mut(take * n_mels);
                        g.1 = rest;
                        (f0, take, dst)
                    };
                    mel_range(sig, window, mel_fb, spans, (f0, f0 + take), dst);
                }
            });
        }
    });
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
    let spans = mel_spans(mel_fb, n_mels);
    let mut out = vec![0.0f32; padded_frames * n_mels];
    mel_parallel(&sig, window, mel_fb, &spans, valid_frames, &mut out);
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
    let active = &mel[..valid_frames * n_mels];
    let mut sum = vec![0.0f64; n_mels];
    for row in active.chunks_exact(n_mels) {
        for (s, &v) in sum.iter_mut().zip(row) {
            *s += v as f64;
        }
    }
    let mean: Vec<f64> = sum.iter().map(|&s| s * inv_n).collect();
    let mut var = vec![0.0f64; n_mels];
    for row in active.chunks_exact(n_mels) {
        for ((vr, &mn), &v) in var.iter_mut().zip(&mean).zip(row) {
            let d = v as f64 - mn;
            *vr += d * d;
        }
    }
    let mean_f: Vec<f32> = mean.iter().map(|&m| m as f32).collect();
    let inv_std: Vec<f32> = var
        .iter()
        .map(|&v| 1.0 / ((v * inv_u).sqrt() as f32 + 1e-5))
        .collect();
    for (dst, src) in out[..valid_frames * n_mels]
        .chunks_exact_mut(n_mels)
        .zip(active.chunks_exact(n_mels))
    {
        for m in 0..n_mels {
            dst[m] = (src[m] - mean_f[m]) * inv_std[m];
        }
    }
    out
}

fn gemm_chunk(
    stacked: &[f32],
    b_pack: &[f32],
    out: &mut [f32],
    frames: usize,
    out_dim: usize,
    in_dim: usize,
) {
    let n_panels = out_dim.div_ceil(8);
    let panel_stride = in_dim * 8;
    for p in 0..n_panels {
        let bp = &b_pack[p * panel_stride..(p + 1) * panel_stride];
        let b_rows = bp.as_chunks::<8>().0;
        let r0 = p * 8;
        let cols = (out_dim - r0).min(8);
        let mut f = 0usize;
        while f + 4 <= frames {
            let a0 = &stacked[f * in_dim..(f + 1) * in_dim];
            let a1 = &stacked[(f + 1) * in_dim..(f + 2) * in_dim];
            let a2 = &stacked[(f + 2) * in_dim..(f + 3) * in_dim];
            let a3 = &stacked[(f + 3) * in_dim..(f + 4) * in_dim];
            let (mut c0, mut c1, mut c2, mut c3) =
                ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
            for ((bv, &v0), ((&v1, &v2), &v3)) in
                b_rows.iter().zip(a0).zip(a1.iter().zip(a2).zip(a3))
            {
                for j in 0..8 {
                    let b = bv[j];
                    c0[j] = fmadd(v0, b, c0[j]);
                    c1[j] = fmadd(v1, b, c1[j]);
                    c2[j] = fmadd(v2, b, c2[j]);
                    c3[j] = fmadd(v3, b, c3[j]);
                }
            }
            for (df, c) in [c0, c1, c2, c3].into_iter().enumerate() {
                let dst = &mut out[(f + df) * out_dim + r0..(f + df) * out_dim + r0 + cols];
                dst.copy_from_slice(&c[..cols]);
            }
            f += 4;
        }
        while f < frames {
            let a0 = &stacked[f * in_dim..(f + 1) * in_dim];
            let mut c0 = [0.0f32; 8];
            for (bv, &v0) in b_rows.iter().zip(a0) {
                for j in 0..8 {
                    c0[j] = fmadd(v0, bv[j], c0[j]);
                }
            }
            let dst = &mut out[f * out_dim + r0..f * out_dim + r0 + cols];
            dst.copy_from_slice(&c0[..cols]);
            f += 1;
        }
    }
}

/// Packs `weight [out_dim, in_dim]` into 8-wide panels for `project_packed`.
pub fn pack_pre_encode(weight: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    if out_dim == 0 || in_dim == 0 {
        return Vec::new();
    }
    let n_panels = out_dim.div_ceil(8);
    let mut b_pack = vec![0.0f32; n_panels * in_dim * 8];
    for p in 0..n_panels {
        let r0 = p * 8;
        let cols = (out_dim - r0).min(8);
        let dst_p = &mut b_pack[p * in_dim * 8..(p + 1) * in_dim * 8];
        for j in 0..cols {
            let src = &weight[(r0 + j) * in_dim..(r0 + j + 1) * in_dim];
            for (k, &v) in src.iter().enumerate() {
                dst_p[k * 8 + j] = v;
            }
        }
    }
    b_pack
}

/// Projects `[frames, in_dim]` by a pre-packed `pack_pre_encode` matrix.
pub fn project_packed(
    stacked: &[f32],
    packed: &[f32],
    frames: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * out_dim];
    if frames == 0 || out_dim == 0 || in_dim == 0 {
        return out;
    }
    let nt = workers(frames, 16);
    if nt == 1 {
        gemm_chunk(stacked, packed, &mut out, frames, out_dim, in_dim);
    } else {
        let grain = 16usize;
        let queue = std::sync::Mutex::new((0usize, out.as_mut_slice()));
        std::thread::scope(|s| {
            for _ in 0..nt {
                s.spawn(|| {
                    loop {
                        let (f0, take, dst) = {
                            let mut g = queue.lock().unwrap();
                            if g.0 >= frames {
                                break;
                            }
                            let f0 = g.0;
                            let take = grain.min(frames - f0);
                            g.0 += take;
                            let rem = std::mem::take(&mut g.1);
                            let (dst, rest) = rem.split_at_mut(take * out_dim);
                            g.1 = rest;
                            (f0, take, dst)
                        };
                        let src = &stacked[f0 * in_dim..(f0 + take) * in_dim];
                        gemm_chunk(src, packed, dst, take, out_dim, in_dim);
                    }
                });
            }
        });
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
    let packed = pack_pre_encode(weight, out_dim, in_dim);
    project_packed(stacked, &packed, frames, out_dim, in_dim)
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
