//! Pure-Rust 24 kHz log-mel frontend for Qwen3-TTS ECAPA speaker encoder.

use crate::nemotron_transcribe::dsp::{hz_to_mel, mel_to_hz};
use std::f64::consts::PI;
use std::sync::OnceLock;

const SR: f64 = 24_000.0;
const N_FFT: usize = 1024;
const HOP: usize = 256;
const N_BINS: usize = N_FFT / 2 + 1;
/// Number of mel filterbank channels for ECAPA-TDNN.
pub const MEL_BINS: usize = 128;

struct Fft1024 {
    tw: [(f32, f32); N_FFT],
    hann: [f32; N_FFT],
    mel_fb: Vec<f32>,
    spans: Vec<(usize, usize)>,
}

fn tables() -> &'static Fft1024 {
    static TAB: OnceLock<Fft1024> = OnceLock::new();
    TAB.get_or_init(|| {
        let mut tw = [(0.0f32, 0.0f32); N_FFT];
        let mut half = 1usize;
        while half < N_FFT {
            let step = -PI / half as f64;
            for k in 0..half {
                let (s, c) = (step * k as f64).sin_cos();
                tw[half + k] = (c as f32, s as f32);
            }
            half <<= 1;
        }
        // Periodic Hann window matching `torch.hann_window(1024)`.
        let mut hann = [0.0f32; N_FFT];
        for (n, slot) in hann.iter_mut().enumerate() {
            *slot = (0.5 * (1.0 - (2.0 * PI * n as f64 / N_FFT as f64).cos())) as f32;
        }
        let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(SR * 0.5));
        let pts: Vec<f64> = (0..MEL_BINS + 2)
            .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (MEL_BINS + 1) as f64))
            .collect();
        let mut mel_fb = vec![0.0f32; MEL_BINS * N_BINS];
        let mut spans = Vec::with_capacity(MEL_BINS);
        for m in 0..MEL_BINS {
            let (fl, fc, fr) = (pts[m], pts[m + 1], pts[m + 2]);
            let norm = 2.0 / (fr - fl);
            let mut first = N_BINS;
            let mut last = 0usize;
            for k in 0..N_BINS {
                let f = k as f64 * SR / N_FFT as f64;
                let w = ((f - fl) / (fc - fl)).min((fr - f) / (fr - fc)).max(0.0) * norm;
                let wf = w as f32;
                mel_fb[m * N_BINS + k] = wf;
                if wf != 0.0 {
                    first = first.min(k);
                    last = last.max(k + 1);
                }
            }
            spans.push(if first < last { (first, last) } else { (0, 0) });
        }
        Fft1024 {
            tw,
            hann,
            mel_fb,
            spans,
        }
    })
}

/// Auto-sort Stockham radix-2 FFT over `N_FFT = 1024` complex samples.
fn fft1024(buf: &mut [(f32, f32); N_FFT], scratch: &mut [(f32, f32); N_FFT], tab: &Fft1024) {
    let half_n = N_FFT / 2;
    let (mut src, mut dst) = (&mut *buf, &mut *scratch);
    let mut m = 1usize;
    while m < N_FFT {
        let q = half_n / m;
        let tw = &tab.tw[m..m * 2];
        for j in 0..q {
            let s0 = j * m;
            let s1 = s0 + half_n;
            let d0 = 2 * j * m;
            let d1 = d0 + m;
            for k in 0..m {
                let (ar, ai) = src[s0 + k];
                let (br, bi) = src[s1 + k];
                let (wr, wi) = tw[k];
                let (tr, ti) = (wr * br - wi * bi, wr * bi + wi * br);
                dst[d0 + k] = (ar + tr, ai + ti);
                dst[d1 + k] = (ar - tr, ai - ti);
            }
        }
        std::mem::swap(&mut src, &mut dst);
        m <<= 1;
    }
}

fn reflect_sample(pcm: &[f32], mut idx: isize) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    if pcm.len() == 1 {
        return pcm[0];
    }
    let last = (pcm.len() - 1) as isize;
    while idx < 0 || idx > last {
        if idx < 0 {
            idx = -idx;
        }
        if idx > last {
            idx = 2 * last - idx;
        }
    }
    pcm[idx as usize]
}

/// Computes `[T, 128]` log-mel frames from 24 kHz PCM.
pub fn mel_24k(pcm_24k: &[f32]) -> (Vec<f32>, usize) {
    let pad = (N_FFT - HOP) / 2;
    let padded_len = pcm_24k.len() + 2 * pad;
    if padded_len < N_FFT {
        return (Vec::new(), 0);
    }
    let frames = (padded_len - N_FFT) / HOP + 1;
    let mut sig = Vec::with_capacity(padded_len);
    for i in 0..padded_len {
        sig.push(reflect_sample(pcm_24k, i as isize - pad as isize));
    }

    let tab = tables();
    let mut out = vec![0.0f32; frames * MEL_BINS];
    let mut buf = [(0.0f32, 0.0f32); N_FFT];
    let mut scratch = [(0.0f32, 0.0f32); N_FFT];
    let mut mag_a = [0.0f32; N_BINS];
    let mut mag_b = [0.0f32; N_BINS];

    let apply = |mag: &[f32; N_BINS], dst: &mut [f32]| {
        for (m, &(lo, hi)) in tab.spans.iter().enumerate() {
            let row = &tab.mel_fb[m * N_BINS + lo..m * N_BINS + hi];
            let mut acc = 0.0f32;
            for (&w, &v) in row.iter().zip(&mag[lo..hi]) {
                acc += w * v;
            }
            dst[m] = acc.max(1e-5).ln();
        }
    };

    let mut t = 0usize;
    while t < frames {
        let has_b = t + 1 < frames;
        let base_a = t * HOP;
        if has_b {
            let base_b = (t + 1) * HOP;
            for i in 0..N_FFT {
                let w = tab.hann[i];
                buf[i] = (sig[base_a + i] * w, sig[base_b + i] * w);
            }
        } else {
            for i in 0..N_FFT {
                buf[i] = (sig[base_a + i] * tab.hann[i], 0.0);
            }
        }
        fft1024(&mut buf, &mut scratch, tab);
        mag_a[0] = (buf[0].0 * buf[0].0 + 1e-9).sqrt();
        mag_a[N_FFT / 2] = (buf[N_FFT / 2].0 * buf[N_FFT / 2].0 + 1e-9).sqrt();
        if has_b {
            mag_b[0] = (buf[0].1 * buf[0].1 + 1e-9).sqrt();
            mag_b[N_FFT / 2] = (buf[N_FFT / 2].1 * buf[N_FFT / 2].1 + 1e-9).sqrt();
            for k in 1..N_FFT / 2 {
                let ((r1, i1), (r2, i2)) = (buf[k], buf[N_FFT - k]);
                let (ar, ai, br, bi) = (r1 + r2, i1 - i2, i1 + i2, r2 - r1);
                mag_a[k] = (0.25 * (ar * ar + ai * ai) + 1e-9).sqrt();
                mag_b[k] = (0.25 * (br * br + bi * bi) + 1e-9).sqrt();
            }
            apply(&mag_a, &mut out[t * MEL_BINS..(t + 1) * MEL_BINS]);
            apply(&mag_b, &mut out[(t + 1) * MEL_BINS..(t + 2) * MEL_BINS]);
        } else {
            for k in 1..N_FFT / 2 {
                let (r, i) = buf[k];
                mag_a[k] = (r * r + i * i + 1e-9).sqrt();
            }
            apply(&mag_a, &mut out[t * MEL_BINS..(t + 1) * MEL_BINS]);
        }
        t += 2;
    }
    (out, frames)
}
