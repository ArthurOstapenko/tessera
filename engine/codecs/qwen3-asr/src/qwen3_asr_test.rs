use super::*;

fn tone() -> Vec<f32> {
    let sr = SAMPLE_RATE as usize;
    (0..sr)
        .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f64 / sr as f64).sin() as f32)
        .collect()
}

#[test]
fn whisper_mel_tables() {
    let t = tables();
    let fsum: f64 = t.filters.iter().sum();
    assert!((fsum - 3.190_985_528_5).abs() < 1e-6, "filter sum {fsum}");
    assert!((t.window[0] - 0.0).abs() < 1e-12);
    assert!((t.window[200] - 1.0).abs() < 1e-12);
    assert!((t.window[399] - t.window[1]).abs() < 1e-12);

    let (mel, frames) = log_mel(&tone());
    assert_eq!(frames, 100);
    assert_eq!(mel.len(), N_MELS * frames);
    assert!(mel.iter().all(|v| v.is_finite()));
    let max = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min = mel.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(max - min <= 2.0001, "dynamic range {}", max - min);
}

#[test]
fn packs_one_second() {
    let (mel, frames) = log_mel(&tone());
    let packed = pack_audio(&mel, frames, 50, 800, 1024, 512).unwrap();
    assert_eq!(packed.real_frames, 13);
    assert_eq!(packed.frames, 13);
    assert_eq!(packed.into_tensors().len(), 8);
}

#[test]
fn rejects_oversized_audio() {
    let (mel, frames) = log_mel(&tone());
    let err = pack_audio(&mel, frames, 50, 800, 1024, 1)
        .err()
        .expect("oversized audio must be rejected");
    assert!(err.to_string().contains("audio needs 13 frames"));
}

fn naive_dft_power(frame: &[f64; N_FFT]) -> [f64; N_BINS] {
    let mut power = [0.0f64; N_BINS];
    for (k, p_out) in power.iter_mut().enumerate() {
        let base = -2.0 * PI * (k as f64) / (N_FFT as f64);
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (n, &x) in frame.iter().enumerate() {
            let a = base * (n as f64);
            re += x * a.cos();
            im += x * a.sin();
        }
        *p_out = re * re + im * im;
    }
    power
}

#[test]
fn fft400_parity() {
    let t = tables();
    let [mut imp0, mut imp1, mut nyq, mut mix] = [[0.0; N_FFT]; 4];
    (imp0[0], imp1[1]) = (1.0, 1.0);
    for i in 0..N_FFT {
        nyq[i] = if i % 2 == 0 { 1.0 } else { -1.0 };
        mix[i] = ((i as f64) * 0.13).sin() + 0.4 * ((i as f64) * 0.71).cos();
    }
    let mut max_pow = 0.0f64;
    for f in [[0.0; N_FFT], [1.0; N_FFT], imp0, imp1, nyq, mix] {
        let mut got = [0.0f64; N_BINS];
        t.fft.power(&f, &mut got);
        for (&g, w) in got.iter().zip(naive_dft_power(&f)) {
            max_pow = max_pow.max((g - w).abs());
        }
    }
    assert!(max_pow < 1e-8, "power max diff {max_pow:e}");

    let sr = SAMPLE_RATE as f64;
    let clip: Vec<f32> = (0..SAMPLE_RATE as usize)
        .map(|i| {
            let s = i as f64 / sr;
            (0.4 * (2.0 * PI * 440.0 * s).sin() + 0.3 * (2.0 * PI * 1875.0 * s).cos()) as f32
        })
        .collect();
    let (got_mel, nf) = log_mel(&clip);
    let (mut raw, mut max_v, mut fr) = (vec![0.0f64; N_MELS * nf], f64::NEG_INFINITY, [0.0; N_FFT]);
    for f in 0..nf {
        let c = (f * HOP_LEN) as isize - (N_FFT / 2) as isize;
        for (i, s) in fr.iter_mut().enumerate() {
            *s = clip[reflect_index(c + i as isize, clip.len())] as f64 * t.window[i];
        }
        let pw = naive_dft_power(&fr);
        for (m, &(lo, hi)) in t.ranges.iter().enumerate() {
            let row = &t.filters[m * N_BINS..(m + 1) * N_BINS];
            let lv = (lo..hi)
                .map(|k| pw[k] * row[k])
                .sum::<f64>()
                .max(1e-10)
                .log10();
            max_v = max_v.max(lv);
            raw[m * nf + f] = lv;
        }
    }
    let floor = max_v - 8.0;
    let max_mel = got_mel
        .iter()
        .zip(&raw)
        .map(|(&g, &v)| (g - ((v.max(floor) + 4.0) / 4.0) as f32).abs())
        .fold(0.0f32, f32::max);
    assert!(max_mel < 1e-5, "log_mel max diff {max_mel:e}");
}
