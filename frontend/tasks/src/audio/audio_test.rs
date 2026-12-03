use super::*;

#[test]
fn whisper_mel_tables() {
    let t = tables();
    let fsum: f64 = t.filters.iter().sum();
    assert!((fsum - 3.190_985_528_5).abs() < 1e-6, "filter sum {fsum}");
    assert!((t.window[0] - 0.0).abs() < 1e-12);
    assert!((t.window[200] - 1.0).abs() < 1e-12);
    assert!((t.window[399] - t.window[1]).abs() < 1e-12);

    let sr = SAMPLE_RATE as usize;
    let pcm: Vec<f32> = (0..sr)
        .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f64 / sr as f64).sin() as f32)
        .collect();
    let (mel, frames) = log_mel(&pcm);
    assert_eq!(frames, 100);
    assert_eq!(mel.len(), N_MELS * frames);
    assert!(mel.iter().all(|v| v.is_finite()));
    let max = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min = mel.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(max - min <= 2.0001, "dynamic range {}", max - min);
}

#[test]
fn decode_resample_pack() {
    let sr = 8_000u32;
    let n = 8_000usize;
    let mut wav = Vec::with_capacity(44 + n * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + (n * 2) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&((n * 2) as u32).to_le_bytes());
    for i in 0..n {
        let s = (0.25 * (2.0 * PI * 300.0 * i as f64 / sr as f64).sin() * 32767.0) as i16;
        wav.extend_from_slice(&s.to_le_bytes());
    }
    let clip = decode_audio(&wav, Some("wav")).unwrap();
    assert_eq!(clip.sample_rate, 8_000);
    let pcm = resample(&clip.samples, clip.sample_rate, SAMPLE_RATE);
    assert_eq!(pcm.len(), 16_000);
    let (mel, frames) = log_mel(&pcm);
    let packed = pack_audio(&mel, frames, 50, 800, 1024, 512);
    assert_eq!(packed.real_frames, 13);
    assert_eq!(packed.frames, 13);
    assert_eq!(packed.into_tensors().len(), 8);
    assert_eq!(
        split_chunks(&vec![0.0f32; 16_000 * 65], 16_000 * 30).len(),
        3
    );
}
