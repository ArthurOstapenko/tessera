//! Live-weight Gate E2 parity checks for `ModdedDac`.

use std::path::Path;
use tessera_bundle::family::modded_dac::ModdedDac;
use tessera_engine::modded_dac::{FRAME_SAMPLES, NUM_CODEBOOKS, SAMPLE_RATE};
use tessera_engine::{Backend, Pick, Settings};

fn max_lsb(a: &[i16], b: &[i16]) -> i32 {
    let diff = |(&x, &y): (&i16, &i16)| (i32::from(x) - i32::from(y)).abs();
    a.iter().zip(b).map(diff).max().unwrap_or(0)
}

/// Live-weight encode, streaming, whole-sequence, and M=2 batched parity.
#[test]
#[ignore]
#[allow(clippy::disallowed_methods)]
fn gate_e2() {
    let path = std::env::var("CODEC_PATH").expect("set CODEC_PATH");
    let backend = match std::env::var("CODEC_BACKEND").as_deref() {
        Ok("cuda") => Pick::Gpu(Backend::Cuda),
        Ok("rocm") => Pick::Gpu(Backend::Rocm),
        Ok("metal") => Pick::Gpu(Backend::Metal),
        _ => Pick::Cpu,
    };
    let cfg = Settings {
        backend,
        ..Settings::default()
    };
    let mut codec = ModdedDac::open(Path::new(&path), 2, 4, &cfg).unwrap();
    assert_eq!(
        (codec.sample_rate(), codec.max_slots(), codec.max_stride()),
        (SAMPLE_RATE, 2, 4)
    );
    assert!(!codec.device().is_empty());
    let mut whole = ModdedDac::open(Path::new(&path), 1, 32, &cfg).unwrap();
    let w = std::f32::consts::TAU * 220.0 / SAMPLE_RATE as f32;
    let pcm: Vec<f32> = (0..FRAME_SAMPLES * 16 + 321)
        .map(|i| 0.5 * (w * i as f32).sin())
        .collect();
    let codes = codec.encode_audio(&pcm).unwrap();
    let stream = codec.decode_streamed(0, &codes, &[1, 1, 2, 4]).unwrap();
    let frames = (codes.len() / NUM_CODEBOOKS).next_power_of_two();
    let mut pad = vec![0i32; frames * NUM_CODEBOOKS];
    pad[..codes.len()].copy_from_slice(&codes);
    let full = whole.decode_frames(&[0], &pad, frames).unwrap();
    assert!(max_lsb(&stream, &full) <= 1);
    for s in 0..2 {
        codec.reset_slot(s).unwrap();
    }
    let slice = &codes[..4 * NUM_CODEBOOKS];
    let batch = [slice, slice].concat();
    let b = codec.decode_frames(&[0, 1], &batch, 4).unwrap();
    assert!(max_lsb(&b[..4 * FRAME_SAMPLES], &stream) <= 1);
    for s in 0..2 {
        codec.reset_slot(s).unwrap();
    }
    codec.launch_decode_frames(&[0, 1], &batch, 4).unwrap();
    let async_b = codec.finish_decode_frames().unwrap();
    assert_eq!(async_b, b);
}
