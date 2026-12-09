//! Synthetic Silero VAD bundle and session state tests.
use super::silero_vad::SileroVad;
use tessera_bundle_core::testing::St;
use tessera_engine::Settings;
use tessera_testkit::{Noise, Scratch};
const CFG: &str = r#"{"architectures":["SileroVad"],"model_type":"silero_vad","sample_rate":16000,"window_size_samples":512,"context_size_samples":64,"stft_filter_length":256,"stft_hop_length":128,"encoder_channels":[128,64,64,128],"encoder_kernel_size":3,"hidden_size":128}"#;
#[test]
fn runner_steps_and_resets() {
    let (dir, mut rng, mut st) = (Scratch::new("silero_vad"), Noise(7), St::default());
    std::fs::write(dir.join("config.json"), CFG).unwrap();
    let mut put = |k: &str, sh: &[usize]| {
        let v: Vec<f32> = (0..sh.iter().product())
            .map(|_| rng.draw() * 0.05)
            .collect();
        st.f32(k, sh, &v);
    };
    put("stft.forward_basis_buffer", &[258, 1, 256]);
    put("decoder.decoder.2.weight", &[1, 128, 1]);
    put("decoder.decoder.2.bias", &[1]);
    for (i, ic, oc) in [(0, 129, 128), (1, 128, 64), (2, 64, 64), (3, 64, 128)] {
        put(&format!("encoder.{i}.reparam_conv.weight"), &[oc, ic, 3]);
        put(&format!("encoder.{i}.reparam_conv.bias"), &[oc]);
    }
    for k in ["ih", "hh"] {
        put(&format!("decoder.rnn.weight_{k}"), &[512, 128]);
        put(&format!("decoder.rnn.bias_{k}"), &[512]);
    }
    st.write(&dir.join("model.safetensors"));
    let vad = SileroVad::open(&dir, &Settings::default()).unwrap();
    let (mut s1, mut s2) = (vad.new_state(), vad.new_state());
    assert!(vad.frame_samples() == 512 && !vad.device().is_empty());
    assert!(vad.step(&mut s1, &[0.0; 9]).is_err());
    let (a, b) = (vec![0.1f32; 512], vec![-0.2f32; 512]);
    let (p0, p1) = (
        vad.step(&mut s1, &a).unwrap(),
        vad.step(&mut s1, &b).unwrap(),
    );
    assert!((0.0..=1.0).contains(&p0) && (p0 - vad.step(&mut s2, &a).unwrap()).abs() < 1e-6);
    s1.reset();
    assert!((p0 - vad.step(&mut s1, &a).unwrap()).abs() < 1e-6);
    assert!((p1 - vad.step(&mut s1, &b).unwrap()).abs() < 1e-6);
}
