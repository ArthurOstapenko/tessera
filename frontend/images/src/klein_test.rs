use crate::flow::Lower;
use crate::klein::{Klein, Pipeline, noise, normals, shifted, sigmas, splitmix64, xorshift_skip};
use tessera_bundle::Overrides;
use tessera_engine::Settings;

/// Diffusers' schedule for 512x512 in 4 steps.
#[test]
fn shifted_sigmas() {
    let want = [1.0, 0.958_085, 0.883_982, 0.717_497, 0.0];
    for (got, want) in sigmas(1024, 4).iter().zip(want) {
        assert!((got - want).abs() < 1e-6, "{got} against {want}");
    }
}

/// Every seed, 0 included, starts its noise without outliers.
#[test]
fn noise_starts_without_outliers() {
    for seed in 0..4096 {
        let z = noise(seed, 4);
        assert!(z.iter().all(|v| v.abs() < 5.0), "seed {seed}: {z:?}");
    }
}

/// FLUX.3's constant shift of 6.93 in four steps.
#[test]
fn constant_shift() {
    let want = [1.0, 0.954_107, 0.873_897, 0.697_885, 0.0];
    for (got, want) in shifted(6.93, 4).iter().zip(want) {
        assert!((got - want).abs() < 1e-6, "{got} against {want}");
    }
}

/// Threaded noise draws what one serial stream draws.
#[test]
fn noise_matches_serial() {
    let mut serial = vec![0.0; 200_003];
    normals(splitmix64(7) | 1, &mut serial);
    assert_eq!(noise(7, serial.len()), serial);
    // Pins the v2 stream Ideogram reports as its generator.
    let head = noise(0, 2);
    assert!((head[0] - 0.553_430_1).abs() + (head[1] - 2.125_441_6).abs() < 1e-6);
    assert_eq!(xorshift_skip(5, 0), 5);
}

#[test]
fn zero_image_size() {
    let dir = tessera_testkit::Scratch::new("klein-zero");
    let pair = (Overrides::default(), Lower::default());
    let err = Klein::open(
        dir.to_path_buf(),
        Settings::default(),
        0,
        pair,
        vec![],
        &Default::default(),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(err.contains("--image-size"), "{err}");
}

#[test]
fn pipeline_zero_rows() {
    for key in ["text_rows", "steps"] {
        let mut config = Overrides::default();
        config.set("transformer/config.json", "_class_name", "Flux2".into());
        config.set("pipeline", key, 0.into());
        assert!(Pipeline::read("".as_ref(), &config).is_err(), "{key}");
    }
}
