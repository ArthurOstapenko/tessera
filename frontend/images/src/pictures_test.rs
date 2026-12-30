use crate::flow::Lower;
use crate::flow_test::cpu;
use crate::pictures::Pictures;
use tessera_bundle::Overrides;
use tessera_checkpoint::File;

#[test]
fn matches_torch() {
    let Some(dir) = tessera_testkit::reference("flux2-klein") else {
        return eprintln!("no flux2-klein reference here; skipped");
    };
    let r = File::open(&dir.join("decode.safetensors")).unwrap();
    let s = cpu();
    let pair = (&Overrides::default(), &Lower::default());
    let mut p =
        Pictures::open(&dir.join("model"), &s, [8, 8], 1, pair, &Default::default()).unwrap();
    let got = p.decode(&r.floats("tokens").unwrap()).unwrap().remove(0);
    // Torch's planes `[3, H, W]` against our RGBA rows.
    let (want, px) = (r.floats("image").unwrap(), got.width * got.height);
    let byte = |v: f32| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as i32;
    let off = (0..px * 3)
        .map(|i| (got.rgba[i / 3 * 4 + i % 3] as i32 - byte(want[i % 3 * px + i / 3])).abs());
    assert!(off.max().unwrap() <= 1);
}

#[test]
fn rgb_to_rgba() {
    let px = [
        -2.0f32, -1.0, 0.0, 1.0, 2.0, -0.5, 0.25, 0.75, -0.25, 0.1, -0.1, 0.9, 0.5, -0.75, 0.0,
    ];
    let byte = |v: f32| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    let want: Vec<u8> = px
        .chunks(3)
        .flat_map(|p| [byte(p[0]), byte(p[1]), byte(p[2]), 255])
        .collect();
    assert_eq!(crate::pictures::rgb_to_rgba(&px), want);
}

#[test]
fn rgba_bleed() {
    let rgba = [
        255u8, 0, 128, 255, // opaque
        0, 0, 0, 0, // transparent neighbor
    ];
    let got = crate::pictures::rgba_to_rgb(&rgba, [1, 2]);
    assert_eq!(got[0..3], got[3..6]);
    assert!((got[0] - 1.0).abs() < 1e-6);
    assert!((got[1] + 1.0).abs() < 1e-6);
    let empty = [10u8, 20, 30, 0, 40, 50, 60, 0];
    assert_eq!(crate::pictures::rgba_to_rgb(&empty, [1, 2]), vec![0.0; 6]);
    assert_eq!(crate::pictures::fit_grid([512, 512], 16, 1024), [32, 32]);
    let [gh, gw] = crate::pictures::fit_grid([3000, 4000], 16, 1024);
    assert!(gh * gw <= 1024 && gw > gh);
}
