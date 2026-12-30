use crate::flow::{Flow, Lower};
use tessera_bundle::Overrides;
use tessera_checkpoint::File;
use tessera_engine::{Pick, Settings};
use tessera_testkit::cosine_f32;

#[test]
fn matches_torch() {
    let Some(dir) = tessera_testkit::reference("flux2-klein") else {
        return eprintln!("no flux2-klein reference here; skipped");
    };
    let r = File::open(&dir.join("ref.safetensors")).unwrap();
    let s = cpu();
    let q = &Default::default();
    let mut flow = Flow::open(
        &dir.join("model"),
        &s,
        [1, 64, 256],
        (&Overrides::default(), &Lower::default()),
        &[],
        q,
    )
    .unwrap();
    let [latents, text, want] = ["latents", "text", "velocity"].map(|n| r.floats(n).unwrap());
    let got = flow.velocity(&latents, &text, [16, 16], 0.7).unwrap();
    let cos = cosine_f32(&got, &want);
    assert!(cos > 0.9999, "cos {cos}");
}

/// Two tokens a side, three channels, four steps.
fn mock(hook: Option<&mut dyn crate::flow::Hook>) -> Vec<f32> {
    let mut x: Vec<f32> = (0..12).map(|i| i as f32 * 0.1 - 0.5).collect();
    let mut sigmas = vec![1.0, 0.75, 0.5, 0.25, 0.0];
    let velocity = |x: &[f32], [t, _]: [f32; 2]| Ok(x.iter().map(|v| v * 0.5 - t).collect());
    crate::flow::euler(&mut x, &mut sigmas, [2, 2], hook, velocity).unwrap();
    x
}

fn hold() -> crate::flow::Hold {
    crate::flow::Hold::new(vec![true, false, false, true], vec![0.25; 12])
}

#[test]
fn hold_reaches_known() {
    let (free, held) = (mock(None), mock(Some(&mut hold())));
    for (i, (f, h)) in free.iter().zip(&held).enumerate() {
        let want = if !(3..9).contains(&i) { 0.25 } else { *f };
        assert!((h - want).abs() < 1e-6, "{i}: {h} against {want}");
    }
}

#[test]
fn script_holds() {
    let source = "let start, runs = 0;
export function step(s) {
  if (s.index == 0 && s.phase == 'before' && ++runs > 1) throw new Error('state kept');
  if (s.phase == 'before') { if (s.index == 0) start = s.latents.slice(); return; }
  for (const i of [0, 1, 2, 9, 10, 11]) s.velocity[i] = start[i] - 0.25;
}";
    let script = tessera_script::Script::load("hold.js", source, Default::default());
    let mut script = crate::flow::Scripted::new(script.unwrap()).unwrap();
    assert_eq!(mock(Some(&mut script)), mock(Some(&mut hold())));
    assert_eq!(mock(Some(&mut script)), mock(Some(&mut hold())));
}

#[test]
fn sparse_refs() {
    use tessera_engine::flux_host::{
        RefLayout, blend_noise, pack_ref, patch_alpha, truncate_sigmas,
    };
    let ch = tessera_engine::flux2::LATENT as usize;
    let mut rgba = vec![0u8; 64];
    for i in 0..8 {
        rgba[i * 4 + 3] = 255;
    }
    let alpha = patch_alpha(&rgba, [4, 4], 2);
    assert_eq!(alpha, [1.0, 1.0, 0.0, 0.0]);
    let layout = RefLayout {
        origin: [4, 6],
        crop: Some([0, 0, 2, 2]),
        stride: [2, 2],
        strength: 0.5,
    };
    let packed = pack_ref(&vec![0.1; 4 * ch], [2, 2], 10, layout, Some(&alpha), 1e-3);
    assert_eq!(packed.coords, [[10, 4, 6, 0], [10, 4, 8, 0]]);
    assert_eq!(packed.weights, [0.5, 0.5]);
    assert_eq!(packed.latents.len(), 2 * ch);
    let bias = tessera_engine::flux_host::slot_bias(1, 1, &packed.weights);
    assert!((bias[0]).abs() < 1e-6 && (bias[2] - 0.5f32.ln()).abs() < 1e-6);
    assert_eq!(truncate_sigmas(&[1.0, 0.75, 0.5, 0.0], 0.6), [0.5, 0.0]);
    let mut z = vec![1.0f32; 2 * ch];
    blend_noise(&mut z, &vec![0.0; 2 * ch], 0.25, Some(&[1.0, 0.0]));
    assert!((z[0] - 0.25).abs() < 1e-6 && (z[ch] - 1.0).abs() < 1e-6);
}

/// CPU settings for the reference tests of the image family.
pub(crate) fn cpu() -> Settings {
    Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    }
}
