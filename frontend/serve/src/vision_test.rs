use crate::start::Options;
use crate::task::generate::{config_with_vision, open_towers};
use crate::task::{Pick, flags_of, pick};
use std::path::Path;
use tessera_bundle::DecoderVision;
use tessera_engine::Settings;

#[test]
fn vision_path_spec_flags() {
    let (vp, evp) = ("/models/vis.safetensors", "/env/vis.safetensors");
    let mut o = Options::default();
    o.flag("--vision-path", vp.into()).unwrap();
    assert!(matches!(pick(&o).map(|e| &e.pick), Ok(Pick::Plain)));
    o.flag("--draft", "/models/draft".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--draft"]));
    o.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--draft", "--mtp"]));
    let mut mtp = Options::default();
    mtp.flag("--vision-path", vp.into()).unwrap();
    mtp.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(pick(&mtp).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--mtp"]));
    let (def_o, def_s) = (Options::default(), Settings::default());
    let env = Settings {
        vision_path: Some(evp.into()),
        vision_max_tokens: Some(3000),
        ..Settings::default()
    };
    let c = config_with_vision;
    assert_eq!(c(&o, &env).vision_path(), Some(Path::new(vp)));
    assert_eq!(c(&def_o, &env).vision_path(), Some(Path::new(evp)));
    assert_eq!(c(&def_o, &def_s).vision_path(), None);
    o.flag("--vision-max-tokens", "2000".into()).unwrap();
    assert_eq!(
        [&o, &def_o].map(|a| c(a, &env).vision_max_tokens()),
        [Some(2000), Some(3000)]
    );
    let e = r#"{"embed.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let m = r#"{"embed.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"head.weight":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
    let mut ov = Options::default();
    for (n, h, d, x, want) in [
        ("e", e.to_string(), 4, "", true),
        ("s", e.to_string(), 4, ",tensor=head", false),
        ("f", m.to_string(), 8, ",tensor=head", false),
        ("r", e.replace("embed", "rep"), 4, ",tensor=embed", true),
        ("q", e.replace("embed", "layers.0.q"), 4, "", false),
    ] {
        let mut b = (h.len() as u64).to_le_bytes().to_vec();
        b.extend(h.bytes().chain(std::iter::repeat_n(0, d)));
        let p = tessera_testkit::stage(&format!("{n}.safetensors"), &b);
        ov.overlays = vec![format!("path={},mode=replace{x}", p.display())];
        assert_eq!(c(&ov, &def_s).uses_device_embed(), want);
    }
    let gf = flags_of("generate");
    assert_eq!(gf.iter().filter(|f| f.name == "--vision-path").count(), 1);
    let mut flw = Options::default();
    flw.flag("--rank", "1".into()).unwrap();
    let vis = DecoderVision {
        kind: "glm53",
        dir: "/nonexistent".into(),
        vision_path: Some("/nonexistent/vision.safetensors".into()),
        manifest: None,
        json: "{}".into(),
        pos_grid: 0,
        min_pixels: 0,
        max_pixels: 0,
        image_token: 0,
        max_merged: 0,
        max_hw: None,
    };
    let r = open_towers(&flw, Some(vis), None, &def_s).unwrap();
    assert!(r.0.is_none());
    let (mut dov, dense) = (Options::default(), "/models/dense-ov");
    assert!(dov.flag("--dense-overlay", String::new()).is_none());
    dov.flag("--dense-overlay", dense.into()).unwrap();
    assert_eq!(c(&dov, &def_s).dense_overlay(), Some(Path::new(dense)));
}
