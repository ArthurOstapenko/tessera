use crate::overlay_test::save_f32;
use crate::{Modules, OverlayFile, OverlaySpec};
use tessera_testkit::Scratch;

type Item<'a> = (&'a str, &'a [usize], &'a [f32]);

/// Opens `items` as one file, renamed by `at` when given.
fn open(items: &[Item], spec: &OverlaySpec, at: Option<&Modules>) -> Result<OverlayFile, String> {
    save_f32(&spec.path, Default::default(), items);
    OverlayFile::named(spec, at).map_err(|e| e.to_string())
}

/// Opens a file of one rank-1 Kohya pair per stem.
fn kohya(stems: &[&str], spec: &OverlaySpec, at: Option<&Modules>) -> Result<OverlayFile, String> {
    let mut names = Vec::new();
    for s in stems {
        names.extend([
            format!("{s}.lora_down.weight"),
            format!("{s}.lora_up.weight"),
        ]);
    }
    let one: (&[usize], &[f32]) = (&[1, 1], &[1.]);
    let items: Vec<Item> = names.iter().map(|n| (n.as_str(), one.0, one.1)).collect();
    open(&items, spec, at)
}

/// Kohya, `model.` and `conditional_transformer.` keys name one module.
#[test]
fn names_modules() {
    let names = [
        "layers.0.attention.qkv",
        "layers.0.attention.to_out.0",
        "a.b_c",
        "a_b.c",
    ];
    let modules = Modules::new(names.map(String::from));
    let find = |s: &str| modules.find(s).map_err(|e| e.to_string());
    let qkv = "layers.0.attention.qkv";
    assert_eq!(find("lora_unet_layers_0_attention_qkv").unwrap(), qkv);
    let out = find("lora_unet_layers_0_attention_to_out_0.bias").unwrap();
    assert_eq!(out, "layers.0.attention.to_out.0.bias");
    assert_eq!(find("model.layers.0.attention.qkv").unwrap(), qkv);
    assert!(find("lora_unet_a_b_c").unwrap_err().contains("several"));
    let stray = find("lora_unet_layers_0_attention_q").unwrap_err();
    assert!(stray.contains("`lora_unet_layers_0_attention_q` names no module"));
    let dir = Scratch::new("overlay-names");
    let spec = OverlaySpec::new(dir.join("a.safetensors"), 1.);
    let dotted = "conditional_transformer.layers.0.attention.qkv";
    let file = kohya(&[dotted], &spec, Some(&modules)).unwrap();
    assert_eq!(file.entries()[0].stem, qkv);
    let both = [dotted, "lora_unet_layers_0_attention_qkv"];
    let err = kohya(&both, &spec, Some(&modules)).err().unwrap();
    assert!(err.contains("both name `layers.0.attention.qkv`"), "{err}");
}

/// The first matching block sets a module's scale.
#[test]
fn scales_blocks() {
    let dir = Scratch::new("overlay-blocks");
    let scales = |blocks: &str| {
        let mut spec = OverlaySpec::new(dir.join("lora.safetensors"), 0.5);
        spec.blocks = serde_json::from_str(blocks).unwrap();
        let file = kohya(&["l.0.q", "l.0.k", "l.1.w"], &spec, None)?;
        let found = file.entries().iter().map(|e| e.kind.scale());
        Ok::<_, String>(found.collect::<Vec<_>>())
    };
    let first = scales(r#"[{"glob": "*.q", "scale": 3}, {"glob": "l.0.*", "scale": 2}]"#);
    assert_eq!(first, Ok(vec![Some(2.), Some(3.), Some(0.5)]));
    let shadowed = scales(r#"[{"glob": "l.0.*", "scale": 2}, {"glob": "*.q", "scale": 3}]"#);
    assert!(
        shadowed
            .unwrap_err()
            .contains("`*.q` matches only modules of earlier")
    );
    let none = scales(r#"[{"glob": "l.9.*", "scale": 1}]"#).unwrap_err();
    assert!(none.contains("`l.9.*` fits none of"), "{none}");
}

/// LoKr, LoHa and DoRA alpha rules and refusals.
#[test]
fn parses_lycoris() {
    let dir = Scratch::new("overlay-lycoris");
    let spec = OverlaySpec::new(dir.join("a.safetensors"), 2.);
    let kind = |items: &[Item]| {
        let file = open(items, &spec, None)?;
        Ok::<_, String>((file.entries()[0].kind.scale(), file.needs_merge()))
    };
    let w1: Item = ("m.lokr_w1", &[2, 2], &[1.; 4]);
    let w2: Item = ("m.lokr_w2", &[2, 3], &[1.; 6]);
    // Two whole LoKr sides ignore alpha, as LyCORIS does.
    assert_eq!(
        kind(&[w1, w2, ("m.alpha", &[], &[8.])]),
        Ok((Some(2.), Some("LoKr")))
    );
    let tucker = kind(&[w1, w2, ("m.lokr_t2", &[1, 1], &[1.])]);
    assert!(tucker.unwrap_err().contains("Tucker"));
    let a: Item = ("m.lora_A.weight", &[1, 3], &[1.; 3]);
    let b: Item = ("m.lora_B.weight", &[2, 1], &[1.; 2]);
    let odd = kind(&[a, b, ("m.dora_scale", &[2, 3], &[1.; 6])]);
    assert!(odd.unwrap_err().contains("fits neither side"));
    let rows: Item = ("m.lora_magnitude_vector", &[2], &[1.; 2]);
    let up_bias: Item = ("m.lora_B.bias", &[2], &[1.; 2]);
    assert!(
        kind(&[a, b, rows, up_bias])
            .unwrap_err()
            .contains("no reference")
    );
    assert!(
        kind(&[rows])
            .unwrap_err()
            .contains("needs LoRA, LoKr or LoHa")
    );
    let bias = kind(&[("m.diff_b", &[2], &[1.; 2])]);
    assert_eq!(bias, Ok((Some(2.), Some("a weight or bias delta"))));
    // PEFT keeps the LoKr alpha in its config.
    std::fs::write(dir.join("adapter_config.json"), r#"{"r": 8, "alpha": 16}"#).unwrap();
    let down: Item = ("m.lokr_w2_a", &[2, 8], &[1.; 16]);
    let up: Item = ("m.lokr_w2_b", &[8, 3], &[1.; 24]);
    assert_eq!(kind(&[w1, down, up]), Ok((Some(4.), Some("LoKr"))));
}
