//! Ideogram 4.6 storage, fusion, LoRA and Magic Prompt checks.
use super::ideogram46::{Layout, WeightPlan, permute_bytes, permute_cols, stage_bytes};
use super::qwen3_vl::{chat_pixels, magic_forms};
use crate::names::repo;
use tessera_bundle_core::arch::parse_keys;
use tessera_bundle_core::testing::{St, pin_form, rule_slices};
use tessera_checkpoint::Stored;
use tessera_engine::{Bf16, E4M3, Linear, Weight, form::named, ideogram46::*, qwen3_vl};
use tessera_overlay::OverlaySpec;
use tessera_testkit::Scratch;

#[test]
fn permutes_taps() {
    let src: Vec<u32> = (0..12).collect();
    let want = [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11];
    assert_eq!(permute_cols(&src, 6, 3).unwrap(), want);
    assert!(permute_cols(&src, 6, 4).is_err());
    assert!(permute_cols(&src[..10], 6, 3).is_err());
    assert!(permute_bytes(&[0u8; 12], 6, 3, 3).is_err());
}

const QKV: &str = "layers.0.attention.qkv.weight";

const CONFIG: &str = r#"{"_class_name":"Ideogram46Transformer2DModel","num_attention_heads":2,
    "attention_head_dim":128,"intermediate_size":256,"num_layers":3,"llm_features_dim":3328,
    "adaln_dim":512,"in_channels":128,"ref_in_channels":512,"mrope_section":[24,20,20],
    "rope_theta":5000000,"norm_eps":1e-5}"#;

fn fixture(kind: &str, split: bool, config: &str) -> Scratch {
    let dir = Scratch::new(kind);
    let mut st = St::default();
    let write = |st: &mut St, name: &str, shape: &[usize]| {
        let n = shape.iter().product::<usize>();
        match kind {
            "fp8" => {
                st.raw(name, "F8_E4M3", shape, &vec![56; n]);
                let r = shape[0];
                st.f32(&format!("{name}_scale"), &[r], &vec![1.0 + 3.0 / 512.0; r]);
            }
            "nf4" => {
                let state = format!(r#"{{"shape":{shape:?},"blocksize":64}}"#);
                let key = format!("{name}.quant_state.bitsandbytes__nf4");
                st.raw(name, "U8", &[n / 2, 1], &vec![0xf0; n / 2]);
                st.raw(&key, "U8", &[state.len()], state.as_bytes());
                st.f32(&format!("{name}.absmax"), &[n / 64], &vec![1.0; n / 64]);
            }
            _ => {
                st.zeros(name, "BF16", shape);
            }
        }
    };
    let c = parse_keys(config, |k| Config::read(k, 2, 1)).unwrap();
    let expand = |family, count| {
        let mut rules = Vec::new();
        for (k, v) in repo(family).unwrap() {
            for i in 0..count {
                let id = i.to_string();
                rules.push((k.replace('*', &id), v.replace('*', &id)));
            }
        }
        rules
    };
    let rules = expand("ideogram46", 3);
    let prep = adaln_program(&c, 1);
    for g in [cond_program(&c, 1, 1), prep, step_program(&c)] {
        for s in rule_slices(&g, &rules, Stored::BF16, |n| n.ends_with(".bias")) {
            let name = &s.name;
            if split && name == QKV {
                for part in ["to_q", "to_k", "to_v"] {
                    write(&mut st, &name.replace("qkv", part), &[256, 256]);
                }
            } else if name.starts_with("layers.") && s.shape.len() == 2 && s.shape[1] == 256 {
                write(&mut st, name, &s.shape);
            } else {
                st.zeros(name, "BF16", &s.shape);
            }
        }
    }
    st.write(&dir.join("transformer/t.safetensors"));
    std::fs::write(dir.join("transformer/config.json"), config).unwrap();
    let text = r#"{"image_token_id":1,"vision_config":{"depth":1,"hidden_size":64,"num_heads":1,"intermediate_size":64},
        "text_config":{"vocab_size":16,"hidden_size":256,"num_hidden_layers":36,"num_attention_heads":2,
        "num_key_value_heads":1,"intermediate_size":32,"rms_norm_eps":0.000001}}"#;
    let cfg = parse_keys(text, |k| qwen3_vl::Config::read(k, 1, 1, 1)).unwrap();
    let g = qwen3_vl::text_taps_program::<Linear>(&cfg.text, &[35]);
    let mut te = St::default();
    for s in rule_slices(&g, &expand("qwen3_vl", 36), Stored::BF16, |_| false) {
        te.zeros(&s.name, "BF16", &s.shape);
    }
    te.write(&dir.join("text_encoder/t.safetensors"));
    std::fs::write(dir.join("text_encoder/config.json"), text).unwrap();
    let vae = dir.join("vae/t.safetensors");
    St::default().zeros("z", "BF16", &[4]).write(&vae);
    dir
}

#[test]
fn plans_lora() {
    let ov = Default::default();
    for split in [true, false] {
        let dir = fixture("fp8", split, CONFIG);
        let path = dir.join("lora.safetensors");
        let target = if split { "qkv" } else { "to_k" };
        // Merged and dynamic LoRA read Kohya and prefixed names alike.
        let stem = format!("lora_unet_layers_0_attention_{target}");
        let time = "conditional_transformer.layers.0.adaln_modulation";
        let mut b = vec![0.; if split { 768 } else { 256 }];
        b[if split { 256 } else { 0 }] = 2.;
        let pair = |b: &[f32]| {
            let mut st = St::default();
            st.f32(&format!("{stem}.lora_A.weight"), &[1, 256], &[1.; 256]);
            st.f32(&format!("{stem}.lora_B.weight"), &[b.len(), 1], b);
            st
        };
        pair(&b)
            .zeros(&format!("{time}.lora_A.weight"), "BF16", &[1, 512])
            .zeros(&format!("{time}.lora_B.weight"), "BF16", &[1024, 1])
            .write(&path);
        let open = |dt, layout, scale| {
            let adapters = [OverlaySpec::new(&path, scale)];
            WeightPlan::open(&dir, [1, 1, 2, 1], [dt, "bf16"], layout, &ov, &adapters)
        };
        assert!(open("fp8", Layout::Portable, 0.).is_err());
        assert!(open("fp8_tile", Layout::Tiled, 1.).is_err());
        let native = stage_bytes(&dir, "fp8_tile", "bf16").unwrap();
        let (name, mut kept) = ("mxfp8_tile_rs", None);
        for scale in [0., 0.7, 1.] {
            let plan = open("auto", Layout::Tiled, scale).unwrap();
            // Changed matrices get new codes in the same form.
            assert_eq!(plan.stages, native);
            assert_eq!(plan.dit.note.is_some(), scale != 0.);
            let step = &plan.dit.step;
            let offer = step.weights.offer().unwrap();
            let other = offer.packed("layers.1.attention.qkv.weight").unwrap();
            assert_eq!(kept.get_or_insert_with(|| other.clone()), &other);
            if scale == 0. {
                let spec = OverlaySpec::new(&path, 0.5);
                assert!(plan.dynamic(std::slice::from_ref(&spec)).is_err());
                let cond = dir.join("cond.safetensors");
                let stem = "model.llm_cond_proj.lora_";
                let mut st = St::default();
                st.zeros(&format!("{stem}A.weight"), "BF16", &[1, 3328]);
                st.zeros(&format!("{stem}B.weight"), "BF16", &[256, 1]);
                st.write(&cond);
                let both = [spec.clone(), OverlaySpec::new(&cond, 1.)];
                assert_eq!(plan.conditioned(&both).unwrap().unwrap(), "llm_cond_proj");
                let refused = plan.branches(&both).err().unwrap().to_string();
                assert!(refused.contains("lora_mode merged or cached"), "{refused}");
                let (d, time) = plan.branches(&[spec]).unwrap();
                let stage = &plan.dit.adaln.graph;
                let (rewritten, _) = time.unwrap().graph(stage).unwrap();
                assert_eq!(rewritten.weights.len(), stage.weights.len() + 2);
                let (graph, pins) = d.graph(&step.graph).unwrap();
                assert_eq!(pin_form(&graph, &pins, "layers.0.qkv"), Some(name));
                assert_eq!(graph.weights.len(), step.graph.weights.len() + 2);
                // Merged and dynamic LoRA refuse a NaN factor alike.
                b[1] = f32::NAN;
                let nan = [OverlaySpec::new(dir.join("nan.safetensors"), 1.)];
                pair(&b).write(&nan[0].path);
                let dynamic = plan.dynamic(&nan).unwrap().prepare().unwrap_err();
                let bf16 = plan.dynamic(&nan).unwrap().bf16().prepare().unwrap_err();
                assert_eq!(bf16.to_string(), dynamic.to_string());
                let layout = Layout::Tiled;
                let merged =
                    WeightPlan::open(&dir, [1, 1, 2, 1], ["auto", "bf16"], layout, &ov, &nan);
                assert_eq!(merged.err().unwrap().to_string(), dynamic.to_string());
            }
            let pin = pin_form(&step.graph, &step.pins, "layers.0.qkv");
            assert_eq!(pin, Some(name));
            let (raw, base) = (offer.packed(QKV).unwrap(), 1.0 + 1.0 / 128.);
            for (at, want) in [(0, base), (256 * 256, base + 2. * scale), (512 * 256, base)] {
                let got = named(name).unwrap().unpack(&raw, at);
                assert!((got - want).abs() <= want / 128., "{scale}: {got} at {at}");
            }
        }
    }
}

#[test]
fn sizes_formats() {
    for kind in ["bf16", "nf4"] {
        let dir = fixture(kind, false, CONFIG);
        let bad_opts = ["nvfp4:edge=x", "nvfp4:mx=q", "nvfp4:fast"];
        for bad in ["fp8", "fp8_tile", "fp4"].into_iter().chain(bad_opts) {
            assert!(stage_bytes(&dir, bad, "bf16").is_err(), "{bad}");
        }
        let bytes = |dt| stage_bytes(&dir, dt, "bf16").unwrap()[0];
        let mx = bytes("mxfp8");
        let ov = Default::default();
        let flat = Layout::Flat;
        let plan = |dt| WeightPlan::open(&dir, [1, 1, 2, 1], [dt, "auto"], flat, &ov, &[]).unwrap();
        assert_eq!(plan("auto").stages[0], mx);
        for (dt, n, headers) in [
            ("nvfp4", 7, 5),
            ("nvfp4:edge=0:mx=w2", 18, 12),
            ("nvfp4:edge=2", 0, 0),
            ("nvfp4:edge=0", 21, 15),
        ] {
            let saved = n * 256 * 256 * 15 / 32 - headers * 16;
            assert_eq!(bytes(dt), mx - saved, "{dt}");
        }
        if kind == "nf4" {
            let p = plan("int4_g32");
            assert!(p.summary().contains("NF4 via BF16"));
            let step = p.dit.step;
            let raw = step.weights.offer().unwrap().floats(QKV).unwrap();
            assert_eq!(&raw[..2], &[1., -1.]);
            let mut matrices = 0;
            let check = |_, w: &Weight| {
                if let Weight::Packed(form, data) = w
                    && form.name() == "int4_g32"
                {
                    assert_eq!([0, 1].map(|i| form.unpack(data, i)), [1., -0.875]);
                    matrices += 1;
                }
                Ok::<_, String>(())
            };
            step.weights.each(check).unwrap();
            assert_eq!(matrices, 15);
        }
    }
}

/// Ideogram FP8 rows round scale, then value, to BF16.
#[test]
fn rounds_row_scales() {
    let dir = Scratch::new("row-fp8");
    let mut st = St::default();
    let codes = [E4M3::from(1.5f32).0, E4M3::from(-2.0f32).0];
    st.raw("row.weight", "F8_E4M3", &[2, 1], &codes);
    st.f32("row.weight_scale", &[2], &[1.0 + 3.0 / 512.0, 0.25]);
    st.write(&dir.join("t.safetensors"));
    let read = |config: &str| {
        std::fs::write(dir.join("config.json"), config).unwrap();
        let offer = tessera_bundle_core::offer(&dir, None).unwrap();
        let floats = offer.floats("row.weight").unwrap();
        (floats, offer.packed("row.weight").unwrap())
    };
    let want = [1.515_625f32, -0.5];
    let bf16: Vec<u8> = want
        .iter()
        .flat_map(|&v| Bf16::from(v).0.to_le_bytes())
        .collect();
    assert_eq!(
        read(r#"{"ideogram_fp8_weight_only":true}"#),
        (want.to_vec(), bf16)
    );
    // An explicit scheme wins over the marker.
    let explicit =
        r#"{"ideogram_fp8_weight_only":true,"quantization_config":{"quant_method":"fp8"}}"#;
    assert_eq!(read(explicit).0, [1.5 * (1.0 + 3.0 / 512.0), -0.5]);
}

#[test]
fn refuses_packing() {
    let narrow = CONFIG.replace(r#""in_channels":128"#, r#""in_channels":64"#);
    let err = stage_bytes(&fixture("narrow", false, &narrow), "mxfp8", "bf16");
    let err = err.unwrap_err().to_string();
    assert!(err.contains("in_channels is 64"), "{err}");
}

#[test]
fn keeps_bf16_head() {
    let int4 = Some("int4_g32");
    assert_eq!(magic_forms(int4, Some("bf16")), (int4, Some("bf16")));
    assert_eq!(magic_forms(int4, Some("mxfp8")), (int4, Some("mxfp8")));
    assert_eq!(magic_forms(Some("bf16"), Some("bf16")), (None, None));
    assert_eq!(
        magic_forms(Some("bf16"), Some("mxfp8")),
        (None, Some("mxfp8"))
    );
}

/// Chat images shrink to the merged-token cap instead of failing.
#[test]
fn chat_pixels_capped() {
    let dir = tessera_testkit::scratch(&format!("{}-qwen3-vl-pixels", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    assert_eq!(chat_pixels(&dir, 32), (65_536, 4_096 * 1024, 4_096));
    let config = r#"{"size": {"shortest_edge": 4096, "longest_edge": 1000000}}"#;
    std::fs::write(dir.join("preprocessor_config.json"), config).unwrap();
    assert_eq!(chat_pixels(&dir, 32), (4_096, 976 * 1024, 976));
    std::fs::remove_dir_all(dir).unwrap();
}
