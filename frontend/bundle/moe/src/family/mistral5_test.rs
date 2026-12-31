use super::ds41_test::covers;
use super::mistral5::{mtp_rules, parse_config, parse_mtp_config, rules_with};
use super::mistral5_vision::{has_vision, load_vision, vision, vision_rules};
use std::collections::{HashMap, HashSet};
use tessera_bundle_core::arch::{Ask, spot};
use tessera_bundle_core::testing::{FloatOffer, rule_slices, shape_of};
use tessera_bundle_core::{Overrides, VISION_LOADERS};
use tessera_checkpoint::Stored;
use tessera_engine::mistral5::vision::{VisionConfig, vision_program};
use tessera_engine::mistral5::{
    BiasSpace, Config, Moe, RotatedMoe, mtp_config, mtp_stepper, mtp_stepper_host_embed, stepper,
};
use tessera_engine::{Linear, PathSeg};

const NANO_JSON: &str = r#"{
  "dim": 3072, "vocab_size": 262144, "n_heads": 16, "n_kv_heads": 1, "head_dim": 256,
  "hidden_dim": 12288, "norm_eps": 1e-5, "squared_relu_tanh_clamp_scale": 16.0,
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"lower_bound": null}},
  "dsa": {"n_heads": 4, "head_dim": 128, "topk": 2048, "norm_eps": 1e-6},
  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "shortcut_moe_pos1": true, "router_bias_space": "score"},
  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
}"#;

const FLASH_JSON: &str = r#"{
  "dim": 5632, "vocab_size": 262144, "n_heads": 32, "n_kv_heads": 1, "head_dim": 256,
  "hidden_dim": 22528, "norm_eps": 1e-5, "squared_relu_tanh_clamp_scale": 16.0,
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
  "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"lower_bound": -20.0}},
  "dsa": {"n_heads": 8, "head_dim": 128, "topk": 2048, "norm_eps": 1e-6},
  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 7168, "num_shared_experts": 1, "expert_latent_dim": 1536, "shortcut_moe_pos1": true, "router_bias_space": "logit"},
  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
}"#;

#[test]
fn parse_nano_flash() {
    assert_eq!(spot(NANO_JSON).unwrap().name, "mistral5");
    assert_eq!(spot(FLASH_JSON).unwrap().name, "mistral5");
    let nano = parse_config(NANO_JSON, [2, 512]).unwrap();
    let want_n = Config::nano(2, 512);
    assert_eq!(nano.blocks, want_n.blocks);
    assert_eq!(nano.bias_space, BiasSpace::Score);
    assert_eq!(nano.gdp.decay_lower, None);
    assert_eq!((nano.index.raw_heads, nano.index.heads), (4, 4));
    assert_eq!(nano.stack.layers, 40);
    let flash = parse_config(FLASH_JSON, [4, 1024]).unwrap();
    let want_f = Config::flash(4, 1024);
    assert_eq!(flash.blocks, want_f.blocks);
    assert_eq!(flash.bias_space, BiasSpace::Logit);
    assert_eq!(flash.gdp.decay_lower, Some(-20.0));
    assert_eq!((flash.index.raw_heads, flash.index.heads), (8, 8));
    assert_eq!(flash.stack.layers, 52);
}

#[test]
fn rules_cover_graphs() {
    let c = Config::mistral5_small();
    for (rotated, g) in [
        (false, stepper::<Moe>(&c)),
        (true, stepper::<RotatedMoe>(&c)),
    ] {
        let rules = rules_with(&c, rotated, "tok_embeddings", &HashSet::new());
        covers(&g, &rules);
    }
    let r = rules_with(&c, false, "mm_embeddings.tok_embeddings", &HashSet::new());
    let has = |k, v| r.iter().any(|(a, b)| a == k && b == v);
    assert!(has("embed", "mm_embeddings.tok_embeddings"));
    assert!(has("layers.0.dense.w1", "layers.1.ffn.ffn.w1"));
    assert!(has("layers.2.moe.router", "layers.3.gate"));
    assert!(has("layers.2.moe.up", "layers.3.experts.{}.w1"));
    for (json, shortcut) in [(NANO_JSON, true), (FLASH_JSON, false)] {
        let mut p: serde_json::Value = serde_json::from_str(json).unwrap();
        p["mtp"] = serde_json::json!({"n_layers":1,"shortcut_moe":shortcut,"dsa":p["dsa"]});
        let mc = parse_mtp_config(&p.to_string(), [1, 64]).unwrap();
        assert_eq!(mc.shortcut_moe, shortcut);
    }
    for (shortcut_moe, rotated, host_emb) in [
        (true, false, false),
        (true, true, true),
        (false, false, false),
        (false, true, false),
    ] {
        let mut mc = mtp_config(&c);
        mc.shortcut_moe = shortcut_moe;
        let g = match (rotated, host_emb) {
            (true, true) => mtp_stepper_host_embed::<RotatedMoe>(&mc),
            (true, false) => mtp_stepper::<RotatedMoe>(&mc),
            (false, true) => mtp_stepper_host_embed::<Moe>(&mc),
            (false, false) => mtp_stepper::<Moe>(&mc),
        };
        covers(&g, &mtp_rules(&mc, rotated, !host_emb, &[]));
    }
}

#[test]
fn resolve_mistral_tensors() {
    const BARE: &str = "read_logit write_logit retention_logit A_log dt_bias router_biases .bias";
    let c = Config::mistral5_small();
    let g = stepper::<Moe>(&c);
    let rules = rules_with(&c, false, "tok_embeddings", &HashSet::new());
    let bare = |s: &str| BARE.split_whitespace().any(|b| s.ends_with(b));
    let mut slices = rule_slices(&g, &rules, Stored::F32, bare);
    let mut floats = HashMap::new();
    for s in &mut slices {
        floats.insert(s.name.clone(), vec![0.5; s.elements()]);
        if s.name.ends_with("_conv1d.weight") {
            s.shape = vec![s.shape[0], 1, s.shape[1]];
        }
    }
    let offer = FloatOffer { slices, floats };
    tessera_bundle_core::pins(&g, &offer, c.stack.layers, &[&rules]).unwrap();
    let (loaded, _) =
        tessera_bundle_core::pull_shared(&g, &offer, c.stack.layers, &[&rules], &|_| None).unwrap();
    assert_eq!(loaded.len(), g.weights.len());
}

#[test]
fn pruned_flash() {
    let mut p: serde_json::Value = serde_json::from_str(FLASH_JSON).unwrap();
    p["mxfp4_pruned_experts"] = serde_json::json!({
        "format":"ml5_mxfp4_pruned_v1","blocks":{"3":[[512,2560]],"9":[[512,1792]]}
    });
    let json = p.to_string();
    let c = parse_config(&json, [1, 64]).unwrap();
    assert_eq!(mtp_config(&c).blocks[0].routed_ffn, None);
    let g = stepper::<RotatedMoe>(&c);
    let rules = rules_with(&c, false, "tok_embeddings", &HashSet::new());
    for (id, layer, width) in [(3, 5, 2560), (9, 16, 1792), (24, 42, 7168)] {
        let up = format!("layers.{id}.moe.up");
        assert!(rules.contains(&(up.clone(), format!("layers.{layer}.experts.{{}}.w1"))));
        let w = g
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == up)
            .unwrap();
        assert_eq!(shape_of(&g, &w.ty.shape), [512, width, 1536]);
    }
    for bad in ["[256,128],[256,256]", "[511,1792]", "[512,1793]", "[512,0]"] {
        assert!(parse_config(&json.replace("[512,1792]", bad), [1, 64]).is_err());
    }
    assert!(parse_config(&json.replace("pruned_v1", "pruned_v2"), [1, 64]).is_err());
}

#[test]
fn mistral5_vision_loader() {
    use tessera_bundle_core::names::resolve;
    use tessera_bundle_core::testing::St;
    use tessera_testkit::Scratch;
    assert!(tessera_engine::registries::find(&VISION_LOADERS, "mistral5").is_some());
    for oh in [3072u64, 5632] {
        let mut vc = VisionConfig::mistral5_nano(0);
        vc.out_hidden = oh;
        let (g, rules) = (vision_program::<Linear>(&vc), vision_rules(&vc));
        covers(&g, &rules);
        let mut sl = rule_slices(&g, &rules, Stored::BF16, |_| false);
        sl[0].shape = vec![2048, 3, 14, 14];
        assert_eq!(resolve(&g, &sl, &[&rules]).unwrap().len(), 276);
    }
    let sm = VisionConfig::small();
    let (sg, sr, hid) = (
        vision_program::<Linear>(&sm),
        vision_rules(&sm),
        sm.out_hidden as usize,
    );
    let mut vj: serde_json::Value = serde_json::from_str(NANO_JSON).unwrap();
    vj["dim"] = serde_json::json!(sm.out_hidden);
    vj["vision_encoder"] = serde_json::json!({"hidden_size":sm.hidden,"num_channels":3,"image_size":64,"max_image_size":64,"patch_size":4,"rope_theta":10000.0,"intermediate_size":sm.intermediate,"num_hidden_layers":sm.depth,"num_attention_heads":sm.heads,"mm_projector_id":"patch_merge","spatial_merge_size":2,"add_pre_mm_projector_layer_norm":true,"adapter_bias":false,"projector_gelu_tanh_approximate":true,"image_token_id":10,"image_break_token_id":12,"image_end_token_id":13});
    let vis_json = vj.to_string();
    let mut emb = vec![0.0f32; 16 * hid];
    for c in 0..hid {
        (emb[12 * hid + c], emb[13 * hid + c]) = (12.5 + c as f32, 13.75 - c as f32);
    }
    let write_vis = |path: &std::path::Path, key: Option<&str>| {
        let mut st = St::default();
        for s in rule_slices(&sg, &sr, Stored::F32, |_| false) {
            let sh = if s.name.contains("patch_conv") {
                vec![32, 3, 4, 4]
            } else {
                s.shape
            };
            st.f32(&s.name, &sh, &vec![0.25; sh.iter().product()]);
        }
        if let Some(k) = key {
            st.f32(k, &[16, hid], &emb);
        }
        st.write(path);
    };
    let (d1, d2) = (Scratch::new("m5-vis-1"), Scratch::new("m5-vis-2"));
    write_vis(&d1.join("model.safetensors"), Some("tok_embeddings.weight"));
    let mut st2 = St::default();
    st2.f32("mm_embeddings.tok_embeddings.weight", &[16, hid], &emb);
    st2.write(&d2.join("model.safetensors"));
    write_vis(&d2.join("exlr8-extra-vision.safetensors"), None);
    let ov = Overrides::default();
    let mut off = Overrides::default();
    off.set_vision_path("off".into());
    let mut cap = Overrides::default();
    cap.set_vision_max_tokens(16);
    assert!(!has_vision(&d1, NANO_JSON, None, &ov).unwrap());
    assert!(has_vision(&d1, &vis_json, None, &ov).unwrap());
    assert!(!has_vision(&d1, &vis_json, None, &off).unwrap());
    for (dir, overrides, max_m, side) in [(&*d1, &cap, 16, false), (&*d2, &ov, 64, true)] {
        let ask = Ask {
            dir,
            manifest: None,
            json: &vis_json,
            sizes: [1, 64],
            user: &[],
            steps: tessera_engine::Steps::Plain,
            taps: &[],
            overrides,
        };
        let d = vision(&ask).unwrap().unwrap();
        let ld = load_vision(&d).unwrap();
        assert_eq!(
            (d.kind, d.image_token, d.max_merged),
            ("mistral5", 10, max_m)
        );
        assert_eq!(d.vision_path.is_some(), side);
        assert_eq!(ld.weights.len(), sg.weights.len());
        assert_eq!(ld.newline.as_deref(), Some(&emb[12 * hid..13 * hid]));
        assert_eq!(ld.pos_embed.as_deref(), Some(&emb[13 * hid..14 * hid]));
    }
}
