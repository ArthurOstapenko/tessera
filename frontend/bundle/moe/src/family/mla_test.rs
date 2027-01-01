use super::mla::{
    config, glm53_max_merged, host_embed, rules, validate_vision_slices_for, vision_image_token,
    vision_rules, vision_spec,
};
use tessera_bundle_core::arch::spot;
use tessera_bundle_core::names::resolve;
use tessera_bundle_core::testing::{St, shape_of, slice};
use tessera_checkpoint::{Slice, Stored};
use tessera_engine::glm53_vision::{Config as VisionConfig, vision_program};
use tessera_engine::mla::{Config as MlaConfig, Moe, RotatedMoe, program, stepper};
use tessera_engine::{Linear, PathSeg, PleStore, Role};

fn released_slices(out_hidden: usize, merger: usize) -> Vec<Slice> {
    let s = |name: String, shape: Vec<usize>| slice(name, shape, Stored::F32);
    let top: [(&str, Vec<usize>); 12] = [
        ("patch_embed.proj.weight", vec![1024, 3, 2, 14, 14]),
        ("patch_embed.proj.bias", vec![1024]),
        ("post_layernorm.weight", vec![1024]),
        ("downsample.weight", vec![merger, 1024, 2, 2]),
        ("downsample.bias", vec![merger]),
        ("merger.proj.weight", vec![merger, merger]),
        ("merger.post_projection_norm.weight", vec![merger]),
        ("merger.post_projection_norm.bias", vec![merger]),
        ("merger.gate_proj.weight", vec![10_240, merger]),
        ("merger.up_proj.weight", vec![10_240, merger]),
        ("merger.down_proj.weight", vec![out_hidden, 10_240]),
        ("row_break_embed", vec![1, out_hidden]),
    ];
    let mut out: Vec<Slice> = top
        .into_iter()
        .map(|(k, sh)| s(format!("model.visual.{k}"), sh))
        .collect();
    for l in 0..24 {
        for (name, shape) in [
            ("norm1.weight", vec![1024]),
            ("attn.qkv.weight", vec![3072, 1024]),
            ("attn.qkv.bias", vec![3072]),
            ("attn.q_norm.weight", vec![64]),
            ("attn.k_norm.weight", vec![64]),
            ("attn.proj.weight", vec![1024, 1024]),
            ("attn.proj.bias", vec![1024]),
            ("norm2.weight", vec![1024]),
            ("mlp.gate_proj.weight", vec![4096, 1024]),
            ("mlp.gate_proj.bias", vec![4096]),
            ("mlp.up_proj.weight", vec![4096, 1024]),
            ("mlp.up_proj.bias", vec![4096]),
            ("mlp.down_proj.weight", vec![1024, 4096]),
            ("mlp.down_proj.bias", vec![1024]),
        ] {
            out.push(s(format!("model.visual.blocks.{l}.{name}"), shape));
        }
    }
    out
}

#[test]
fn glm_vision_rules_resolve() {
    let slices = released_slices(6144, 4096);
    let mut flash = released_slices(4096, 4096);
    assert_eq!(slices.len(), 348);
    assert!(validate_vision_slices_for(&flash, 6144, true).is_err());
    assert!(validate_vision_slices_for(&slices[..347], 6144, true).is_err());
    assert!(validate_vision_slices_for(&flash, 4096, false).is_err());
    let row = "model.visual.row_break_embed";
    flash.retain(|s| s.name != row);
    assert!(validate_vision_slices_for(&flash, 6144, false).is_err());
    let mut looped = released_slices(6144, 6144);
    looped.retain(|s| s.name != row);
    for (cfg, side, has_row) in [
        (VisionConfig::glm53(64), slices, true),
        (VisionConfig::glm53f(64), flash, false),
        (VisionConfig::glm54(64), looped, false),
    ] {
        validate_vision_slices_for(&side, cfg.out_hidden, has_row).unwrap();
        let g = vision_program::<Linear>(&cfg);
        let claims = resolve(&g, &side, &[&vision_rules(cfg.depth)]).unwrap();
        assert_eq!(claims.len(), 347);
        assert!(claims.iter().all(|c| c.name != row));
    }
    assert_eq!(vision_image_token(CONFIG).unwrap(), 154_854);
    let custom = r#"{"image_token_id": 154855}"#;
    assert_eq!(vision_image_token(custom).unwrap(), 154_855);
    assert!(vision_image_token(r#"{"image_token_id": "bad"}"#).is_err());
}

#[test]
fn mla_host_embed_table() {
    let mut cfg = MlaConfig::deepseek_small();
    (cfg.stack.vocab, cfg.stack.hidden) = (4, 8);
    let dir = tessera_testkit::Scratch::new("mla-emb");
    St::default()
        .f32(
            "model.language_model.embed_tokens.weight",
            &[4, 8],
            &[1.0; 32],
        )
        .f32("model.embed_tokens.weight", &[4, 8], &[2.0; 32])
        .write(&dir.join("model.safetensors"));
    let ple = host_embed(&dir, None, None, &[], &cfg).unwrap().unwrap();
    assert_eq!(
        PleStore::open(ple)
            .unwrap()
            .fill_tokens(&[0], 1)
            .unwrap()
            .floats()
            .unwrap(),
        &[2.0f32; 8]
    );
    cfg.stack.vocab = 5;
    assert!(host_embed(&dir, None, None, &[], &cfg).unwrap().is_none());
}

/// Two layers, one routed with two experts, both indexing.
const CONFIG: &str = r#"{
  "vocab_size": 64, "hidden_size": 128, "num_hidden_layers": 2,
  "num_attention_heads": 2, "q_lora_rank": 32, "kv_lora_rank": 32,
  "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 32,
  "intermediate_size": 128, "moe_intermediate_size": 128,
  "n_routed_experts": 2, "num_experts_per_tok": 2, "first_k_dense_replace": 1,
  "routed_scaling_factor": 2.5, "rope_parameters": {"rope_theta": 8000000},
  "rms_norm_eps": 1e-5, "index_n_heads": 2, "index_head_dim": 32,
  "index_topk": 4, "index_topk_freq": 1
}"#;

/// Every weight finds the slice an exlr8 release names.
#[test]
fn rotated_names_resolve() {
    let c = config(CONFIG, 1, 8).unwrap();
    assert!(c.index.unwrap().rope_interleave);
    let all_moe = CONFIG.replace(r#"dense_replace": 1"#, r#"dense_replace": 0"#);
    let freq = |f| config(&all_moe.replace(r#"freq": 1"#, f), 1, 8);
    assert_eq!(freq(r#"freq": 0"#).unwrap().index.unwrap().every, 1);
    assert!(freq(r#"freq": 2"#).is_err());
    let split = CONFIG.replace(
        r#""index_topk_freq": 1"#,
        r#""index_topk_freq": 1, "indexer_rope_interleave": false"#,
    );
    assert!(!config(&split, 1, 8).unwrap().index.unwrap().rope_interleave);
    let g = program::<RotatedMoe>(&c);
    let rules = rules(&c, true);
    let mut slices = Vec::new();
    for w in &g.weights {
        let seg = |s: &PathSeg| match s {
            PathSeg::Field(f) => f.clone(),
            PathSeg::Index(i) => i.to_string(),
        };
        let mut path: Vec<String> = w.path.iter().map(seg).collect();
        let part = path
            .last()
            .filter(|p| ["w", "suh", "svh"].contains(&p.as_str()))
            .cloned();
        if part.is_some() {
            path.pop();
        }
        let (_, stem) = rules.iter().find(|(p, _)| *p == path.join(".")).unwrap();
        let bare = ["bias", ".su", ".sv", "signs_in", "signs_out"];
        let name = match part.as_deref() {
            Some("w") => format!("{stem}.codes"),
            Some(end) => format!("{stem}.{end}"),
            None if bare.iter().any(|b| stem.ends_with(b)) => stem.clone(),
            None => format!("{stem}.weight"),
        };
        slices.push(slice(name, shape_of(&g, &w.ty.shape), Stored::F32));
    }
    let claims = resolve(&g, &slices, &[&rules]).unwrap();
    assert_eq!(claims.len(), g.weights.len());
    let at = "model.layers.1.mlp.";
    assert!(
        slices
            .iter()
            .any(|s| s.name == format!("{at}experts.down.su"))
    );
    assert!(
        slices
            .iter()
            .any(|s| s.name == format!("{at}shared_experts.up_proj.weight"))
    );
}

/// Known kinds load with tables. Others detect, then fail.
#[test]
fn rope_scaling_kinds() {
    let plain = CONFIG.replace(
        r#", "index_n_heads": 2, "index_head_dim": 32,
  "index_topk": 4, "index_topk_freq": 1"#,
        "",
    );
    let with = |base: &str, extra: &str| base.replacen('{', &format!("{{{extra},"), 1);
    let yarn = r#""rope_scaling": {"type": "yarn", "factor": 40, "mscale": 1.0,
        "mscale_all_dim": 1.0, "original_max_position_embeddings": 4096}"#;
    let c = config(&with(&plain, yarn), 1, 8).unwrap();
    let r = c.rope_scale.as_ref().unwrap();
    assert!((r.score - (0.1 * 40f32.ln() + 1.0).powi(2)).abs() < 1e-6);
    let rules = rules(&c, false);
    let tables = program::<Moe>(&c).weights.into_iter().filter(|w| {
        let first = w.path.first();
        matches!(first, Some(PathSeg::Field(f)) if f == "rope_tables")
    });
    assert_eq!(tables.count(), 2);
    for path in ["rope_tables.0", "rope_tables.1"] {
        assert!(rules.iter().any(|(p, _)| p == path), "{path}");
    }
    for extra in [
        r#""rope_scaling": {"type": "longrope", "factor": 40}"#,
        r#""rope_scaling": {"factor": 2.0}"#,
    ] {
        let json = with(&plain, extra);
        assert_eq!(spot(&json).unwrap().name, "mla");
        let err = config(&json, 1, 8).err().unwrap().to_string();
        assert!(err.contains("rope"), "{err}");
    }
    assert!(config(&with(CONFIG, yarn), 1, 8).is_err());
    for extra in [
        r#""rope_scaling": null"#,
        r#""rope_scaling": {"rope_type": "default"}"#,
    ] {
        assert!(
            config(&with(CONFIG, extra), 1, 8)
                .unwrap()
                .rope_scale
                .is_none()
        );
    }
}

#[test]
fn glm53f_multimodal_inputs() {
    let text = tessera_engine::glm53f::Config::glm53f(1, 2048);
    let mut vis = text.clone();
    vis.multimodal = true;
    let g_text = tessera_engine::glm53f::stepper::<tessera_engine::glm53f::Rotated>(&text);
    let g_vis = tessera_engine::glm53f::stepper::<tessera_engine::glm53f::Rotated>(&vis);
    assert_eq!(
        g_vis.entries[0].inputs.len(),
        g_text.entries[0].inputs.len() + 2
    );
    let mut small = tessera_engine::glm53f::Config::glm53f_small();
    small.multimodal = true;
    let p = tessera_engine::glm53f::program::<tessera_engine::glm53f::Plain>(&small);
    assert_eq!(p.entries[0].inputs.len(), 4);
}

/// A small `glm_loop` config. `rope` extends `rope_parameters`.
fn loop_json(hidden: u64, rope: &str) -> String {
    format!(
        r#"{{"model_type": "glm_loop", "text_config": {{
        "vocab_size": 64, "hidden_size": {hidden}, "num_hidden_layers": 4,
        "num_attention_heads": 2, "q_lora_rank": 32, "kv_lora_rank": 32,
        "qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 32,
        "intermediate_size": 128, "moe_intermediate_size": 128,
        "n_routed_experts": 2, "num_experts_per_tok": 2, "first_k_dense_replace": 1,
        "routed_scaling_factor": 2.5, "rope_parameters": {{"rope_theta": 8000000{rope}}},
        "rms_norm_eps": 1e-5, "index_n_heads": 2, "index_head_dim": 32,
        "index_topk": 4, "indexer_rope_interleave": true,
        "indexer_types": ["full", "shared", "full", "shared"],
        "loop_prelude_layers": 1, "loop_layers": 2, "loop_cycles": 2,
        "loop_coda_layers": 1, "loop_swa_window": 4}}}}"#
    )
}

#[test]
fn glm_loop_rules() {
    let json = &loop_json(128, "");
    assert_eq!(spot(json).unwrap().name, "mla");
    let c = config(json, 1, 16).unwrap();
    let lp = c.looped.expect("loop config");
    assert_eq!(
        (lp.prelude, lp.layers, lp.cycles, lp.coda, lp.swa_window),
        (1, 2, 2, 1, 4)
    );
    assert_eq!(c.index.unwrap().every, 2);
    let g = program::<Moe>(&c);
    let rs = rules(&c, false);
    let mut slices = Vec::new();
    for w in &g.weights {
        let path = PathSeg::dotted(&w.path);
        let (_, stem) = rs.iter().find(|(p, _)| *p == path).expect(&path);
        let shape = shape_of(&g, &w.ty.shape);
        if stem.contains("{}") {
            for e in 0..shape[0] {
                let name = format!("{}.weight", stem.replace("{}", &e.to_string()));
                slices.push(slice(name, shape[1..].to_vec(), Stored::F32));
            }
        } else {
            let name = if stem.ends_with("bias") {
                stem.clone()
            } else {
                format!("{stem}.weight")
            };
            slices.push(slice(name, shape, Stored::F32));
        }
    }
    let claims = resolve(&g, &slices, &[&rs]).unwrap();
    assert_eq!(claims.len(), g.weights.len());
    for key in [
        "loop_region_gate_1_0.weight",
        "loop_region_gate_1_1.bias",
        "model.language_model.embed_tokens.weight",
    ] {
        assert!(slices.iter().any(|s| s.name == key), "{key}");
    }
}

/// GLM-5.4 reads M-RoPE sections. Images need `--vision-path`.
#[test]
fn glm54_vision() {
    let json = |sections: &str| loop_json(6144, &format!(r#", "mrope_section": {sections}"#));
    assert!(config(&json("[2, 3, 4]"), 1, 16).is_err());
    let mut c = config(&json("[2, 3, 3]"), 1, 16).unwrap();
    assert_eq!(c.mrope, Some([2, 3, 3]));
    let root = tessera_testkit::Scratch::new("glm54-vis");
    let mut ov = tessera_bundle_core::Overrides::default();
    assert!(vision_spec(&c, &root, None, &ov).unwrap().is_none());
    ov.set_vision_path("off".into());
    assert!(vision_spec(&c, &root, None, &ov).unwrap().is_none());
    ov.set_vision_path("auto".into());
    assert!(vision_spec(&c, &root, None, &ov).is_err());
    assert_eq!(glm53_max_merged(&ov).unwrap(), 8_000);
    for (n, ok) in [(4_000, true), (15, false), (8_001, false)] {
        ov.set_vision_max_tokens(n);
        assert_eq!(glm53_max_merged(&ov).ok(), ok.then_some(n));
    }
    let graphs = |c: &MlaConfig| [stepper::<Moe>(c), program::<Moe>(c)];
    let roles = |g: &tessera_engine::Graph| -> Vec<Role> {
        g.entries[0].inputs.iter().map(|p| p.role).collect()
    };
    let text = graphs(&c);
    c.multimodal = true;
    let vis = graphs(&c);
    assert!(text.iter().all(|g| !roles(g).contains(&Role::Mrope)));
    assert_eq!(roles(&vis[0]).len(), roles(&text[0]).len() + 3);
    assert_eq!(roles(&vis[1])[2], Role::Mrope);
}

/// `n_group` and `topk_group` reach the router. Bad pairs fail.
#[test]
fn group_routing_keys() {
    let with = |extra: &str| CONFIG.replacen('{', &format!("{{{extra},"), 1);
    let c = config(&with(r#""n_group": 2, "topk_group": 1"#), 1, 8).unwrap();
    assert_eq!((c.groups, c.keep_groups), (2, 1));
    for bad in [
        r#""n_group": 2"#,
        r#""n_group": 2, "topk_group": 3"#,
        r#""n_group": 4, "topk_group": 1"#,
    ] {
        assert!(config(&with(bad), 1, 8).is_err(), "{bad}");
    }
}
