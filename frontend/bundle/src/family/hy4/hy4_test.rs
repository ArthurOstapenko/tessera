use super::*;

const HY4: &str = r#"{"model_type":"hy_v4_flash","architectures":["HYV4FlashForConditionalGeneration"],"text_config":{"vocab_size":120832,"hidden_size":3072,"num_hidden_layers":4,"num_attention_heads":32,"swa_num_attention_heads":64,"v_head_dim":256,"qk_nope_head_dim":192,"qk_rope_head_dim":64,"q_lora_rank":1024,"kv_lora_rank":512,"intermediate_size":13824,"moe_intermediate_size":1536,"routed_expert_hidden_size":1536,"n_routed_experts":512,"num_experts_per_tok":16,"routed_scaling_factor":3.998,"swiglu_limit":10.0,"first_k_dense_replace":1,"sliding_window":512,"swa_pattern":[0,0,1,1],"hc_mult":4,"hc_eps":1e-6,"hc_magnitude":2.0,"rms_norm_eps":1e-5,"hidden_act":"silu","attention_bias":false,"rope_parameters":{"deepseek_sparse_attention":{"rope_theta":10000000},"sliding_attention":{"rope_theta":10000}}}}"#;

#[test]
fn parses_hy4_config() {
    let json = HY4;
    let cfg = parse_config(json, [1, 16]).unwrap();
    assert_eq!(
        (cfg.stack.vocab, cfg.stack.heads, cfg.swa_heads),
        (120_832, 32, 64)
    );
    assert_eq!(
        (cfg.swa_pattern, cfg.swiglu_limit),
        (vec![false, false, true, true], Some(10.0))
    );
    assert!(crate::arch::find("hy4").is_some());
    let full = r#"{"model_type":"hy_v4_vl","architectures":["HYV4VLForConditionalGeneration"],"vocab_size":32,"hidden_size":256,"num_hidden_layers":3,"num_attention_heads":4,"v_head_dim":8,"qk_nope_head_dim":4,"qk_rope_head_dim":4,"q_lora_rank":8,"kv_lora_rank":8,"intermediate_size":256,"moe_intermediate_size":128,"n_routed_experts":4,"num_experts_per_tok":2,"routed_scaling_factor":2.827,"swiglu_limit":10.0,"first_k_dense_replace":1,"hc_mult":4,"hc_eps":1e-6,"hc_magnitude":2.0,"rms_norm_eps":1e-5,"hidden_act":"silu","attention_bias":false,"index_n_heads":2,"index_head_dim":8,"index_topk":4,"indexer_types":["full","full","shared"],"rope_parameters":{"rope_theta":10000000,"mrope_section":[12,10,10]}}"#;
    assert_eq!(crate::arch::spot(full).unwrap().name, "hy4");
    let fcfg = parse_config(full, [2, 16]).unwrap();
    assert!(!fcfg.latent_moe && !fcfg.post_proj_norm && !fcfg.post_fc2_norm);
    let (g, r) = (program::<RotatedLatent>(&fcfg), rules(&fcfg, true));
    assert_eq!(
        crate::names::resolve(&g, &slices_for(&g, &r), &[&r])
            .unwrap()
            .len(),
        g.weights.len()
    );
}

fn slices_for(g: &tessera_engine::Graph, r: &[Rule]) -> Vec<tessera_checkpoint::Slice> {
    use tessera_checkpoint::{Slice, Stored};
    const BARE: &str = "bias .su .sv signs_in signs_out hc_base hc_scale sink_param intra_group_ape pre_gamma hc_scales lookup_table";
    let ax = |e: &tessera_engine::DimExpr| e.value(&g.dims, &|_| None).unwrap() as usize;
    let mut out = Vec::new();
    for w in &g.weights {
        let p = tessera_engine::PathSeg::dotted(&w.path);
        let (_, stem) = r
            .iter()
            .find(|(k, _)| *k == p)
            .unwrap_or_else(|| panic!("{p}"));
        let shape: Vec<usize> = w.ty.shape.0.iter().map(ax).collect();
        if stem.contains("{}") {
            for i in 0..shape[0] {
                let name = format!("{}.weight", stem.replace("{}", &i.to_string()));
                out.push(Slice {
                    name,
                    shape: shape[1..].to_vec(),
                    stored: Stored::F32,
                });
            }
            continue;
        }
        let bare = BARE.split_whitespace().any(|b| stem.ends_with(b))
            || stem.contains("unified_per_hc_scales");
        let name = if bare {
            stem.clone()
        } else {
            format!("{stem}.weight")
        };
        out.push(Slice {
            name,
            shape,
            stored: Stored::F32,
        });
    }
    out
}

#[test]
fn sparse_rules_resolve() {
    let mut cfg = Config::hy4_small_sparse();
    (cfg.stack.hidden, cfg.stack.ffn, cfg.routed_hidden) = (256, 128, 128);
    cfg.engram = Some(tessera_engine::hy4::Engram {
        layers: vec![1],
        heads: 2,
        head_dim: 4,
        tables: Default::default(),
    });
    let (g, r) = (program::<RotatedLatent>(&cfg), rules(&cfg, true));
    assert_eq!(
        crate::names::resolve(&g, &slices_for(&g, &r), &[&r])
            .unwrap()
            .len(),
        g.weights.len()
    );
}

#[test]
fn vision_path_override_validated() {
    let root = tessera_testkit::scratch(&format!("hy4-vis-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (model_dir, external) = (root.join("model"), root.join("external"));
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::create_dir_all(&external).unwrap();
    let write_st = |name: &str, tensor: &str| {
        let hdr = format!(r#"{{"{tensor}":{{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}}}"#);
        let mut b = (hdr.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(hdr.as_bytes());
        b.extend_from_slice(&[0u8; 8]);
        let path = external.join(name);
        std::fs::write(&path, b).unwrap();
        path
    };
    let good = write_st("custom-hy4-vis.safetensors", VISION_PATCH);
    let bad = write_st("wrong.safetensors", "other.weight");
    let mut ov = crate::Overrides::default();
    assert!(vis(&model_dir, None, &ov).unwrap().is_none());
    ov.set_vision_path(good.clone());
    assert_eq!(vis(&model_dir, None, &ov).unwrap().unwrap().0, Some(good));
    ov.set_vision_path(bad);
    assert!(vis(&model_dir, None, &ov).is_err());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn engram_keys_split() {
    let mut v: serde_json::Value = serde_json::from_str(HY4).unwrap();
    v["engram_layer_ids"] = serde_json::json!([2]);
    let tc = &mut v["text_config"];
    tc["engram_layer_head_vocab_sizes"] = serde_json::json!({"2": [vec![5; 8], vec![7; 8]]});
    (tc["engram_seed"], tc["engram_pad_id"]) = (9.into(), 3.into());
    let cfg = parse_config(&v.to_string(), [1, 16]).unwrap();
    let plan = parse_engram_plan(cfg.engram.as_ref().unwrap()).unwrap();
    let rows: Vec<_> = plan
        .tables
        .iter()
        .map(|t| (t.layer_id, t.total_rows))
        .collect();
    assert_eq!((rows, plan.seed, plan.pad_token), (vec![(2, 96)], 9, 3));
    v["text_config"]["engram_fp8_embedding"] = false.into();
    let cfg = parse_config(&v.to_string(), [1, 16]).unwrap();
    let err = parse_engram_plan(cfg.engram.as_ref().unwrap())
        .err()
        .unwrap();
    assert!(err.contains("engram_fp8_embedding"), "{err}");
}
