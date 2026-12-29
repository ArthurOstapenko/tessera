use super::*;
use tessera_bundle_core::names;
use tessera_bundle_core::testing::{St, rule_slices, slice};
use tessera_checkpoint::Stored;

const HY4: &str = r#"{"model_type":"hy_v4_flash","architectures":["HYV4FlashForConditionalGeneration"],"text_config":{"vocab_size":120832,"hidden_size":3072,"num_hidden_layers":4,"num_attention_heads":32,"swa_num_attention_heads":64,"v_head_dim":256,"qk_nope_head_dim":192,"qk_rope_head_dim":64,"q_lora_rank":1024,"kv_lora_rank":512,"intermediate_size":13824,"moe_intermediate_size":1536,"routed_expert_hidden_size":1536,"n_routed_experts":512,"num_experts_per_tok":16,"routed_scaling_factor":3.998,"swiglu_limit":10.0,"first_k_dense_replace":1,"sliding_window":512,"swa_pattern":[0,0,1,1],"hc_mult":4,"hc_eps":1e-6,"hc_magnitude":2.0,"rms_norm_eps":1e-5,"hidden_act":"silu","attention_bias":false,"rope_parameters":{"deepseek_sparse_attention":{"rope_theta":10000000},"sliding_attention":{"rope_theta":10000}}}}"#;

#[test]
fn parses_hy4_config() {
    let cfg = parse_config(HY4, [1, 16]).unwrap();
    let head = (cfg.stack.vocab, cfg.stack.heads, cfg.swa_heads);
    assert_eq!(head, (120_832, 32, 64));
    let swa = (cfg.swa_pattern, cfg.swiglu_limit);
    assert_eq!(swa, (vec![false, false, true, true], Some(10.0)));
    assert!(tessera_bundle_core::arch::find("hy4").is_some());
    let full = r#"{"model_type":"hy_v4_vl","architectures":["HYV4VLForConditionalGeneration"],"vocab_size":32,"hidden_size":256,"num_hidden_layers":3,"num_attention_heads":4,"v_head_dim":8,"qk_nope_head_dim":4,"qk_rope_head_dim":4,"q_lora_rank":8,"kv_lora_rank":8,"intermediate_size":256,"moe_intermediate_size":128,"n_routed_experts":4,"num_experts_per_tok":2,"routed_scaling_factor":2.827,"swiglu_limit":10.0,"first_k_dense_replace":1,"hc_mult":4,"hc_eps":1e-6,"hc_magnitude":2.0,"rms_norm_eps":1e-5,"hidden_act":"silu","attention_bias":false,"index_n_heads":2,"index_head_dim":8,"index_topk":4,"indexer_types":["full","full","shared"],"rope_parameters":{"rope_theta":10000000,"mrope_section":[12,10,10]}}"#;
    assert_eq!(tessera_bundle_core::arch::spot(full).unwrap().name, "hy4");
    let fcfg = parse_config(full, [2, 16]).unwrap();
    assert!(!fcfg.latent_moe && !fcfg.post_proj_norm && !fcfg.post_fc2_norm);
    let (g, r) = (program::<RotatedLatent>(&fcfg), rules(&fcfg, true));
    let n = names::resolve(&g, &slices_for(&g, &r), &[&r])
        .unwrap()
        .len();
    assert_eq!(n, g.weights.len());
}

fn slices_for(g: &tessera_engine::Graph, r: &[Rule]) -> Vec<tessera_checkpoint::Slice> {
    const BARE: &str = "bias .su .sv signs_in signs_out hc_base hc_scale sink_param intra_group_ape pre_gamma hc_scales lookup_table";
    rule_slices(g, r, Stored::F32, |s| {
        BARE.split_whitespace().any(|b| s.ends_with(b)) || s.contains("unified_per_hc_scales")
    })
}

#[test]
fn sparse_rules_resolve() {
    let mut cfg = Config::hy4_small_sparse();
    (cfg.stack.hidden, cfg.stack.ffn, cfg.routed_hidden) = (256, 128, 128);
    cfg.engram = Some(tessera_engine::hy4::Engram {
        layers: vec![1],
        heads: 2,
        head_dim: 4,
        tables: <_>::default(),
    });
    let (g, r) = (program::<RotatedLatent>(&cfg), rules(&cfg, true));
    let mut slices = slices_for(&g, &r);
    slices.retain(|s| !s.name.contains(".key_projs.") || s.name.ends_with(".bias"));
    for e in 0..4usize {
        let n = format!("model.layers.1.engram_layer.key_projs.{e}.weight");
        slices.push(slice(n, [256, 8], Stored::F32));
    }
    let claims = names::resolve(&g, &slices, &[&r]).unwrap();
    let is_kw = |c: &names::Claim| c.parts.first().is_some_and(|p| p.contains("key_projs.0.w"));
    let ki = claims.iter().position(is_kw).unwrap();
    assert_eq!((claims.len(), claims[ki].parts.len()), (g.weights.len(), 4));
}

#[test]
fn vision_path_override_validated() {
    let root = tessera_testkit::Scratch::new("hy4-vis");
    let (model_dir, external) = (root.join("model"), root.join("external"));
    std::fs::create_dir_all(&model_dir).unwrap();
    let write_st = |name: &str, tensor: &str| {
        let path = external.join(name);
        St::default().zeros(tensor, "F32", &[2]).write(&path);
        path
    };
    let good = write_st("custom-hy4-vis.safetensors", VISION_PATCH);
    let bad = write_st("wrong.safetensors", "other.weight");
    let mut ov = tessera_bundle_core::Overrides::default();
    assert!(vis(&model_dir, None, &ov).unwrap().is_none());
    ov.set_vision_path(good.clone());
    assert_eq!(vis(&model_dir, None, &ov).unwrap().unwrap().0, Some(good));
    ov.set_vision_path(bad);
    assert!(vis(&model_dir, None, &ov).is_err());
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

#[test]
fn kfly_taps_checked() {
    let dir = tessera_testkit::Scratch::new("kfly-taps");
    let mut st = St::default();
    st.meta(serde_json::json!({"mode": "hid", "tap_layers": "3,x"}));
    st.zeros("kfly.w", "F32", &[1])
        .write(&dir.join("kfly-meld.safetensors"));
    assert!(read_kfly_sidecar(&dir, "1").is_err());
}
