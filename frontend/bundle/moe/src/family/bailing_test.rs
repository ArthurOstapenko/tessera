use super::bailing::{parse_config, rules};
use std::collections::HashSet;
use tessera_bundle_core::arch::spot;
use tessera_bundle_core::testing::{St, rule_slices};
use tessera_checkpoint::Stored;
use tessera_engine::PathSeg;
use tessera_engine::bailing::{Config, Moe, RotatedMoe, stepper};

/// Ling-3.2-Flash `config.json`, vision and quantization keys dropped.
const SAMPLE: &str = r#"{"model_type":"bailing_moe_v3_vl","architectures":["BailingMoeV3VLForConditionalGeneration"],"tie_word_embeddings":false,"text_config":{"model_type":"bailing_hybrid","image_patch_token":157157,"video_patch_token":156909,"image_start_token":157158,"video_start_token":157160,"num_hidden_layers":72,"hidden_size":4096,"intermediate_size":10240,"eos_token_id":156895,"pad_token_id":156892,"first_k_dense_replace":4,"max_position_embeddings":262144,"moe_intermediate_size":1280,"num_experts_per_tok":8,"num_attention_heads":64,"q_lora_rank":1536,"kv_lora_rank":512,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"num_experts":512,"num_key_value_heads":64,"rope_theta":6000000,"mrope_section":[8,12,12],"rms_norm_eps":1e-06,"head_dim":128,"vocab_size":157184,"partial_rotary_factor":0.5,"router_dtype":"fp32","moe_router_enable_expert_bias":true,"routed_scaling_factor":2.5,"n_group":8,"topk_group":4,"use_qk_norm":true,"score_function":"sigmoid","moe_shared_expert_intermediate_size":1280,"layer_group_size":8,"num_kv_heads_for_linear_attn":0,"group_norm_size":1,"linear_silu":true,"rotary_dim":64,"use_mla_nope":false,"short_conv_kernel_size":4,"use_nGPT":false,"scale_router_input":false,"value_norm":false,"up_proj_norm":false,"gated_attention_proj_granularity_type":"head_wise","no_kda_lora":true,"use_kda_lora":false,"kda_safe_gate":true,"kda_lower_bound":-5,"norm_topk_prob":true,"expert_swiglu_limit_list":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,10,10,10,10,10,10,10],"share_expert_swiglu_limit_list":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,10,10,10,10,10,10,10,10]}}"#;

#[test]
fn spot_and_parse() {
    assert_eq!(spot(SAMPLE).unwrap().name, "bailing");
    let g = parse_config(SAMPLE, [4, 64]).unwrap();
    let w = Config::ling32_flash(4, 64);
    let f = |c: &Config| [c.base.route_scale, c.base.rope_theta, c.gate_lower_bound];
    assert_eq!((g.dims(), f(&g), &g.layers), (w.dims(), f(&w), &w.layers));
    assert_eq!((g.limits, g.shared_limits), (w.limits, w.shared_limits));
    for (key, bad) in [
        ("rope_scaling", r#"{"type":"yarn"}"#),
        ("rope_interleave", "false"),
        ("num_shared_experts", "2"),
    ] {
        let json = SAMPLE.replace("\"rope_theta\"", &format!("\"{key}\":{bad},\"rope_theta\""));
        assert!(parse_config(&json, [4, 64]).is_err(), "{key}");
    }
}

#[test]
fn rules_cover_graphs() {
    let c = Config::small();
    for (rotated, g) in [
        (false, stepper::<Moe>(&c)),
        (true, stepper::<RotatedMoe>(&c)),
    ] {
        let mapped: HashSet<String> = rules(&c, rotated).into_iter().map(|(k, _)| k).collect();
        let paths: HashSet<String> = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
        assert_eq!(mapped, paths, "rotated={rotated}");
    }
    let r = rules(&parse_config(SAMPLE, [4, 64]).unwrap(), false);
    let has = |k: &str, v: &str| r.iter().any(|(a, b)| a == k && b == v);
    assert!(has("mla.0.o", "model.layers.7.attention.dense"));
    assert!(has("gate.8", "model.layers.71.attention.g_proj"));
    assert!(has("moe.0.router", "model.layers.4.mlp.gate"));
}

#[test]
fn ling33_config_schedule() {
    let sample = include_str!("bailing33.json");
    let mut c = parse_config(sample, [4, 64]).unwrap();
    let err = super::bailing::enable_tree_verify(&mut c).unwrap_err();
    assert_eq!(
        err.to_string(),
        "compressed Ling tree verification is not supported"
    );
    let want = Config::ling33_flash(4, 64);
    assert_eq!((c.dims(), c.layers), (want.dims(), want.layers));
    assert_eq!(&c.limits[64..72], &[Some(10.0); 8]);
    assert_eq!(&c.shared_limits[64..72], &[Some(10.0); 8]);
    assert_eq!(c.base.rope_theta, 20_000_000.0);
    let mut json: serde_json::Value = serde_json::from_str(sample).unwrap();
    for bad in [
        serde_json::json!([1, 0]),
        serde_json::json!(vec![2; 72]),
        serde_json::json!(0),
    ] {
        json["text_config"]["layer_group_size"] = bad;
        assert!(parse_config(&json.to_string(), [1, 16]).is_err());
    }
    assert!(parse_config(SAMPLE, [1, 16]).unwrap().index.is_none());
}

pub(super) fn checkpoint(json: &str) -> (tessera_testkit::Scratch, usize) {
    let c = parse_config(json, [1, 16]).unwrap();
    let g = stepper::<Moe>(&c);
    let rs = rules(&c, false);
    assert!(rs.iter().all(|(_, stem)| !stem.ends_with("kv_b_proj")));
    let slices = rule_slices(&g, &rs, Stored::BF16, |s| {
        s.ends_with(".w_kc") || s.ends_with(".w_vc") || s.ends_with(".wk_gate_ape")
    });
    let mut st = St::default();
    for mut s in slices {
        if s.name.ends_with(".w_kc") || s.name.ends_with(".w_vc") {
            s.shape = vec![2, s.shape[0] / 2, s.shape[1]];
        } else if s.name.ends_with(".indexer.k_norm.weight") {
            s.shape = vec![s.shape[1]];
            st.zeros(&s.name.replace(".weight", ".bias"), "BF16", &s.shape);
        }
        st.zeros(&s.name, "BF16", &s.shape);
    }
    for i in 0..333 {
        st.zeros(&format!("vision.{i}.weight"), "BF16", &[2, 2]);
    }
    let dir = tessera_testkit::Scratch::new("ling33-load");
    st.write(&dir.join("model.safetensors"));
    std::fs::write(dir.join("config.json"), json).unwrap();
    (dir, g.weights.len())
}

pub(super) fn check_native(graph: tessera_engine::Graph, weights: tessera_bundle_core::Weights) {
    let out = tessera_bundle_core::prepare_bundle(
        tessera_bundle_core::testing::bundle_of(graph, weights),
        Vec::new(),
        Some("mxint8"),
        None,
        &tessera_engine::Parts::even(1),
        tessera_engine::MoeShard::Tp,
    )
    .unwrap();
    let pins = out.pins.unwrap();
    let mut native = 0;
    assert!(
        out.graph
            .weights
            .iter()
            .any(|w| pins.form(&w.path).name() == "mxint8")
    );
    for w in &out.graph.weights {
        let path = PathSeg::dotted(&w.path);
        if path.starts_with("csa.")
            && (path.ends_with(".w_kc") || path.ends_with(".w_vc") || path.contains(".indexer."))
        {
            assert_eq!(pins.form(&w.path).name(), "bf16");
            native += 1;
        }
    }
    assert_eq!(native, 8);
}
