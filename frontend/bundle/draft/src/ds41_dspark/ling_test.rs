use super::{is_dspark, ling};
use serde_json::{Value, json};
use std::path::Path;
use tessera_bundle_core::Overrides;
use tessera_bundle_core::names::resolve;
use tessera_bundle_core::testing::{St, rule_slices};
use tessera_checkpoint::{Offer, Stored};
use tessera_engine::ds41::dspark::ling::stepper;
use tessera_engine::mla::Moe;
use tessera_testkit::Scratch;

fn sample() -> Value {
    let mut root: Value =
        serde_json::from_str(include_str!("../../../moe/src/family/bailing33.json")).unwrap();
    root["dspark_bundle_format"] = "namespaced_safetensors".into();
    root["dspark_bundle_version"] = 1.into();
    root["dspark_config"] = json!({
        "architectures":["LingV3ForCausalLMDSparkMLA"],"attention_type":"mla",
        "num_hidden_layers":3,"num_attention_heads":64,"num_target_layers":72,
        "target_layer_ids":[55,63,71],"first_k_dense_replace":0,"layer_group_size":1,
        "block_size":5,"mask_token_id":156894,"markov_rank":256,"markov_head_type":"vanilla",
        "confidence_head_with_markov":true,"confidence_head_pre_norm":true,
        "swa_window_size":2048,"num_experts":128,"num_experts_per_tok":4,
        "num_key_value_heads":64,"q_lora_rank":1536,"kv_lora_rank":512,
        "qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128
    });
    root
}

#[test]
fn ling_config() {
    let mut root = sample();
    let target = root.to_string();
    let parse = |r: &Value| ling::config(&r.to_string(), &target, [2, 4096]);
    let c = parse(&root).unwrap();
    assert_eq!(c.taps, [56, 64, 72]);
    assert_eq!((c.base.experts, c.base.top_k, c.base.groups), (128, 4, 1));
    assert_eq!((c.block, c.mask, c.rank, c.window), (5, 156894, 256, 2048));
    root["dspark_wide_block_size"] = 7.into();
    root["dspark_markov_shortlist"] = 64.into();
    let c = parse(&root).unwrap();
    assert!(c.shift && c.shortlist == Some(64));
    assert_eq!(c.wide, Some(7));
    for (key, value) in [
        ("target_layer_ids", json!([55, 63, 72])),
        ("confidence_head_pre_norm", json!(false)),
        ("block_size", json!(0)),
    ] {
        let mut bad = root.clone();
        bad["dspark_config"][key] = value;
        assert!(parse(&bad).is_err(), "{key}");
    }
}

#[test]
fn ling_manifests() {
    let tiers = ["dspark-k4", "dspark-k4p5", "dspark-k3"].map(String::from);
    let pick = |all: &[String]| ling::draft_manifest("{}", all);
    for name in &tiers {
        let json = json!({"dspark_manifest": name}).to_string();
        let explicit = ling::draft_manifest(&json, &tiers).unwrap();
        assert_eq!(explicit.as_ref(), Some(name));
        assert_eq!(pick(std::slice::from_ref(name)).unwrap(), explicit);
    }
    assert_eq!(pick(&tiers).unwrap().as_deref(), Some("dspark-k3"));
    assert!(pick(&tiers[..2]).is_err());
    assert!(ling::draft_manifest(r#"{"dspark_manifest":"bad"}"#, &tiers).is_err());
}

fn pack(dir: &Path, dense: &St) {
    dense.write(&dir.join("dense/exlr8-dense.safetensors"));
    let (mut index, mut codes) = (St::default(), St::default());
    index.zeros("signs.in", "I8", &[128]);
    index.zeros("signs.out", "I8", &[128]);
    let size = [4 * 128 * 128 * 3 / 8];
    for (p, a, b) in [
        ("gate", "su_block", "svh"),
        ("up", "su_block", "svh"),
        ("down", "sv_block", "suh"),
    ] {
        index.zeros(&format!("k3.{p}.{a}"), "F16", &[4, 1]);
        index.zeros(&format!("k3.{p}.{b}"), "F16", &[4, 128]);
        codes.zeros(&format!("trellis.{p}.pmul1x-f16"), "U8", &size);
    }
    index.write(&dir.join("experts/exlr8-layer-000.index.safetensors"));
    codes.write(&dir.join("experts/exlr8-layer-000.k3.safetensors"));
    let m = json!({"name":"dspark-k3","layers":{"0":{"gate":3,"up":3,"down":3}}});
    St::default()
        .meta(json!({"format":"exlr8-v4-manifest","manifest":m.to_string()}))
        .write(&dir.join("manifests/exlr8-manifest-dspark-k3.safetensors"));
}

fn small() -> String {
    let mut root = sample();
    let text = json!({"hidden_size":128,"vocab_size":64,"moe_intermediate_size":128,
        "moe_shared_expert_intermediate_size":128});
    let draft = json!({"mask_token_id":63,"num_experts":4,"num_hidden_layers":1,
        "num_attention_heads":2,"num_key_value_heads":2});
    for (part, small) in [("text_config", text), ("dspark_config", draft)] {
        for (k, v) in small.as_object().unwrap() {
            root[part][k] = v.clone();
        }
    }
    root.to_string()
}

fn checkpoint(json: &str, target: &Path) -> (St, St) {
    let c = ling::config(json, json, [1, 32]).unwrap();
    let g = stepper::<Moe>(&c, false);
    let bare = |s: &str| s.ends_with(".bias") || s.ends_with(".expert_bias");
    let slices = rule_slices(&g, &ling::rules(&c, false), Stored::BF16, bare);
    std::fs::write(target.join("config.json"), json).unwrap();
    let (mut shared, mut dense, mut plain) = (St::default(), St::default(), St::default());
    dense.meta(json!({"tensor_prefix":"dspark.layers."}));
    for s in slices {
        if !s.name.starts_with("dspark.") {
            shared.zeros(&s.name, "BF16", &s.shape);
        } else {
            plain.zeros(&s.name, "BF16", &s.shape);
            if !s.name.contains(".mlp.experts.") {
                dense.zeros(&s.name, "BF16", &s.shape);
            }
        }
    }
    shared.write(&target.join("model.safetensors"));
    (plain, dense)
}

#[test]
fn ling_namespaced_weights() {
    let (json, target) = (small(), Scratch::new("ling-target"));
    let (plain, dense) = checkpoint(&json, &target);
    let ov = Overrides::default();
    for rotated in [false, true] {
        let dir = Scratch::new("ling-draft");
        std::fs::write(dir.join("config.json"), &json).unwrap();
        if rotated {
            pack(&dir, &dense);
        } else {
            plain.write(&dir.join("draft_model.safetensors"));
        }
        assert!(is_dspark(&dir, &ov, None).unwrap());
        let draft = ling::open(&json, [&target, &dir], [1, 32], &[], &ov, None).unwrap();
        let slices = draft.offer.slices();
        let gate = if rotated { "gate" } else { "0.gate_proj" };
        let name = format!("dspark.layers.0.mlp.experts.{gate}.weight");
        let w = slices.iter().find(|s| s.name == name).unwrap();
        assert_eq!(w.stored.name().starts_with("trellis_k3_"), rotated);
        let all = resolve(&draft.graph, &slices, &[&draft.rules]).unwrap();
        assert_eq!(all.len(), draft.graph.weights.len());
    }
}
