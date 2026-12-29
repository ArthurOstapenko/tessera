//! Ling DSpark checkpoints share the Bailing target's embedding and head.

use super::{Draft, DsparkOffer, Result, direct_embed_ple, draft_context, shift_rules};
use serde_json::Value;
use std::path::Path;
use tessera_bundle_core::arch::parse_keys;
use tessera_bundle_core::names::{Rule, has_rotated_experts};
use tessera_bundle_core::{Overrides, offer, offer_for};
use tessera_bundle_moe::family::bailing;
use tessera_engine::ds41::dspark::ling::{Config, stepper};
use tessera_engine::keys::At;
use tessera_engine::mla::{Moe, RotatedMoe};

const EMBED: &str = "model.word_embeddings.weight";
const HEAD: &str = "lm_head.weight";

pub(super) fn matches(root: &Value) -> bool {
    root["dspark_config"]["architectures"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "LingV3ForCausalLMDSparkMLA"))
}

pub(super) fn config(json: &str, target: &str, size: [u64; 2]) -> Result<Config> {
    let mut base = bailing::parse_config(target, size)?.base;
    parse_keys(json, |k| {
        let d = At::top().child("dspark_config");
        let text = At::text();
        let s = &mut base.stack;
        k.fixed("dspark_bundle_format", "namespaced_safetensors".into());
        k.fixed("dspark_bundle_version", 1.into());
        for (name, expected) in [
            ("attention_type", Value::from("mla")),
            ("first_k_dense_replace", 0.into()),
            ("layer_group_size", 1.into()),
            ("markov_head_type", "vanilla".into()),
            ("confidence_head_with_markov", true.into()),
            ("confidence_head_pre_norm", true.into()),
        ] {
            let value: Value = k.read(&d, name);
            if value != expected {
                k.misfit(name, format!("Ling DSpark requires {expected}"));
            }
        }
        for (key, n) in [
            ("hidden_size", s.hidden),
            ("vocab_size", s.vocab),
            ("num_hidden_layers", s.layers),
        ] {
            if k.read::<u64>(&text, key) != n {
                k.misfit(key, format!("target requires {n}"));
            }
        }
        let total = k.read::<u64>(&d, "num_target_layers");
        let mut taps = k.read::<Vec<u64>>(&d, "target_layer_ids");
        if total != s.layers || taps.is_empty() || taps.iter().any(|&i| i >= total) {
            k.misfit("target_layer_ids", "invalid DSpark target layers");
        } else {
            for tap in &mut taps {
                *tap += 1;
            }
        }
        s.layers = k.read(&d, "num_hidden_layers");
        s.heads = k.read(&d, "num_attention_heads");
        s.head_dim = k.read(&d, "v_head_dim");
        s.ffn = k.read(&text, "moe_intermediate_size");
        base.dense_layers = 0;
        base.q_latent = k.read(&d, "q_lora_rank");
        base.latent = k.read(&d, "kv_lora_rank");
        base.nope = k.read(&d, "qk_nope_head_dim");
        base.rope = k.read(&d, "qk_rope_head_dim");
        base.rope_theta = k.read(&text, "rope_theta");
        base.eps = k.read(&text, "rms_norm_eps");
        base.route_scale = k.read(&text, "routed_scaling_factor");
        base.experts = k.read(&d, "num_experts");
        base.top_k = k.read(&d, "num_experts_per_tok");
        // The drafter ranks individual experts, not the target's groups.
        base.groups = 1;
        base.keep_groups = 1;
        let block = k.read::<u64>(&d, "block_size");
        let mask = k.read::<u32>(&d, "mask_token_id");
        let window = k.read::<u64>(&d, "swa_window_size");
        let rank = k.read::<u64>(&d, "markov_rank");
        let wide = k
            .or::<Option<u64>>(&["dspark_wide_block_size"], None)
            .filter(|&w| w > block);
        let width = k.or(&["dspark_markov_shortlist"], 0u64);
        let shortlist = (width >= 2 && width < s.vocab && s.vocab <= 1 << 24).then_some(width);
        let shift = k.or(&["dspark_markov_shift"], shortlist.is_some()) && shortlist.is_some();
        let max_block = wide.unwrap_or(block);
        if [
            s.layers,
            s.heads,
            s.head_dim,
            s.ffn,
            base.q_latent,
            base.latent,
            base.nope,
            base.rope,
            base.top_k,
            block,
            window,
            rank,
        ]
        .contains(&0)
            || !base.rope.is_multiple_of(2)
            || base.top_k > base.experts
            || u64::from(mask) >= s.vocab
            || k.read::<u64>(&d, "num_key_value_heads") != s.heads
            || window.checked_add(max_block).is_none()
            || max_block.checked_mul(size[0]).is_none()
        {
            k.misfit("dspark_config", "invalid Ling DSpark dimensions");
        }
        s.max_context = draft_context(size[1], Some(window));
        Config {
            base,
            taps,
            block,
            wide,
            mask,
            window,
            rank,
            shortlist,
            shift,
        }
    })
}

pub(super) fn rules(c: &Config, rotated: bool) -> Vec<Rule> {
    let mut r = Vec::new();
    for (dst, src) in [
        ("embed", "model.word_embeddings"),
        ("head", "lm_head"),
        ("fc", "dspark.target_proj"),
        ("hidden_norm", "dspark.target_norm"),
        ("norm", "dspark.final_layernorm"),
        ("confidence_head.proj", "dspark.confidence_head.proj"),
        ("confidence_head.bias", "dspark.confidence_head.proj.bias"),
        ("markov_head.markov_w1", "dspark.markov_head.markov_w1"),
        ("markov_head.markov_w2", "dspark.markov_head.markov_w2"),
    ] {
        r.push((dst.into(), src.into()));
    }
    if c.shift {
        shift_rules(&mut r);
    }
    for i in 0..c.base.stack.layers {
        bailing::push_draft_layer(
            &mut r,
            &format!("layers.{i}."),
            &format!("dspark.layers.{i}"),
            rotated,
        );
    }
    r
}

// The target tier never selects the drafter's experts.
pub(super) fn draft_manifest(json: &str, all: &[String]) -> Result<Option<String>> {
    let root: Value = serde_json::from_str(json)?;
    if let Some(name) = root.get("dspark_manifest") {
        let name = name.as_str().ok_or("dspark_manifest must be a string")?;
        if !all.iter().any(|m| m == name) {
            return Err(format!("unknown dspark_manifest {name}").into());
        }
        return Ok(Some(name.into()));
    }
    match all {
        [] => Ok(None),
        [one] => Ok(Some(one.clone())),
        _ => {
            let mut drafts = all.iter().filter(|m| m.starts_with("dspark-"));
            let chosen = match (drafts.next(), drafts.next()) {
                (one, None) => one,
                _ => all.iter().find(|m| *m == "dspark-k3"),
            };
            chosen
                .cloned()
                .map(Some)
                .ok_or_else(|| format!("set dspark_manifest to one of {}", all.join(", ")).into())
        }
    }
}

pub(super) fn open(
    json: &str,
    [target, draft]: [&Path; 2],
    size: [u64; 2],
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<Draft> {
    let target_json = overrides.merged("config.json", &target.join("config.json"))?;
    let cfg = config(json, &target_json, size)?;
    let s = &cfg.base.stack;
    let release = tessera_exlr8::is_release(draft);
    let tier = if release {
        draft_manifest(json, &tessera_exlr8::list_manifests(draft))?
    } else {
        None
    };
    let raw = offer(draft, tier.as_deref())?;
    let rotated = has_rotated_experts(&raw.slices());
    if rotated != release {
        return Err("Ling DSpark expert layout does not match the checkpoint".into());
    }
    let target = offer_for(target, manifest, overrides)?;
    let mut offer = DsparkOffer::shared(raw, Some(target), [EMBED, HEAD], Default::default());
    if cfg.shift {
        offer.shift(
            s,
            cfg.rank,
            [
                "dspark.markov_head.markov_w1.weight",
                "dspark.markov_head.markov_w2.weight",
            ],
        )?;
    }
    let ple = direct_embed_ple(
        EMBED,
        [s.vocab as usize, s.hidden as usize],
        overrides,
        user,
        &offer,
    )?;
    let graph = if rotated {
        stepper::<RotatedMoe>(&cfg, ple.is_some())
    } else {
        stepper::<Moe>(&cfg, ple.is_some())
    };
    Ok(Draft {
        graph,
        offer,
        rules: rules(&cfg, rotated),
        ple,
        layers: s.layers,
        block: cfg.block,
        context: s.max_context,
        noise: cfg.mask,
        taps: cfg.taps,
    })
}
