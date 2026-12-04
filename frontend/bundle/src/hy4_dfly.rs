//! Built-in Hy4-flash 0.85B DFly2 speculative bundle loader.

use crate::arch::parse_keys;
use crate::dflash::Overlay;
use crate::family::hy4::parse_config;
use crate::names::Rule;
use crate::repack;
use crate::{Bundle, Overrides, Stream, Weights, load_tapped, offer};
use std::error::Error;
use std::path::Path;
use tessera_checkpoint::Offer;
use tessera_engine::form::F32_FORM;
use tessera_engine::hy4::dfly::{DflyConfig, stepper};
use tessera_engine::{Graph, PathSeg, Pins, Steps, Tensor, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const DFLY_SIDECARS: [&str; 2] = ["dense/exlr8-dfly.safetensors", "exlr8-dfly.safetensors"];

/// Loaded Hy4-flash target paired with its built-in DFly2 drafter.
pub struct Hy4Dfly {
    pub target: Bundle,
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub draft_k: usize,
    pub mask_token: u32,
}

fn dfly_offer(dir: &Path, manifest: Option<&str>) -> Option<Box<dyn Offer>> {
    for rel in DFLY_SIDECARS {
        let p = dir.join(rel);
        if p.is_file()
            && let Ok(o) = tessera_checkpoint::open(&p, None)
            && o.slices()
                .iter()
                .any(|s| s.name.starts_with("model.dfly_layers."))
        {
            return Some(o);
        }
    }
    let o = offer(dir, manifest).ok()?;
    o.slices()
        .iter()
        .any(|s| s.name.starts_with("model.dfly_layers."))
        .then_some(o)
}

/// Whether `dir` holds a Hy4-flash DFly2 drafter.
pub fn is_dfly(dir: &Path, overrides: &Overrides, manifest: Option<&str>) -> bool {
    let Ok(json) = overrides.merged("config.json", &dir.join("config.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&json) else {
        return false;
    };
    v["dfly_num_hidden_layers"].as_u64().unwrap_or(0) > 0 && dfly_offer(dir, manifest).is_some()
}

/// Weight-name rules mapping `hy4::dfly::stepper` to `model.dfly_layers.*`.
pub fn rules(layers: u64) -> Vec<Rule> {
    let mut r = vec![
        ("embed".into(), "model.embed_tokens".into()),
        ("head".into(), "lm_head".into()),
        (
            "mtp_enorm".into(),
            "model.dfly_layers.mtp_fusion.enorm".into(),
        ),
        (
            "mtp_hnorm".into(),
            "model.dfly_layers.mtp_fusion.hnorm".into(),
        ),
        (
            "mtp_eh_proj".into(),
            "model.dfly_layers.mtp_fusion.eh_proj".into(),
        ),
        (
            "mtp_gate".into(),
            "model.dfly_layers.mtp_fusion.gate".into(),
        ),
        ("final_norm".into(), "model.dfly_layers.final_norm".into()),
        (
            "hc_hidden_norm".into(),
            "model.dfly_layers.hidden_correction.hidden_norm".into(),
        ),
        (
            "hc_embed_norm".into(),
            "model.dfly_layers.hidden_correction.embed_norm".into(),
        ),
        (
            "hc_gate".into(),
            "model.dfly_layers.hidden_correction.gate_proj".into(),
        ),
        (
            "hc_up".into(),
            "model.dfly_layers.hidden_correction.up_proj".into(),
        ),
        (
            "hc_down".into(),
            "model.dfly_layers.hidden_correction.down_proj".into(),
        ),
    ];
    for l in 0..layers {
        let (p, s) = (format!("layers.{l}"), format!("model.dfly_layers.{l}"));
        for (dst, src) in [
            ("input_norm", "input_layernorm"),
            ("q_a", "self_attn.q_a_proj"),
            ("q_norm", "self_attn.q_a_layernorm"),
            ("q_b", "self_attn.q_b_proj"),
            ("kv_a", "self_attn.kv_a_proj_with_mqa"),
            ("kv_norm", "self_attn.kv_a_layernorm"),
            ("kv_b", "self_attn.kv_b_proj"),
            ("linear_gate", "self_attn.linear_gate"),
            ("o", "self_attn.o_proj"),
            ("post_proj_norm", "self_attn.post_proj_norm"),
            ("sinks", "self_attn.learnable_sink_param"),
            ("post_attn_norm", "post_attention_layernorm"),
            ("mlp.gate", "mlp.gate_proj"),
            ("mlp.up", "mlp.up_proj"),
            ("mlp.down", "mlp.down_proj"),
        ] {
            r.push((format!("{p}.{dst}"), format!("{s}.{src}")));
        }
    }
    r.push((
        "kfly_ad.hid_norm".into(),
        "model.dfly_layers.kfly_adapter.hid_norm".into(),
    ));
    r.push((
        "kfly_ad.hid_gate".into(),
        "model.dfly_layers.kfly_adapter.hid_gate".into(),
    ));
    r.push((
        "kfly_ad.hid_up".into(),
        "model.dfly_layers.kfly_adapter.hid_up".into(),
    ));
    r.push((
        "kfly_ad.hid_down".into(),
        "model.dfly_layers.kfly_adapter.hid_down".into(),
    ));
    for l in 0..layers {
        let (p, s) = (
            format!("kfly_ad_kv.{l}"),
            format!("model.dfly_layers.kfly_adapter.kv.{l}"),
        );
        for name in ["norm", "gate", "up", "down"] {
            r.push((format!("{p}.{name}"), format!("{s}.{name}")));
        }
    }
    r
}

fn select_mxfp8(path: &[PathSeg]) -> bool {
    let (Some(PathSeg::Field(first)), Some(PathSeg::Field(last))) = (path.first(), path.last())
    else {
        return false;
    };
    if first == "embed" || first == "kfly_ad" || first == "kfly_ad_kv" {
        return false;
    }
    matches!(
        last.as_str(),
        "q_a"
            | "q_b"
            | "kv_a"
            | "linear_gate"
            | "o"
            | "gate"
            | "up"
            | "down"
            | "mtp_eh_proj"
            | "hc_gate"
            | "hc_up"
            | "hc_down"
            | "head"
    )
}

fn is_sink(path: &[PathSeg]) -> bool {
    matches!(path.last(), Some(PathSeg::Field(f)) if f == "sinks")
}

fn widen_bf16_sink(w: Weight) -> Weight {
    let Weight::Packed(form, bytes) = w else {
        return w;
    };
    if form.name() != "bf16" {
        return Weight::Packed(form, bytes);
    }
    let floats: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
        .collect();
    Weight::Floats(Tensor::f32(vec![floats.len()], floats))
}

struct DflyWeights {
    graph: Graph,
    draft: Box<dyn Offer>,
    target: Box<dyn Offer>,
    rules: Vec<Rule>,
    pins: Pins,
}

impl Stream for DflyWeights {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        let combined = Overlay::new(self.draft.as_ref(), self.target.as_ref());
        repack::stream(
            &self.graph,
            &combined,
            &self.rules,
            &self.pins,
            shares,
            &mut |at, w| {
                let w = if is_sink(&self.graph.weights[at as usize].path) {
                    widen_bf16_sink(w)
                } else {
                    w
                };
                take(at, w)
            },
        )
    }
}

/// Loads a tapped Hy4-flash target and its built-in DFly2 drafter.
pub fn load(
    dir: &Path,
    ([slots, context], steps): ([u64; 2], Steps),
    draft_k: usize,
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<Hy4Dfly> {
    let json = overrides.merged("config.json", &dir.join("config.json"))?;
    let target_cfg = parse_config(&json, [slots, context])?;
    let mut dcfg = parse_keys(&json, |k| DflyConfig::read(k, &target_cfg, draft_k as u64))?
        .ok_or("checkpoint has no dfly_num_hidden_layers")?;
    let draft_offer =
        dfly_offer(dir, manifest).ok_or("missing model.dfly_layers.* weights in checkpoint")?;
    for s in draft_offer.slices() {
        if s.name == "model.dfly_layers.kfly_adapter.hid_gate.weight" && s.shape.len() == 2 {
            dcfg.kfly_hid_ffn = s.shape[0] as u64;
        }
        if s.name == "model.dfly_layers.kfly_adapter.kv.0.gate.weight" && s.shape.len() == 2 {
            dcfg.kfly_kv_ffn = s.shape[0] as u64;
        }
    }
    let target_offer = offer(dir, manifest)?;
    let tap_layers = dcfg.target_taps(target_cfg.stack.layers);
    let target = load_tapped(
        dir,
        [slots, context],
        user,
        steps,
        overrides,
        manifest,
        &tap_layers,
    )
    .map_err(|e| crate::names::context(e, "target", None))?;

    let graph = stepper(&dcfg);
    let mut all_rules = rules(dcfg.layers);
    all_rules.extend_from_slice(user);
    let pins = {
        let combined = Overlay::new(draft_offer.as_ref(), target_offer.as_ref());
        let mxfp8 = repack::Repack::mxfp8();
        repack::pins(&graph, &combined, dcfg.layers, &[&all_rules], |path, _| {
            select_mxfp8(path).then_some(mxfp8).flatten()
        })
        .map_err(|e| crate::names::context(e, "Hy4 DFly2 drafter", None))?
        .pin("layers.*.sinks", F32_FORM)
    };
    let weights = Weights::Streamed(Box::new(DflyWeights {
        graph: graph.clone(),
        draft: draft_offer,
        target: target_offer,
        rules: all_rules,
        pins: pins.clone(),
    }));
    Ok(Hy4Dfly {
        target,
        graph,
        weights,
        pins,
        draft_k: dcfg.draft_k as usize,
        mask_token: dcfg.mask_token,
    })
}
