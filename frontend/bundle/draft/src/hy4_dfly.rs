//! Built-in Hy4-flash DFly2 / DFly v2.1 speculative bundle loader.

use crate::dflash::Overlay;
use crate::dflash_ple::DraftWeights;
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{parse_keys, push_rules};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::repack::Repack;
use tessera_bundle_core::{Bundle, Overrides, Weights, load_tapped, offer};
use tessera_bundle_moe::family::hy4::parse_config;
use tessera_checkpoint::Offer;
use tessera_engine::dflash::DraftQuant;
use tessera_engine::form::F32_FORM;
use tessera_engine::hy4::dfly::{DflyConfidence, DflyConfig, DflyCorrection, DflyFusion, stepper};
use tessera_engine::{Graph, PathSeg, Pins, Steps, Tensor, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const DFLY_SIDECARS: [&str; 3] = [
    "dense/exlr8-extra-dfly.safetensors",
    "dense/exlr8-dfly.safetensors",
    "exlr8-dfly.safetensors",
];

/// Loaded Hy4-flash target paired with its DFly drafter.
pub struct Hy4Dfly {
    pub target: Bundle,
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub draft_k: usize,
    pub mask_token: u32,
}

fn dfly_offer(dir: &Path, manifest: Option<&str>) -> Option<Box<dyn Offer>> {
    let has = |o: &dyn Offer| {
        o.slices()
            .iter()
            .any(|s| s.name.starts_with("model.dfly_layers."))
    };
    for rel in DFLY_SIDECARS {
        let p = dir.join(rel);
        if p.is_file()
            && let Ok(o) = tessera_checkpoint::open(&p, None)
            && has(o.as_ref())
        {
            return Some(o);
        }
    }
    offer(dir, manifest).ok().filter(|o| has(o.as_ref()))
}

/// Whether `dir` holds a Hy4-flash DFly2 / DFly v2.1 drafter.
pub fn is_dfly(dir: &Path, overrides: &Overrides, manifest: Option<&str>) -> Result<bool> {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(false);
    }
    let json = overrides.merged("config.json", &cfg_path)?;
    let layers = parse_keys(&json, DflyConfig::layers)?;
    Ok(layers.is_some() && dfly_offer(dir, manifest).is_some())
}

fn push_top_rules(r: &mut Vec<Rule>, pairs: &str) {
    for entry in pairs.split_whitespace() {
        if let Some((dst, src)) = entry.split_once('=') {
            r.push((dst.into(), format!("model.dfly_layers.{src}")));
        }
    }
}

/// Weight-name rules mapping `hy4::dfly::stepper` to `model.dfly_layers.*` for a DFly2 config.
pub fn rules(layers: u64, post_proj_norm: bool) -> Vec<Rule> {
    let mut cfg = DflyConfig::small();
    cfg.layers = layers;
    cfg.post_proj_norm = post_proj_norm;
    rules_for(&cfg)
}

/// Weight-name rules mapping `hy4::dfly::stepper` to `model.dfly_layers.*`.
pub fn rules_for(cfg: &DflyConfig) -> Vec<Rule> {
    let head_src = if cfg.has_own_lm_head {
        "model.dfly_layers.lm_head"
    } else {
        "lm_head"
    };
    let mut r = vec![
        ("embed".into(), "model.embed_tokens".into()),
        ("head".into(), head_src.into()),
        ("final_norm".into(), "model.dfly_layers.final_norm".into()),
    ];
    push_top_rules(
        &mut r,
        "mtp_enorm=mtp_fusion.enorm mtp_hnorm=mtp_fusion.hnorm mtp_eh_proj=mtp_fusion.eh_proj mtp_gate=mtp_fusion.gate",
    );
    if cfg.fusion == DflyFusion::Fuse012 {
        push_top_rules(
            &mut r,
            "mtp_gate1=mtp_fusion.gate1 mtp_gate2=mtp_fusion.gate2",
        );
    }
    match cfg.correction {
        DflyCorrection::None => {}
        DflyCorrection::Hidden { .. } => {
            push_top_rules(
                &mut r,
                "hc_hidden_norm=hidden_correction.hidden_norm hc_embed_norm=hidden_correction.embed_norm hc_gate=hidden_correction.gate_proj hc_up=hidden_correction.up_proj hc_down=hidden_correction.down_proj",
            );
        }
        DflyCorrection::Logit { .. } => {
            push_top_rules(
                &mut r,
                "lc_hidden_norm=logit_correction.hidden_norm lc_embed_norm=logit_correction.embed_norm lc_gate=logit_correction.gate_proj lc_up=logit_correction.up_proj lc_down=logit_correction.down_proj lc_out_proj=logit_correction.out_proj lc_slot_scale=logit_correction.slot_scale",
            );
        }
    }
    if cfg.confidence.is_some() {
        push_top_rules(
            &mut r,
            "conf_proj=confidence_head.proj conf_bias=confidence_head.proj.bias",
        );
    }
    const LAYER: &str = "input_norm=input_layernorm q_a=self_attn.q_a_proj q_norm=self_attn.q_a_layernorm q_b=self_attn.q_b_proj kv_a=self_attn.kv_a_proj_with_mqa kv_norm=self_attn.kv_a_layernorm kv_b=self_attn.kv_b_proj linear_gate=self_attn.linear_gate o=self_attn.o_proj sinks=self_attn.learnable_sink_param post_attn_norm=post_attention_layernorm mlp.gate=mlp.gate_proj mlp.up=mlp.up_proj mlp.down=mlp.down_proj";
    for l in 0..cfg.layers {
        let (p, s) = (format!("layers.{l}"), format!("model.dfly_layers.{l}"));
        push_rules(&mut r, &p, &s, LAYER);
        if cfg.post_proj_norm {
            r.push((
                format!("{p}.post_proj_norm"),
                format!("{s}.self_attn.post_proj_norm"),
            ));
        }
        push_rules(
            &mut r,
            &format!("kfly_ad_kv.{l}"),
            &format!("model.dfly_layers.kfly_adapter.kv.{l}"),
            "norm gate up down",
        );
    }
    push_rules(
        &mut r,
        "kfly_ad",
        "model.dfly_layers.kfly_adapter",
        "hid_norm hid_gate hid_up hid_down",
    );
    r
}

fn pick_repack(path: &[PathSeg], dims: [usize; 2], quant: DraftQuant) -> Option<Repack> {
    if quant == DraftQuant::Bf16 {
        return None;
    }
    let (Some(PathSeg::Field(first)), Some(PathSeg::Field(last))) = (path.first(), path.last())
    else {
        return None;
    };
    let (first, last) = (first.as_str(), last.as_str());
    let mx_wide = [Repack::mxfp8(), Repack::body("mxfp8"), Repack::q4_0()];
    let i4_body = [Repack::int4_g32(), Repack::mxfp8(), Repack::q4_0()];
    let i4_any = [
        Repack::int4_g32(),
        Repack::int4_g32_narrow(),
        Repack::mxfp8(),
        Repack::q4_0(),
    ];
    let i8_kv = [Repack::int8_g64(), Repack::q8_0()];
    if first == "layers" && last == "kv_b" {
        return match quant {
            DraftQuant::MxFp8 => None,
            DraftQuant::MxFp8All | DraftQuant::Int4 | DraftQuant::Int4All => {
                Repack::first_fit(&i8_kv, dims)
            }
            DraftQuant::Bf16 => None,
        };
    }
    if first == "lc_out_proj" {
        // Keep BF16 or INT4 so `step_peaks` stays fused.
        return match quant {
            DraftQuant::Int4 | DraftQuant::Int4All => {
                Repack::first_fit(&[Repack::int4_g32_narrow(), Repack::q4_0()], dims)
            }
            DraftQuant::MxFp8 | DraftQuant::MxFp8All | DraftQuant::Bf16 => None,
        };
    }
    if matches!(first, "mtp_eh_proj" | "lc_down") {
        return match quant {
            DraftQuant::MxFp8 if first == "mtp_eh_proj" => Repack::mxfp8(),
            DraftQuant::MxFp8 | DraftQuant::Bf16 => None,
            DraftQuant::MxFp8All | DraftQuant::Int4 => Repack::first_fit(&mx_wide, dims),
            DraftQuant::Int4All => Repack::first_fit(&i4_any, dims),
        };
    }
    if matches!(first, "kfly_ad" | "kfly_ad_kv") {
        let is_proj = matches!(
            last,
            "hid_gate" | "hid_up" | "hid_down" | "gate" | "up" | "down"
        );
        return match (is_proj, quant) {
            (true, DraftQuant::MxFp8All) => Repack::first_fit(&mx_wide, dims),
            (true, DraftQuant::Int4All) => Repack::first_fit(&i4_any, dims),
            _ => None,
        };
    }
    if first == "embed" {
        return None;
    }
    let body = matches!(
        last,
        "q_a"
            | "q_b"
            | "kv_a"
            | "linear_gate"
            | "o"
            | "gate"
            | "up"
            | "down"
            | "hc_gate"
            | "hc_up"
            | "hc_down"
            | "lc_gate"
            | "lc_up"
            | "head"
    );
    if !body {
        return None;
    }
    match quant {
        DraftQuant::MxFp8 | DraftQuant::MxFp8All => Repack::mxfp8(),
        DraftQuant::Int4 | DraftQuant::Int4All => Repack::first_fit(&i4_body, dims),
        DraftQuant::Bf16 => None,
    }
}

fn widen_bf16_vec(w: Weight) -> Weight {
    let Weight::Packed(form, bytes) = w else {
        return w;
    };
    if form.name() != "bf16" {
        return Weight::Packed(form, bytes);
    }
    let f: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
        .collect();
    Weight::Floats(Tensor::f32(vec![f.len()], f))
}

/// Pins eligible float DFly weights under `quant`, honoring `draft_head`.
pub(crate) fn draft_pins(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    quant: DraftQuant,
    draft_head: Option<&str>,
) -> Result<Pins> {
    let mut pins = crate::head_pins(graph, offer, layers, rules, draft_head, |p, dims| {
        pick_repack(p, dims, quant)
    })?
    .pin("layers.*.sinks", F32_FORM);
    let has_slot_scale = graph
        .weights
        .iter()
        .any(|w| matches!(w.path.as_slice(), [PathSeg::Field(f)] if f == "lc_slot_scale"));
    if has_slot_scale {
        pins = pins.pin("lc_slot_scale", F32_FORM);
    }
    Ok(pins)
}

fn map_f32_vecs(path: &[PathSeg], w: Weight) -> Weight {
    let widen = matches!(
        path.last(),
        Some(PathSeg::Field(f)) if f == "sinks" || f == "lc_slot_scale"
    );
    if widen { widen_bf16_vec(w) } else { w }
}

/// Loads a tapped Hy4-flash target and DFly drafter.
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
        if s.shape.len() == 2 {
            match s.name.as_str() {
                "model.dfly_layers.kfly_adapter.hid_gate.weight" => {
                    dcfg.kfly_hid_ffn = s.shape[0] as u64
                }
                "model.dfly_layers.kfly_adapter.kv.0.gate.weight" => {
                    dcfg.kfly_kv_ffn = s.shape[0] as u64
                }
                "model.dfly_layers.confidence_head.proj.weight" => {
                    if let (Some(DflyConfidence { with_lc }), DflyCorrection::Logit { rank, .. }) =
                        (&mut dcfg.confidence, dcfg.correction)
                        && !*with_lc
                        && s.shape[1] as u64 == dcfg.hidden + rank
                    {
                        *with_lc = true;
                    }
                }
                _ => {}
            }
        }
    }
    let target_offer = offer(dir, manifest)?;
    let taps = dcfg.target_taps(target_cfg.stack.layers);
    let target = load_tapped(
        dir,
        [slots, context],
        user,
        steps,
        overrides,
        manifest,
        &taps,
    )
    .map_err(|e| tessera_bundle_core::names::context(e, "target", None))?;
    let graph = stepper(&dcfg);
    let mut all_rules = rules_for(&dcfg);
    all_rules.extend_from_slice(user);
    let mut quant = DraftQuant::MxFp8;
    crate::dflash_ple::apply_quant_override(overrides, &mut quant)?;
    crate::dflash_ple::apply_quant_override(&overrides.under("draft"), &mut quant)?;
    let combined = Overlay::new(draft_offer.as_ref(), target_offer.as_ref());
    let pins = draft_pins(
        &graph,
        &combined,
        dcfg.layers,
        &[&all_rules],
        quant,
        overrides.draft_head(),
    )
    .map_err(|e| tessera_bundle_core::names::context(e, "Hy4 DFly drafter", None))?;
    let weights = Weights::Streamed(Box::new(DraftWeights {
        graph: graph.clone(),
        draft: draft_offer,
        target: target_offer,
        rules: all_rules,
        pins: pins.clone(),
        map: Some(map_f32_vecs),
        d2t: None,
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
