//! Native MTP bundle: tapped target plus MTP layer.

use crate::family::mla::{self, attn_rules, moe_rules};
use crate::family::qwen35;
use crate::names::Rule;
use crate::repack::{self, Repack, Streamed};
use crate::{Bundle, Overrides, Weights, load_tapped, offer};
use std::error::Error;
use std::path::Path;
use tessera_checkpoint::{Offer, Slice};
use tessera_engine::mla::{Moe, RotatedMoe};
use tessera_engine::mtp_model;
use tessera_engine::qwen35 as qwen35_model;
use tessera_engine::{Graph, PathSeg, Pins, Steps};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// MTP weight forms, quantizing eligible float head to INT4/MXFP8.
pub(crate) fn mtp_pins(graph: &Graph, offer: &dyn Offer, rules: &[&[Rule]]) -> Result<Pins> {
    let head = [Repack::int4_g32(), Repack::mxfp8()];
    repack::pins(graph, offer, 1, rules, |path, dims| {
        matches!(path, [PathSeg::Field(f)] if f == "head")
            .then(|| Repack::first_fit(&head, dims))
            .flatten()
    })
}

/// Loaded target bundle paired with its native MTP drafter.
pub struct Mtp {
    pub target: Bundle,
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    pub layer: u64,
}

/// Weight-name rules for headless MLA MTP layer `layer`.
fn headless_rules(layer: u64, indexed: bool, rotated: bool, has_embed: bool) -> Vec<Rule> {
    let at = format!("model.layers.{layer}");
    let mut out = vec![
        ("enorm".into(), format!("{at}.enorm")),
        ("hnorm".into(), format!("{at}.hnorm")),
        ("eh_proj".into(), format!("{at}.eh_proj")),
        ("norm".into(), format!("{at}.shared_head.norm")),
    ];
    if has_embed {
        out.push(("embed".into(), "model.embed_tokens".into()));
    }
    attn_rules(
        layer,
        "attn",
        "mlp_norm",
        indexed.then_some("indexers.0"),
        &mut out,
    );
    moe_rules(layer, "moe", rotated, &mut out);
    out
}

/// Weight-name rules for MLA MTP layer `layer`.
pub fn rules(layer: u64, indexed: bool, rotated: bool) -> Vec<Rule> {
    let mut out = headless_rules(layer, indexed, rotated, true);
    out.push(("head".into(), "lm_head".into()));
    out
}

/// Weight-name rules for Qwen3.5 native MTP layer (`mtp.*`).
fn qwen35_rules(has_embed: bool, slices: &[Slice]) -> Vec<Rule> {
    let mut out = vec![
        ("enorm".into(), "mtp.pre_fc_norm_embedding".into()),
        ("hnorm".into(), "mtp.pre_fc_norm_hidden".into()),
        ("fc".into(), "mtp.fc".into()),
        ("common.ln1".into(), "mtp.layers.0.input_layernorm".into()),
        (
            "common.ln2".into(),
            "mtp.layers.0.post_attention_layernorm".into(),
        ),
        (
            "common.mlp.gate".into(),
            "mtp.layers.0.mlp.gate_proj".into(),
        ),
        ("common.mlp.up".into(), "mtp.layers.0.mlp.up_proj".into()),
        (
            "common.mlp.down".into(),
            "mtp.layers.0.mlp.down_proj".into(),
        ),
        ("attn.q".into(), "mtp.layers.0.self_attn.q_proj".into()),
        ("attn.k".into(), "mtp.layers.0.self_attn.k_proj".into()),
        ("attn.v".into(), "mtp.layers.0.self_attn.v_proj".into()),
        ("attn.q_norm".into(), "mtp.layers.0.self_attn.q_norm".into()),
        ("attn.k_norm".into(), "mtp.layers.0.self_attn.k_norm".into()),
        ("attn.o".into(), "mtp.layers.0.self_attn.o_proj".into()),
        ("norm".into(), "mtp.norm".into()),
    ];
    if has_embed {
        let stem = if slices
            .iter()
            .any(|s| s.name == "model.language_model.embed_tokens.weight")
        {
            "model.language_model.embed_tokens"
        } else {
            "model.embed_tokens"
        };
        out.push(("embed".into(), stem.into()));
    }
    out
}

fn is_qwen35(json: &str) -> bool {
    json.contains("Qwen3_5") || json.contains("\"qwen3_5")
}

struct LoadArgs<'a> {
    dir: &'a Path,
    shape: [u64; 2],
    steps: Steps,
    user: &'a [Rule],
    overrides: &'a Overrides,
    manifest: Option<&'a str>,
}

struct Built {
    graph: Graph,
    offer: Box<dyn Offer>,
    rules: Vec<Rule>,
    pins: Pins,
    layer: u64,
}

impl LoadArgs<'_> {
    fn finish(&self, tap: u64, built: Built) -> Result<Mtp> {
        let taps = [tap];
        let target = load_tapped(
            self.dir,
            self.shape,
            self.user,
            self.steps,
            self.overrides,
            self.manifest,
            &taps,
        )
        .map_err(|e| crate::names::context(e, "target", None))?;
        let weights = Weights::Streamed(Box::new(Streamed {
            graph: built.graph.clone(),
            offer: built.offer,
            rules: built.rules,
            pins: built.pins.clone(),
        }));
        Ok(Mtp {
            target,
            graph: built.graph,
            weights,
            pins: built.pins,
            layer: built.layer,
        })
    }
}

/// Loads a tapped target and its MTP layer.
pub fn load(
    dir: &Path,
    ([slots, context], steps): ([u64; 2], Steps),
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<Mtp> {
    let args = LoadArgs {
        dir,
        shape: [slots, context],
        steps,
        user,
        overrides,
        manifest,
    };
    let json = overrides.merged("config.json", &dir.join("config.json"))?;
    if is_qwen35(&json) {
        return load_qwen35(&args);
    }
    let target_cfg = mla::config(&json, slots, context)
        .map_err(|e| format!("--mtp requires an MLA or Qwen3.5 checkpoint: {e}"))?;
    let layer = target_cfg.stack.layers;
    let offer = offer(dir, manifest)?;
    let slices = offer.slices();
    let eh = format!("model.layers.{layer}.eh_proj.weight");
    if !slices.iter().any(|s| s.name == eh) {
        return Err(format!(
            "MTP layer {layer} (in {}): missing {eh}\n\
             hint: checkpoint has no MTP weights. Drop --mtp to serve the target model alone.",
            dir.display()
        )
        .into());
    }
    let idx_prefix = format!("model.layers.{layer}.self_attn.indexer.");
    let indexed =
        target_cfg.index.is_some() && slices.iter().any(|s| s.name.starts_with(&idx_prefix));
    let signs = format!("model.layers.{layer}.mlp.experts.signs_in");
    let rotated = slices.iter().any(|s| s.name == signs);
    let has_host_embed = !overrides.uses_device_embed()
        && mla::host_embed(dir, manifest, user, &target_cfg)?.is_some();
    let mtp_cfg = mtp_model::config(&target_cfg, indexed);
    let graph = match (rotated, has_host_embed) {
        (true, true) => mtp_model::headless_host_embed::<RotatedMoe>(&mtp_cfg),
        (true, false) => mtp_model::headless_stepper::<RotatedMoe>(&mtp_cfg),
        (false, true) => mtp_model::headless_host_embed::<Moe>(&mtp_cfg),
        (false, false) => mtp_model::headless_stepper::<Moe>(&mtp_cfg),
    };
    let mut all_rules = headless_rules(layer, indexed, rotated, !has_host_embed);
    all_rules.extend_from_slice(user);
    let label = format!("MTP layer {layer}");
    let hint = format!(
        "checkpoint lacks complete MTP layer {layer} weights. Drop --mtp to serve the target model alone."
    );
    let pins = mtp_pins(&graph, offer.as_ref(), &[&all_rules])
        .map_err(|e| crate::names::context(e, &label, Some(&hint)))?;
    args.finish(
        mtp_model::tap_layer(&target_cfg),
        Built {
            graph,
            offer,
            rules: all_rules,
            pins,
            layer,
        },
    )
}

fn load_qwen35(args: &LoadArgs<'_>) -> Result<Mtp> {
    let target_cfg = qwen35::config(args.dir, args.shape, args.overrides)?;
    let layer = target_cfg.stack.layers;
    let offer = offer(args.dir, args.manifest)?;
    let slices = offer.slices();
    if !slices.iter().any(|s| s.name == "mtp.fc.weight") {
        return Err("checkpoint lacks Qwen3.5 MTP layer (missing mtp.fc.weight)".into());
    }
    let has_host_embed = !args.overrides.uses_device_embed()
        && qwen35::host_embed_dir(args.dir, args.manifest, args.user, target_cfg.tied)?.is_some();
    let mtp_cfg = qwen35_model::mtp_config(&target_cfg);
    let graph = match has_host_embed {
        true => qwen35_model::mtp_stepper_host_embed(&mtp_cfg),
        false => qwen35_model::mtp_stepper(&mtp_cfg),
    };
    let mut all_rules = qwen35_rules(!has_host_embed, &slices);
    all_rules.extend_from_slice(args.user);
    let quant = [Repack::int4_g32(), Repack::mxfp8()];
    let pins = repack::pins(&graph, offer.as_ref(), 1, &[&all_rules], |path, dims| {
        (!matches!(path, [PathSeg::Field(f)] if f == "embed"))
            .then(|| Repack::first_fit(&quant, dims))
            .flatten()
    })?;
    args.finish(
        qwen35_model::mtp_tap_layer(&target_cfg),
        Built {
            graph,
            offer,
            rules: all_rules,
            pins,
            layer,
        },
    )
}
