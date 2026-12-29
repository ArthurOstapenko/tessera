//! Ling (`bailing_hybrid` / `BailingMoeV3VLForConditionalGeneration`) bundle loader.

use std::error::Error;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, parse_keys, push_routed_mlp, streamed};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part, from_opened};
use tessera_engine::bailing::{Config, Mixing, Moe, RotatedMoe, program, stepper};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

tessera_bundle_core::arch!(
    "bailing",
    [
        Spot::Type("bailing_moe_v3_vl"),
        Spot::Type("bailing_hybrid"),
        Spot::Class("BailingMoeV3VLForConditionalGeneration"),
    ],
    step: step,
    forward: forward,
    part: part,
);

const LAYERS: &str = "model.layers";

const MLP: [(&str, &str); 3] = [
    ("gate", "gate_proj"),
    ("up", "up_proj"),
    ("down", "down_proj"),
];

const KDA: [(&str, &str); 13] = [
    ("q", "q_proj"),
    ("k", "k_proj"),
    ("v", "v_proj"),
    ("conv_q", "q_conv1d"),
    ("conv_k", "k_conv1d"),
    ("conv_v", "v_conv1d"),
    ("f", "f_proj"),
    ("dt_bias", "dt_bias"),
    ("a_log", "A_log"),
    ("b", "b_proj"),
    ("g", "g_proj"),
    ("o_norm", "o_norm"),
    ("o", "o_proj"),
];

const MLA: [(&str, &str); 7] = [
    ("q_a", "q_a_proj"),
    ("q_norm", "q_a_layernorm"),
    ("q_b", "q_b_proj"),
    ("kv_a", "kv_a_proj_with_mqa"),
    ("kv_norm", "kv_a_layernorm"),
    ("kv_b", "kv_b_proj"),
    ("o", "dense"),
];

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    if is_step && ask.overrides.uses_tree_verify() {
        enable_tree_verify(&mut cfg)?;
    }
    let offer = tessera_bundle_core::offer_for(ask.dir, ask.manifest, ask.overrides)?;
    streamed(
        Box::new(super::bailing_offer::SplitOffer::new(offer)?),
        ask,
        is_step,
        cfg,
        |c| &mut c.base.stack,
        rules,
        [
            program::<Moe>,
            stepper::<Moe>,
            program::<RotatedMoe>,
            stepper::<RotatedMoe>,
        ],
    )
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let mut cfg = parse_config(cut.json, cut.sized(256))?;
    if cut.overrides.uses_tree_verify() {
        enable_tree_verify(&mut cfg)?;
    }
    let layers = cfg.base.stack.layers;
    from_opened(
        cut,
        cfg,
        layers,
        rules,
        [stepper::<Moe>, stepper::<RotatedMoe>],
        |dir, manifest| {
            Ok(Box::new(super::bailing_offer::SplitOffer::new(
                tessera_bundle_core::offer(dir, manifest)?,
            )?))
        },
    )
}

pub(super) fn enable_tree_verify(cfg: &mut Config) -> Result<()> {
    if cfg.index.is_some() {
        return Err("compressed Ling tree verification is not supported".into());
    }
    cfg.base.tree_verify = true;
    Ok(())
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, true)
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, false)
}

pub fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

/// Engine weight paths to checkpoint stems.
pub(crate) fn rules(c: &Config, rotated: bool) -> Vec<Rule> {
    let mut rules: Vec<Rule> = vec![
        ("embed".into(), "model.word_embeddings".into()),
        ("norm".into(), "model.norm".into()),
        ("head".into(), "lm_head".into()),
    ];
    for (l, &kind) in c.layers.iter().enumerate() {
        let at = format!("{LAYERS}.{l}");
        let slot = c.slot(l);
        let attn = format!("{at}.attention");
        let (dst, table) = match kind {
            Mixing::Kda => (format!("kda.{slot}"), &KDA[..]),
            Mixing::Mla => {
                rules.push((format!("gate.{slot}"), format!("{attn}.g_proj")));
                if c.index.is_some() {
                    let dst = format!("csa.{slot}");
                    for name in ["w_kc", "w_vc"] {
                        rules.push((format!("{dst}.{name}"), format!("{attn}.{name}")));
                    }
                    for (field, name) in [
                        ("wq_b", "wq_b"),
                        ("wk", "wk"),
                        ("wk_gate", "wk_gate"),
                        ("wk_gate_ape", "wk_gate_ape"),
                        ("k_norm", "k_norm"),
                        ("weights_proj", "weights_proj"),
                    ] {
                        rules.push((
                            format!("{dst}.indexer.{field}"),
                            format!("{attn}.indexer.{name}"),
                        ));
                    }
                    (dst, &MLA[..])
                } else {
                    (format!("mla.{slot}"), &MLA[..])
                }
            }
        };
        rules.push((format!("{dst}.norm"), format!("{at}.input_layernorm")));
        let table: Vec<_> = table
            .iter()
            .copied()
            .filter(|(field, _)| !(c.index.is_some() && kind == Mixing::Mla && *field == "kv_b"))
            .collect();
        push_table(&mut rules, (&dst, &attn), &table);
        rules.push((
            format!("mlp_norm.{l}"),
            format!("{at}.post_attention_layernorm"),
        ));
        let dense = c.base.dense_layers as usize;
        if l < dense {
            for (f, s) in MLP {
                rules.push((format!("dense.{l}.{f}"), format!("{at}.mlp.{s}")));
            }
            continue;
        }
        push_moe(&mut rules, (&format!("moe.{}", l - dense), &at), rotated);
    }
    rules
}

fn push_table(rules: &mut Vec<Rule>, (dst, src): (&str, &str), table: &[(&str, &str)]) {
    for (f, name) in table {
        rules.push((format!("{dst}.{f}"), format!("{src}.{name}")));
    }
}

fn push_moe(rules: &mut Vec<Rule>, (mp, at): (&str, &str), rotated: bool) {
    rules.push((format!("{mp}.router"), format!("{at}.mlp.gate")));
    rules.push((
        format!("{mp}.router_bias"),
        format!("{at}.mlp.gate.expert_bias"),
    ));
    push_routed_mlp(
        rules,
        (&format!("{mp}.shared"), &format!("{at}.mlp.shared_experts")),
        (mp, "", &format!("{at}.mlp.experts")),
        rotated,
    );
}

/// MTP layer weight paths to checkpoint stems.
pub fn mtp_rules(layer: u64, rotated: bool) -> Vec<Rule> {
    let at = format!("{LAYERS}.{layer}");
    let mut rules: Vec<Rule> = vec![("embed".into(), "model.word_embeddings".into())];
    for f in ["enorm", "hnorm", "eh_proj"] {
        rules.push((f.into(), format!("{at}.{f}")));
    }
    rules.push(("norm".into(), format!("{at}.final_layernorm")));
    push_draft_layer(&mut rules, "", &at, rotated);
    rules
}

/// Gated MLA and MoE for Ling MTP and DSpark.
pub fn push_draft_layer(rules: &mut Vec<Rule>, dst: &str, at: &str, rotated: bool) {
    let attn = format!("{at}.attention");
    rules.push((format!("{dst}attn.norm"), format!("{at}.input_layernorm")));
    push_table(rules, (&format!("{dst}attn"), &attn), &MLA);
    rules.push((format!("{dst}gate"), format!("{attn}.g_proj")));
    let post = format!("{at}.post_attention_layernorm");
    rules.push((format!("{dst}mlp_norm"), post));
    push_moe(rules, (&format!("{dst}moe"), at), rotated);
}
