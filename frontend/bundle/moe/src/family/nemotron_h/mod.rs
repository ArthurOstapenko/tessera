//! Nemotron-H and Nemotron-3.5-Transcribe weight loading and EXLR8 mapping.

mod audio;
#[cfg(test)]
mod audio_test;
#[cfg(test)]
mod nemotron_h_test;

use super::ergo::{ErgoOffer, Swap, plain_elem};
use std::collections::HashSet;
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{
    Arch, Ask, Built, Spot, overlaid, parse_keys, push_rules, streamed,
};
use tessera_bundle_core::names::{Rule, has_rotated_experts};
use tessera_bundle_core::parts::{Cut, Part, from_opened};
use tessera_checkpoint::{Offer, Slice};
use tessera_engine::PleConfig;
use tessera_engine::nemotron_h::{
    BlockKind, Config, program, program_rotated, stepper, stepper_host_embed, stepper_rotated,
    stepper_rotated_host_embed,
};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

tessera_bundle_core::arch!(
    "nemotron_h",
    [
        Spot::Type("nemotron_h"),
        Spot::Class("NemotronHForCausalLM"),
        Spot::Type("nemo_speechlm"),
        Spot::Class("Nemotron3_5TranscribeForConditionalGeneration"),
    ],
    step: |_, ask| build(ask, true),
    forward: |_, ask| build(ask, false),
    part: part,
    ple: ple,
    audio: audio::descriptor,
);

const EMBED_STEMS: [&str; 3] = [
    "llm.model.embed_tokens",
    "backbone.embeddings",
    "model.embed_tokens",
];

fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

pub(crate) fn wrap_offer(inner: Box<dyn Offer>) -> Box<dyn Offer> {
    Box::new(ErgoOffer::swapping(inner, needs_swap))
}

fn open(dir: &Path, manifest: Option<&str>) -> Result<Box<dyn Offer>> {
    Ok(wrap_offer(tessera_bundle_core::offer(dir, manifest)?))
}

fn load_ple(ask: &Ask, cfg: &Config) -> Result<Option<PleConfig>> {
    if cfg.tied || ask.overrides.uses_device_embed() {
        return Ok(None);
    }
    let want = [cfg.stack.vocab as usize, cfg.stack.hidden as usize];
    tessera_bundle_core::family::host_embed_named(
        ask.dir,
        ask.manifest,
        ask.user,
        &EMBED_STEMS,
        Some(want),
    )
}

fn ple(ask: &Ask, _: &tessera_bundle_core::Weights) -> Result<Option<PleConfig>> {
    load_ple(ask, &parse_config(ask.json, ask.sizes)?)
}

/// Widens routed FFN to match 128-padded EXLR8 expert slices.
fn adjust_padded_ffn(cfg: &mut Config, slices: &[Slice]) {
    for s in slices {
        let bare = s.name.strip_suffix(".weight").unwrap_or(&s.name);
        if bare.ends_with(".mlp.experts.up")
            && let [e, ffn, h] = s.shape.as_slice()
            && *e as u64 == cfg.experts
            && *h as u64 == cfg.stack.hidden
            && *ffn as u64 > cfg.stack.ffn
            && ffn.is_multiple_of(128)
        {
            cfg.stack.ffn = *ffn as u64;
            return;
        }
    }
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    cfg.multimodal |= audio::has_audio(ask.json);
    let raw = tessera_bundle_core::offer(ask.dir, ask.manifest)?;
    let raw = overlaid(raw, ask.overrides.dense_overlay(), ask.manifest)?;
    let offer = wrap_offer(raw);
    let slices = offer.slices();
    adjust_padded_ffn(&mut cfg, &slices);
    let make = |c: &Config, rotated: bool| rules_with(c, rotated, &slices);
    type Trace = fn(&Config) -> tessera_engine::Graph;
    let [step_fn, rot_step_fn]: [Trace; 2] = if is_step && load_ple(ask, &cfg)?.is_some() {
        [stepper_host_embed, stepper_rotated_host_embed]
    } else {
        [stepper, stepper_rotated]
    };
    streamed(
        offer,
        ask,
        is_step,
        cfg,
        |c| &mut c.stack,
        make,
        [program, step_fn, program_rotated, rot_step_fn],
    )
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let mut cfg = parse_config(cut.json, cut.sized(256))?;
    cfg.multimodal |= audio::has_audio(cut.json);
    let slices = open(&cut.dir, cut.manifest)?.slices();
    adjust_padded_ffn(&mut cfg, &slices);
    let layers = cfg.stack.layers;
    let make = move |c: &Config, rotated: bool| rules_with(c, rotated, &slices);
    from_opened(cut, cfg, layers, make, [stepper, stepper_rotated], open)
}

struct Layout {
    prefix: &'static str,
    head: &'static str,
    embed: &'static str,
    norm: &'static str,
    fp32_mamba: bool,
    stacked_experts: bool,
    mlp_shared: HashSet<usize>,
}

fn inspect_layout(slices: &[Slice]) -> Layout {
    let has = |p: &str| slices.iter().any(|s| s.name.starts_with(p));
    let (prefix, head) = if has("llm.model.") {
        ("llm.model.", "llm.lm_head")
    } else if has("backbone.") {
        ("backbone.", "lm_head")
    } else {
        ("model.", "lm_head")
    };
    let embed = if has("backbone.embeddings") {
        "backbone.embeddings"
    } else if prefix == "llm.model." {
        "llm.model.embed_tokens"
    } else if prefix == "backbone." {
        "backbone.embed_tokens"
    } else {
        "model.embed_tokens"
    };
    let norm = if has("backbone.norm_f") {
        "backbone.norm_f"
    } else if prefix == "llm.model." {
        "llm.model.norm"
    } else if prefix == "backbone." {
        "backbone.norm"
    } else {
        "model.norm"
    };
    let fp32_mamba = slices
        .iter()
        .any(|s| s.name.contains(".mixer._fp32_params."));
    let stacked_experts = slices
        .iter()
        .any(|s| s.name.ends_with(".mixer.experts.gate_and_up_projs"));
    let layer_pfx = format!("{prefix}layers.");
    let mlp_shared = slices
        .iter()
        .filter_map(|s| {
            let (layer, tail) = s.name.strip_prefix(&layer_pfx)?.split_once('.')?;
            tail.starts_with("mlp.shared_experts.")
                .then(|| layer.parse().ok())?
        })
        .collect();
    Layout {
        prefix,
        head,
        embed,
        norm,
        fp32_mamba,
        stacked_experts,
        mlp_shared,
    }
}

/// Maps traced Nemotron-H weights to checkpoint tensor stems.
pub fn rules(c: &Config, slices: &[Slice]) -> Vec<Rule> {
    rules_with(c, has_rotated_experts(slices), slices)
}

fn rules_with(c: &Config, rotated: bool, slices: &[Slice]) -> Vec<Rule> {
    let lay = inspect_layout(slices);
    let mut out = vec![
        ("embed".into(), lay.embed.into()),
        ("norm".into(), lay.norm.into()),
    ];
    if !c.tied {
        out.push(("head".into(), lay.head.into()));
    }
    const MAMBA_MAIN: &str = "gate=mixer.in_proj[+] x=mixer.in_proj[+] b=mixer.in_proj[+] \
        c=mixer.in_proj[+] dt=mixer.in_proj[+] \
        conv_x=mixer.conv1d[+] conv_x_bias=mixer.conv1d.bias[+] \
        conv_b=mixer.conv1d[+] conv_b_bias=mixer.conv1d.bias[+] \
        conv_c=mixer.conv1d[+] conv_c_bias=mixer.conv1d.bias[+] \
        norm=mixer.norm out=mixer.out_proj";
    const MAMBA_FP32: &str = "dt_bias=mixer._fp32_params.dt_bias \
        a_log=mixer._fp32_params.A_log d=mixer._fp32_params.D";
    const MAMBA_PLAIN: &str = "dt_bias=mixer.dt_bias a_log=mixer.A_log d=mixer.D";
    const ATTN: &str = "q=mixer.q_proj k=mixer.k_proj v=mixer.v_proj o=mixer.o_proj";
    const MLP: &str = "up=mixer.up_proj down=mixer.down_proj";
    const ROT_EX: &str =
        "signs_in signs_out up up_su=up.su up_sv=up.sv down down_su=down.su down_sv=down.sv";
    for (l, kind) in c.blocks.iter().enumerate() {
        let src = format!("{}layers.{l}", lay.prefix);
        out.push((format!("layers.{l}.norm"), format!("{src}.norm")));
        match kind {
            BlockKind::Mamba => {
                let dst = format!("layers.{l}.mamba");
                push_rules(&mut out, &dst, &src, MAMBA_MAIN);
                let fp = if lay.fp32_mamba {
                    MAMBA_FP32
                } else {
                    MAMBA_PLAIN
                };
                push_rules(&mut out, &dst, &src, fp);
            }
            BlockKind::Attention => {
                push_rules(&mut out, &format!("layers.{l}.attn"), &src, ATTN);
            }
            BlockKind::Mlp => {
                push_rules(&mut out, &format!("layers.{l}.mlp"), &src, MLP);
            }
            BlockKind::Moe => {
                let dst = format!("layers.{l}.moe");
                push_rules(
                    &mut out,
                    &dst,
                    &src,
                    "router=mixer.gate router_bias=mixer.gate.e_score_correction_bias",
                );
                if c.shared_ffn > 0 {
                    let sh = if lay.mlp_shared.contains(&l) {
                        "shared.up=mlp.shared_experts.up_proj \
                         shared.down=mlp.shared_experts.down_proj"
                    } else {
                        "shared.up=mixer.shared_experts.up_proj \
                         shared.down=mixer.shared_experts.down_proj"
                    };
                    push_rules(&mut out, &dst, &src, sh);
                }
                if rotated {
                    push_rules(&mut out, &dst, &format!("{src}.mlp.experts"), ROT_EX);
                } else if lay.stacked_experts {
                    push_rules(
                        &mut out,
                        &dst,
                        &src,
                        "up=mixer.experts.gate_and_up_projs down=mixer.experts.down_projs",
                    );
                } else {
                    push_rules(
                        &mut out,
                        &dst,
                        &src,
                        "up=mixer.experts.{}.up_proj down=mixer.experts.{}.down_proj",
                    );
                }
            }
        }
    }
    out
}

fn needs_swap(s: &Slice) -> Option<Swap> {
    let elem = plain_elem(s.stored)?;
    let bare = s.name.strip_suffix(".weight").unwrap_or(&s.name);
    let stacked = bare.ends_with(".mixer.experts.gate_and_up_projs")
        || bare.ends_with(".mixer.experts.down_projs");
    if !stacked {
        return None;
    }
    let [outer, rows, cols] = *s.shape.as_slice() else {
        return None;
    };
    Some(Swap {
        outer,
        rows,
        cols,
        elem,
    })
}
