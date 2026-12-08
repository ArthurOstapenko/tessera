//! Qwen3-ASR Hugging Face and EXLR8 checkpoints.

use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, parse_keys};
use tessera_bundle_core::names::{Rule, rules as parse_rules};
use tessera_bundle_core::parts::{Cut, Part, from_offer};
use tessera_bundle_core::{DecoderAudio, Loaded, LoadedAudio, LoadedVision, pull_raw, streamed};
use tessera_checkpoint::Offer;
use tessera_engine::Linear;
use tessera_engine::qwen3_asr::{AudioConfig, Config, audio_program, text_program, text_stepper};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const AUDIO_RULES: &str = include_str!("../../names/qwen3_asr_audio.json");

fn text_rules(arch: &Arch, offer: &dyn Offer, user: &[Rule]) -> Vec<Rule> {
    let mut out = arch.rules();
    let has_t = offer
        .slices()
        .iter()
        .any(|s| s.name.starts_with("thinker."));
    let p = if has_t { "thinker." } else { "" };
    for (k, v) in [
        ("embed", "model.embed_tokens"),
        ("norm", "model.norm"),
        ("head", "lm_head"),
    ] {
        out.push((k.into(), format!("{p}{v}")));
    }
    out.extend_from_slice(user);
    out
}

fn build(arch: &Arch, ask: &Ask, is_step: bool) -> Result<Built> {
    let mut c = parse_keys(ask.json, |k| Config::read(k, ask.sizes[0], ask.sizes[1]))?;
    let offer = tessera_bundle_core::offer(ask.dir, ask.manifest)?;
    let rules = text_rules(arch, offer.as_ref(), ask.user);
    if is_step {
        c.text.stack.steps = ask.steps;
        c.text.stack.taps = ask.taps.to_vec();
    }
    let g = if is_step {
        text_stepper(&c.text)
    } else {
        text_program(&c.text)
    };
    streamed(g, offer, c.text.stack.layers, rules)
}

fn part(arch: &Arch, cut: &Cut) -> Result<Part> {
    let [seqs, ctx] = cut.sized(256);
    let c = parse_keys(cut.json, |k| Config::read(k, seqs, ctx))?;
    let offer = tessera_bundle_core::offer(&cut.dir, cut.manifest)?;
    let r = text_rules(arch, offer.as_ref(), &[]);
    let (g, d, u) = (text_stepper(&c.text), cut.dir.clone(), cut.user.to_vec());
    from_offer(
        g,
        d,
        cut.manifest,
        c.text.stack.layers,
        r,
        u,
        cut.json.into(),
    )
}

fn audio(ask: &Ask) -> Result<Option<DecoderAudio>> {
    let c = parse_keys(ask.json, |k| Config::read(k, ask.sizes[0], ask.sizes[1]))?;
    let a = &c.audio;
    Ok(Some(DecoderAudio {
        kind: "qwen3_asr",
        dir: ask.dir.to_path_buf(),
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        audio_token: c.audio_token_id,
        d_model: a.d_model as usize,
        n_window: a.n_window as usize,
        n_window_infer: a.n_window_infer as usize,
        max_frames: a.max_frames as usize,
    }))
}

tessera_bundle_core::audio!("qwen3_asr", load_audio);

/// Loads audio encoder weights from a `DecoderAudio` descriptor.
fn load_audio(aud: &DecoderAudio) -> Result<LoadedAudio> {
    let acfg = parse_keys(&aud.json, |k| AudioConfig::read(k, aud.max_frames as u64))?;
    let offer = tessera_bundle_core::offer(&aud.dir, aud.manifest.as_deref())?;
    let graph = audio_program::<Linear>(&acfg);
    let rules = parse_rules(AUDIO_RULES).expect("the repository has Qwen3-ASR audio rules");
    let (raw, pins) = pull_raw(&graph, offer.as_ref(), acfg.layers, &[&rules], &|_| None)?;
    let weights = raw.into_iter().map(Loaded::into_weight).collect();
    Ok(LoadedAudio {
        stages: vec![LoadedVision {
            graph,
            weights,
            pins,
            newline: None,
            pos_embed: None,
        }],
        tensors: Vec::new(),
    })
}

tessera_bundle_core::arch!(
    "qwen3_asr",
    [Spot::Type("qwen3_asr"), Spot::Class("Qwen3ASRForConditionalGeneration")],
    rules: include_str!("../../names/qwen3_asr.json"),
    step: |a, k| build(a, k, true),
    forward: |a, k| build(a, k, false),
    part: part,
    audio: audio,
);
