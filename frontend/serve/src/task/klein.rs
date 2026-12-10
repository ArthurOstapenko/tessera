//! Image generation pipelines (FLUX.2 klein and Ideogram 4.6).

use super::{Entry, Flag, Load, Pick};
use std::path::PathBuf;
use tessera_engine::Settings;
use tessera_image::ideogram::pipeline::{IdeogramOptions, MagicMode, spawn};
use tessera_tasks::Worker;
use tessera_tasks::klein::Klein;

super::entry!(Entry {
    task: "image",
    pick: Pick::Class("Flux2KleinPipeline"),
    flags: &[
        Flag::count("--image-size", "<px>"),
        Flag::text("--script", "<file.js>"),
    ],
    open,
});

const IDEOGRAM_FLAGS: &[Flag] = &[
    Flag::count("--image-size", "<px>"),
    Flag::count("--steps", "<n>"),
    Flag::text("--mu", "<f64>"),
    Flag::text("--std", "<f64>"),
    Flag::text("--alpha", "<f64>"),
    Flag::text("--guidance", "<f32>"),
    Flag::text("--transformer-dtype", "<form>"),
    Flag::text("--text-encoder-dtype", "<form>"),
    Flag::text("--magic-prompt", "<mode>"),
    Flag::text("--magic-prompt-dtype", "<form>"),
    Flag::text("--magic-prompt-head-dtype", "<form>"),
    Flag::text("--magic-prompt-url", "<url>"),
    Flag::text("--magic-prompt-model", "<name>"),
    Flag::switch("--no-magic-prompt-grammar"),
    Flag::switch("--fp8-attention"),
    Flag::switch("--no-snapback"),
    Flag::switch("--no-verify-caption"),
    Flag::text("--magic-prompt-url-key", "<key>"),
    Flag::text("--hive-text-key", "<key>"),
    Flag::text("--hive-visual-key", "<key>"),
    Flag::text("--script", "<file.js>"),
];

super::entry!(Entry {
    task: "image",
    pick: Pick::Class("Ideogram46Pipeline"),
    flags: IDEOGRAM_FLAGS,
    open: open_ideogram,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let largest = load.count("--image-size", 512);
    let (dir, config, progress) = (o.model.clone(), o.config.clone(), o.progress.clone());
    let script = load.given("--script").map(PathBuf::from);
    let loras = o.overlay_config()?.overlays;
    let klein = Worker::<Klein>::open(dir, settings, largest, config, loras, script, progress);
    load.picture(klein.map_err(|e| e.to_string())?);
    Ok(())
}

fn parse_float<T: std::str::FromStr>(load: &Load, flag: &str, default: T) -> Result<T, String> {
    match load.given(flag) {
        Some(v) => v
            .parse()
            .map_err(|_| format!("invalid value `{v}` for {flag}")),
        None => Ok(default),
    }
}

/// A secret from `flag`, else from the environment variable `var`.
fn secret(load: &Load, flag: &str, var: &str) -> Option<String> {
    load.given(flag)
        .map(str::to_string)
        .or_else(|| tessera_frontend_settings::env_secret(var))
}

fn open_ideogram(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let mut opts = IdeogramOptions::default();
    opts.largest = load.count("--image-size", opts.largest);
    opts.steps = load.count("--steps", opts.steps);
    if opts.steps == 0 {
        return Err("--steps must be at least 1".into());
    }
    opts.mu = parse_float(load, "--mu", opts.mu)?;
    opts.std = parse_float(load, "--std", opts.std)?;
    opts.alpha = parse_float(load, "--alpha", opts.alpha)?;
    opts.guidance = parse_float(load, "--guidance", opts.guidance)?;
    if !opts.mu.is_finite() || !opts.alpha.is_finite() || !opts.std.is_finite() || opts.std <= 0.0 {
        return Err("--mu and --alpha must be finite and --std finite and > 0".into());
    }
    if !opts.guidance.is_finite() || opts.guidance < 0.0 {
        return Err("--guidance must be finite and >= 0".into());
    }
    if let Some(dt) = load.given("--transformer-dtype") {
        opts.transformer_dtype = dt.to_string();
    }
    if let Some(dt) = load.given("--text-encoder-dtype") {
        opts.text_encoder_dtype = dt.to_string();
    }
    if let Some(dt) = load.given("--magic-prompt-dtype") {
        opts.magic_dtype = dt.to_string();
    }
    if let Some(dt) = load.given("--magic-prompt-head-dtype") {
        opts.magic_head_dtype = dt.to_string();
    }
    if load.on("--no-magic-prompt-grammar") {
        opts.magic_grammar = false;
    }
    opts.fp8_attention = load.on("--fp8-attention");
    if load.on("--no-snapback") {
        opts.snapback = false;
    }
    if load.on("--no-verify-caption") {
        opts.verify_caption = false;
    }
    opts.hive.text = secret(load, "--hive-text-key", "HIVE_TEXT_MODERATION_KEY");
    opts.hive.visual = secret(load, "--hive-visual-key", "HIVE_VISUAL_MODERATION_KEY");
    opts.script = load.given("--script").map(PathBuf::from);
    opts.loras = o.overlay_config()?.overlays;

    let mode = load.given("--magic-prompt").map(str::to_ascii_lowercase);
    opts.magic_mode = match (load.given("--magic-prompt-url"), mode.as_deref()) {
        (Some(_), Some("off" | "false" | "0")) => {
            return Err("--magic-prompt-url conflicts with --magic-prompt off".into());
        }
        (Some(url), _) => MagicMode::Remote {
            url: url.to_string(),
            model: load
                .given("--magic-prompt-model")
                .unwrap_or("magic-prompt-llm")
                .to_string(),
            api_key: secret(load, "--magic-prompt-url-key", "MAGIC_PROMPT_URL_KEY"),
        },
        (None, None) => opts.magic_mode,
        (None, Some("off" | "false" | "0")) => MagicMode::Off,
        (None, Some("local" | "on" | "true" | "1" | "qwen3-vl-lora")) => MagicMode::Local,
        (None, Some("auto")) => MagicMode::Auto,
        (None, Some(other)) => {
            return Err(format!(
                "unsupported --magic-prompt `{other}` (use off, auto, local, or --magic-prompt-url)"
            ));
        }
    };
    if load.given("--magic-prompt-model").is_some() && load.given("--magic-prompt-url").is_none() {
        return Err("--magic-prompt-model needs --magic-prompt-url".into());
    }

    let worker = spawn(
        o.model.clone(),
        settings,
        o.config.clone(),
        opts,
        o.progress.clone(),
    )
    .map_err(|e| e.to_string())?;
    load.picture(worker);
    Ok(())
}
