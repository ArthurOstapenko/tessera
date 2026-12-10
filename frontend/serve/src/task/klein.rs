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
    Flag::switch("--no-snapback"),
    Flag::switch("--no-verify-caption"),
    Flag::text("--hive-api-key", "<key>"),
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

fn open_ideogram(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let mut opts = IdeogramOptions::default();
    opts.largest = load.count("--image-size", opts.largest);
    opts.steps = load.count("--steps", opts.steps);
    opts.mu = parse_float(load, "--mu", opts.mu)?;
    opts.std = parse_float(load, "--std", opts.std)?;
    opts.alpha = parse_float(load, "--alpha", opts.alpha)?;
    opts.guidance = parse_float(load, "--guidance", opts.guidance)?;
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
    if load.on("--no-snapback") {
        opts.snapback = false;
    }
    if load.on("--no-verify-caption") {
        opts.verify_caption = false;
    }
    opts.hive_api_key = load
        .given("--hive-api-key")
        .map(str::to_string)
        .or_else(|| tessera_frontend_settings::env_secret("HIVE_API_KEY"));
    opts.script = load.given("--script").map(PathBuf::from);
    opts.loras = o.overlay_config()?.overlays;

    if let Some(url) = load.given("--magic-prompt-url") {
        let model = load
            .given("--magic-prompt-model")
            .unwrap_or("magic-prompt-llm")
            .to_string();
        let api_key = tessera_frontend_settings::env_secret("MAGIC_PROMPT_API_KEY");
        opts.magic_mode = MagicMode::Remote {
            url: url.to_string(),
            model,
            api_key,
        };
    } else if let Some(mode) = load.given("--magic-prompt") {
        opts.magic_mode = match mode.to_ascii_lowercase().as_str() {
            "off" | "false" | "0" => MagicMode::Off,
            "local" | "on" | "true" | "1" | "qwen3-vl-lora" => MagicMode::Local,
            "auto" => MagicMode::Auto,
            other => {
                return Err(format!(
                    "unsupported --magic-prompt `{other}` (use off, auto, local, or --magic-prompt-url)"
                ));
            }
        };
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
