//! Image pipelines: FLUX klein, Qwen-Image and Ideogram 4.6.

use super::{Flag, Load};
use std::path::PathBuf;
use tessera_engine::Settings;
use tessera_image::ideogram::pipeline::{IdeogramOptions, MagicMode, spawn};
use tessera_images::klein::{Klein, Painting};
use tessera_images::qwen_image::QwenImage;

const FLAGS: &[Flag] = &[
    Flag::count("--image-size", "<px>"),
    Flag::text("--manifest", "<name>"),
    Flag::text("--script", "<file.js>"),
];

super::serve_entry!("image" class "Flux2KleinPipeline" {
    flags: FLAGS,
    open,
});

super::serve_entry!("image" class "Flux3DistilledModularPipeline" {
    flags: FLAGS,
    open,
});

const IDEOGRAM_FLAGS: &[Flag] = &[
    Flag::count("--image-size", "<px>"),
    Flag::text("--image-lora-dir", "<dir>"),
    Flag::text("--image-lora-dtype", "<form>"),
    Flag::count("--image-lora-cache-mib", "<MiB, default memory/4>"),
    Flag::text("--image-lora-disk", "<dir>"),
    Flag::count("--image-lora-disk-mib", "<MiB>"),
    Flag::text(
        "--image-lora-defaults",
        "<recommended|steps=N,guidance=G,snapback=on|off>",
    ),
    Flag::count("--image-ref-cache-mib", "<MiB>"),
    Flag::count("--image-text-cache-mib", "<MiB>"),
    Flag::count("--image-output-pixels", "<pixels>"),
    Flag::count("--image-wait", "<s>"),
    Flag::count("--image-upload-mib", "<MiB>"),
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
    Flag::switch("--magic-prompt-prefix-cache"),
    Flag::switch("--fp8-attention"),
    Flag::switch("--device-euler"),
    Flag::switch("--magic-prompt-cross-batch"),
    Flag::count("--magic-prompt-lookahead", "<tokens>"),
    Flag::count("--magic-prompt-slots", "<n>"),
    Flag::count("--fp8-attention-steps", "<n>"),
    Flag::switch("--no-snapback"),
    Flag::switch("--no-verify-caption"),
    Flag::text("--magic-prompt-url-key", "<key>"),
    Flag::text("--magic-prompt-key", "<key>"),
    Flag::switch("--no-strip-bboxes"),
    Flag::text("--hive-text-key", "<key>"),
    Flag::text("--hive-visual-key", "<key>"),
    Flag::text("--script", "<file.js>"),
];

super::serve_entry!("image" class "Ideogram46Pipeline" {
    flags: IDEOGRAM_FLAGS,
    open: open_ideogram,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let largest = load.count("--image-size", 512);
    let (dir, config, progress) = (o.model.clone(), o.config.clone(), o.progress.clone());
    let script = load.given("--script").map(PathBuf::from);
    let loras = o.overlay_config()?.overlays;
    let lower = super::forward_lower(load);
    let klein = Painting::<Klein>::open(
        dir,
        settings,
        largest,
        (config, lower),
        loras,
        script,
        progress,
    );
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
    if !o.ranks.alone() {
        return Err("Ideogram serve cannot split a model with --rank or --peers. Start one server for each GPU.".into());
    }
    let mut opts = IdeogramOptions::default();
    opts.largest = load.count("--image-size", opts.largest);
    opts.adapters.configure(|key| load.given(key))?;
    let mib = load.count("--image-ref-cache-mib", opts.ref_cache_bytes >> 20);
    opts.ref_cache_bytes = mib
        .checked_mul(1 << 20)
        .ok_or("reference cache size overflow")?;
    let mib = load.count("--image-text-cache-mib", opts.text_cache_bytes >> 20);
    opts.text_cache_bytes = mib.checked_mul(1 << 20).ok_or("text cache size overflow")?;
    opts.output_pixels = load.count("--image-output-pixels", opts.output_pixels);
    let wait = load.count("--image-wait", opts.wait.as_secs() as usize);
    opts.wait = std::time::Duration::from_secs(wait as u64);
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
    opts.magic_cross_batch = load.on("--magic-prompt-cross-batch");
    opts.magic_lookahead = load.count("--magic-prompt-lookahead", opts.magic_lookahead);
    opts.magic_slots = load.count("--magic-prompt-slots", opts.magic_slots);
    opts.magic_prefix_cache = load.on("--magic-prompt-prefix-cache");
    opts.device_euler = load.on("--device-euler");
    opts.fp8_attention = load.on("--fp8-attention");
    let late = load.given("--fp8-attention-steps");
    let late = late.map(str::parse).transpose();
    opts.fp8_attention_steps = late.map_err(|e| format!("--fp8-attention-steps: {e}"))?;
    opts.shape = o.knobs();
    opts.warm = o.warm;
    opts.snapback = !load.on("--no-snapback");
    if load.on("--no-verify-caption") {
        opts.verify_caption = false;
    }
    opts.hive.text = secret(load, "--hive-text-key", "HIVE_TEXT_MODERATION_KEY");
    opts.hive.visual = secret(load, "--hive-visual-key", "HIVE_VISUAL_MODERATION_KEY");
    opts.script = load.given("--script").map(PathBuf::from);
    opts.loras = o.overlay_config()?.overlays;

    opts.magic_mode = MagicMode::from_flags(&|flag| load.given(flag), &|flag, var| {
        secret(load, flag, var)
    })?;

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

super::serve_entry!("image" class "QwenImage21Pipeline" {
    flags: &[
        Flag::count("--image-size", "<px>"),
        Flag::text("--manifest", "<name>"),
    ],
    open: qwen,
});

fn qwen(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let largest = load.count("--image-size", 1024);
    let (dir, config, progress) = (o.model.clone(), o.config.clone(), o.progress.clone());
    let lower = super::forward_lower(load);
    let qwen = Painting::<QwenImage>::open(dir, settings, largest, (config, lower), progress);
    load.picture(qwen.map_err(|e| e.to_string())?);
    Ok(())
}

/// Largest edit upload of the image tasks in `probe`.
pub(crate) fn upload_cap(probe: &crate::start::Options) -> Result<Option<usize>, String> {
    // Loading image servers answer large edits with 503, not 413.
    let mut upload = None;
    let served = std::iter::once(probe).chain(&probe.also);
    for o in served.filter(|o| o.task == "image") {
        let bytes = tessera_image::http::upload_bytes(o.given("--image-upload-mib"))?;
        upload = upload.max(Some(bytes));
    }
    Ok(upload)
}

/// Whether large edits pass: models load, or a painter edits.
pub(crate) fn edits(models: Option<&tessera_routes::Models>) -> bool {
    let takes = |m: &tessera_routes::Model| m.image.as_ref().is_some_and(|p| p.supports_edits());
    let open = |(_, slot): &(String, tessera_routes::Slot)| slot.get().is_none_or(takes);
    models.is_none_or(|all| all.named.iter().any(open))
}
