//! Streaming ASR, text and speech models, resident together.

#[cfg(test)]
mod live_test;

use super::{Beside, Flag, Load, draft, generate, mtp, transcribe};
use crate::start::Options;
use std::path::{Path, PathBuf};
use tessera_bundle::Overrides;
use tessera_engine::Settings;
use tessera_engine::sizer;
use tessera_recipe::{Files, fetch_hf};

/// A flag whose value is a count above zero.
const fn positive(name: &'static str) -> Flag {
    let check = |v: &str| v.parse::<usize>().is_ok_and(|n| n > 0);
    Flag {
        check,
        ..Flag::text(name, "<n>")
    }
}

/// The flags that only mean something with `--tts`.
const SPEECH: &[&str] = &[
    "--tts-manifest",
    "--tts-context",
    "--tts-slots",
    "--live-tts-ahead-ms",
    "--voc-strides",
    "--codec-path",
];

/// The flags that only mean something with `--draft` or `--mtp`.
const SPEC: &[&str] = &["--draft-quant", "--spec-adaptive", "--spec-len"];

const FLAGS: &[Flag] = &[
    Flag::text("--asr", "<path-or-hf-id>"),
    Flag::text("--asr-manifest", "<name>"),
    positive("--asr-batch"),
    Flag::switch("--asr-priority"),
    Flag::text("--vad", "<path-or-hf-id>"),
    Flag::text("--tts", "<path-or-hf-id>"),
    Flag::text("--tts-manifest", "<name>"),
    positive("--tts-context"),
    positive("--tts-slots"),
    Flag::count("--live-tts-ahead-ms", "<ms>"),
    Flag::text("--voc-strides", "<n,...>"),
    Flag::text("--codec-path", "<path>"),
    Flag::text("--manifest", "<name>"),
    Flag::text("--weight-dtype", "<form>"),
    Flag::switch("--reuse-prefix"),
    Flag::count("--prefix-marks", "<MiB>"),
];

super::serve_entry!("live" {
    flags: FLAGS,
    open,
});

super::serve_entry!("live" given ["--draft"] {
    flags: &[
        Flag::text("--draft", "<path>"),
        mtp::DRAFT_QUANT,
        draft::ADAPTIVE,
        draft::SPEC_LEN,
    ],
    open: open_draft,
});

super::serve_entry!("live" given ["--mtp"] {
    flags: &[mtp::MTP, draft::ADAPTIVE, draft::SPEC_LEN],
    open: open_mtp,
});

super::serve_entry!("live" given ["--draft", "--mtp"] {
    flags: &[],
    open: open_dual,
});

/// Refuses `--also`: a live task keeps every model resident.
pub(crate) fn unshared(options: &Options) -> Result<(), String> {
    let live = std::iter::once(options)
        .chain(&options.also)
        .any(|o| o.task == "live");
    match live && !options.also.is_empty() {
        true => Err("--task live cannot combine with --also".into()),
        false => Ok(()),
    }
}

/// Refuses settings a live server cannot honor.
pub(super) fn refuse(o: &Options) -> Result<(), String> {
    if !o.ranks.alone() {
        return Err("--task live cannot run over ranks".into());
    }
    let flags = super::flags_of("live");
    let owned = |flag: &str| flags.iter().any(|f| f.name == flag);
    if let Some(flag) = o.given.keys().find(|flag| !owned(flag)) {
        return Err(format!("{flag} does not apply to --task live"));
    }
    if !o.given.contains_key("--asr") {
        return Err("--task live needs --asr".into());
    }
    if let Some(flag) = SPEECH.iter().find(|flag| o.given.contains_key(**flag))
        && !o.given.contains_key("--tts")
    {
        return Err(format!("{flag} needs --tts"));
    }
    let has_spec = o.given.contains_key("--draft") || o.given.contains_key("--mtp");
    if let Some(flag) = SPEC.iter().find(|flag| o.given.contains_key(**flag))
        && !has_spec
    {
        return Err(format!("{flag} needs --draft or --mtp"));
    }
    if mtp::prefix_marks(o) > 0 && o.given.contains_key("--draft") {
        return Err("--prefix-marks only combines with native --mtp, not --draft".into());
    }
    Ok(())
}

/// A local path, or `hf:<owner>/<name>[@<rev>]` fetched to the cache.
fn companion(
    o: &Options,
    flag: &str,
    manifest: Option<&str>,
    allow_file: bool,
) -> Result<Option<PathBuf>, String> {
    let Some(spec) = o.given.get(flag).and_then(|v| v.last()).map(String::as_str) else {
        return Ok(None);
    };
    let path = Path::new(spec);
    if path.is_dir() || (allow_file && path.is_file()) {
        return Ok(Some(path.to_path_buf()));
    }
    let repo = spec.strip_prefix("hf:").filter(|r| r.contains('/'));
    let kind = if allow_file { "path" } else { "directory" };
    let repo = repo
        .ok_or_else(|| format!("{flag} {spec}: not a {kind} or hf:<owner>/<name>[@<revision>]"))?;
    let settings = tessera_frontend_settings::read();
    let cache = (settings.recipes.as_deref())
        .ok_or_else(|| format!("{flag} {spec}: fetching needs a recipe cache directory"))?;
    // Sizing reads tensor headers only.
    let files = if sizer::counting() {
        Files::Headers
    } else {
        Files::Whole
    };
    let at = (files, manifest);
    let token = settings.hf_token.as_deref();
    fetch_hf(repo, cache, token, &o.progress, at)
        .map(Some)
        .map_err(|e| format!("fetch {flag} {spec}: {e}"))
}

fn draft_dir(load: &Load) -> Result<PathBuf, String> {
    if load.given("--draft") == Some("auto") {
        return Ok(load.options.model.clone());
    }
    Ok(companion(load.options, "--draft", None, false)?.expect("--draft is given"))
}

/// Loads resident ASR, VAD, and optional TTS companions.
fn open_companions(load: &Load, settings: &Settings) -> Result<(), String> {
    let o = load.options;
    refuse(o)?;
    let manifest = load.given("--asr-manifest");
    let dir = companion(o, "--asr", manifest, false)?.expect("--asr is given");
    let vad = companion(o, "--vad", None, false)?.map(|p| p.display().to_string());
    let extras = tessera_realtime::Extras {
        manifest,
        max_batch: Some(load.count("--asr-batch", 1) as u64),
        vad: vad.as_deref(),
        diarizer: None,
        diarizer_manifest: None,
    };
    let none = Overrides::default();
    let frames = transcribe::FRAMES;
    let opened = tessera_realtime::open(&dir, extras, &none, settings, &o.progress, frames)?;
    let manifest = load.given("--tts-manifest");
    let speech = match companion(o, "--tts", manifest, false)? {
        Some(dir) => {
            let codec = companion(o, "--codec-path", None, true)?;
            let (slots, context) = (
                load.count("--tts-slots", o.slots),
                load.count("--tts-context", o.max_model_len),
            );
            let strides = load.given("--voc-strides");
            let loaded = tessera_speech::open(
                &dir,
                manifest,
                codec.as_deref(),
                strides,
                slots,
                context,
                settings,
            )?;
            if let Some(gates) = &load.priority {
                let input = gates.input.clone();
                loaded
                    .speech
                    .before_step(Box::new(move || input.yield_to()))?;
            }
            Some(loaded.speech)
        }
        None => None,
    };
    *load.beside.lock().expect("the beside lock") = Beside {
        asr: Some(opened.asr),
        speech,
    };
    Ok(())
}

/// Loads ASR and speech first, then the text model.
fn open(load: &Load, settings: Settings) -> Result<(), String> {
    open_companions(load, &settings)?;
    generate::open(load, settings)
}

fn open_draft(load: &Load, settings: Settings) -> Result<(), String> {
    open_companions(load, &settings)?;
    let dir = draft_dir(load)?;
    draft::open_dflash(load, settings, &dir, None)
}

fn open_mtp(load: &Load, settings: Settings) -> Result<(), String> {
    open_companions(load, &settings)?;
    mtp::open(load, settings)
}

fn open_dual(load: &Load, settings: Settings) -> Result<(), String> {
    open_companions(load, &settings)?;
    let dir = draft_dir(load)?;
    mtp::open_dual_at(load, settings, &dir)
}
