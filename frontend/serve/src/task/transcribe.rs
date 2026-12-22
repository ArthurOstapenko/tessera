//! Streaming ASR, offline transcription, and standalone speaker diarization.

use super::{Flag, Load};
use tessera_engine::Settings;

/// Encoder frames the streaming ASR holds for an offline clip.
pub(super) const FRAMES: u64 = 1024;

const FLAGS: &[Flag] = &[
    Flag::text("--manifest", "<name>"),
    Flag::text("--vad", "<path-or-hf-id>"),
    Flag::text("--diarizer", "<path-or-hf-id>"),
    Flag::text("--diarizer-manifest", "<name>"),
];

super::serve_entry!("transcribe" {
    flags: FLAGS,
    open,
});

/// Whether `config.json` names a standalone speaker diarizer.
pub(crate) fn is_diarizer(o: &crate::start::Options) -> Result<bool, String> {
    let path = o.model.join("config.json");
    let Some(cfg) = o
        .config
        .object("config.json", &path)
        .map_err(|e| e.to_string())?
    else {
        return Ok(false);
    };
    let by_type = cfg.get("model_type").and_then(|v| v.as_str()) == Some("nemotron3_diarization");
    let by_arch = cfg
        .get("architectures")
        .and_then(|v| v.as_array())
        .is_some_and(|a| {
            a.iter()
                .any(|v| v.as_str() == Some("Nemotron3DiarizationForAudioFrameClassification"))
        });
    Ok(by_type || by_arch)
}

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    if is_diarizer(o)? {
        for flag in ["--vad", "--diarizer", "--diarizer-manifest"] {
            if load.given(flag).is_some() {
                return Err(format!("{flag} is not supported on a standalone diarizer"));
            }
        }
        let tessera_realtime::OpenedDiarize { tokens, diarize } = tessera_realtime::open_diarize(
            &o.model,
            load.given("--manifest"),
            &o.config,
            &settings,
            &o.progress,
        )?;
        load.fill(tokens, |m| m.diarize = Some(diarize));
        return Ok(());
    }
    let extras = tessera_realtime::Extras {
        manifest: load.given("--manifest"),
        max_batch: None,
        vad: load.given("--vad"),
        diarizer: load.given("--diarizer"),
        diarizer_manifest: load.given("--diarizer-manifest"),
    };
    let tessera_realtime::Opened {
        tokens,
        asr,
        diarize,
    } = tessera_realtime::open(&o.model, extras, &o.config, &settings, &o.progress, FRAMES)?;
    load.fill(tokens, |m| {
        m.stream_asr = Some(asr);
        m.diarize = diarize;
    });
    Ok(())
}
