//! Binds `NemotronAsrStreamRunner` and `SileroVad` to `StreamAsr`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_bundle::Overrides;
use tessera_bundle::family::nemotron_asr_stream::{
    AsrSessionConfig, AsrStreamError, NemotronAsrSession, NemotronAsrStreamRunner,
};
use tessera_bundle::family::silero_vad::{SileroVad, SileroVadState};
use tessera_engine::progress::Progress;
use tessera_engine::{Settings, note};
use tessera_recipe::{Files, fetch_hf};
use tessera_tasks::Error;
use tessera_tasks::api::{
    AsrStream, Refused, StreamAsr, StreamAsrConfig, StreamAsrInfo, Tokens, TranscriptDelta,
    VadDetector,
};
use tessera_tokenize::hf::Hf;

struct HfTokens(Hf);

impl Tokens for HfTokens {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.0.encode(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.0.decode(ids)
    }
}

fn map_error(err: AsrStreamError) -> Error {
    match err {
        AsrStreamError::InvalidConfig { field, message } => Box::new(Refused(message, field)),
        AsrStreamError::Runtime(message) => message.into(),
    }
}

fn map_config(cfg: &StreamAsrConfig) -> AsrSessionConfig {
    AsrSessionConfig {
        language: cfg.language.clone(),
        lookahead: cfg.lookahead,
    }
}

struct SileroVadDetector {
    vad: Arc<SileroVad>,
    state: SileroVadState,
}

impl VadDetector for SileroVadDetector {
    fn frame_samples(&self) -> usize {
        self.vad.frame_samples()
    }

    fn step(&mut self, pcm_16k: &[f32]) -> Result<f32, Error> {
        self.vad.step(&mut self.state, pcm_16k).map_err(Into::into)
    }

    fn reset(&mut self) {
        self.state.reset();
    }
}

struct NemotronStreamSession(NemotronAsrSession);

impl AsrStream for NemotronStreamSession {
    fn push_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<TranscriptDelta>, Error> {
        let deltas = self.0.push_pcm_16k(pcm_16k).map_err(map_error)?;
        Ok(deltas
            .into_iter()
            .map(|d| TranscriptDelta {
                text: d.text,
                is_final: d.is_final,
            })
            .collect())
    }

    fn flush(&mut self) -> Result<TranscriptDelta, Error> {
        let tail = self.0.flush().map_err(map_error)?;
        Ok(TranscriptDelta {
            text: tail.text,
            is_final: tail.is_final,
        })
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.0.reset().map_err(map_error)
    }
}

struct NemotronStreamAsr {
    runner: NemotronAsrStreamRunner,
    vad: Option<Arc<SileroVad>>,
}

impl StreamAsr for NemotronStreamAsr {
    fn info(&self) -> StreamAsrInfo {
        let i = self.runner.info();
        StreamAsrInfo {
            model: i.model,
            sample_rate: i.sample_rate,
            frame_ms: i.frame_ms,
            default_lookahead: i.default_lookahead,
            supported_lookaheads: i.supported_lookaheads,
        }
    }

    fn open_stream(&self, cfg: &StreamAsrConfig) -> Result<Box<dyn AsrStream>, Error> {
        let session = self
            .runner
            .open_stream(&map_config(cfg))
            .map_err(map_error)?;
        Ok(Box::new(NemotronStreamSession(session)))
    }

    fn open_vad(&self) -> Option<Box<dyn VadDetector>> {
        let vad = self.vad.as_ref()?.clone();
        let state = vad.new_state();
        Some(Box::new(SileroVadDetector { vad, state }))
    }

    fn transcribe(&self, pcm_16k: &[f32], cfg: &StreamAsrConfig) -> Result<String, Error> {
        self.runner
            .transcribe(pcm_16k, &map_config(cfg))
            .map_err(map_error)
    }
}

fn resolve_vad_dir(spec: &str, progress: &Progress) -> Result<PathBuf, String> {
    let path = Path::new(spec);
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    if spec.contains('/') {
        let cfg = tessera_frontend_settings::read();
        let cache = cfg
            .recipes
            .as_deref()
            .ok_or_else(|| "cannot fetch --vad without a cache directory".to_string())?;
        return fetch_hf(
            spec,
            cache,
            cfg.hf_token.as_deref(),
            progress,
            (Files::Whole, None),
        )
        .map_err(|e| format!("fetch --vad {spec}: {e}"));
    }
    Err(format!("VAD model directory not found: {spec}"))
}

/// Loaded tokenizer and streaming ASR handle for serving.
pub struct Opened {
    pub tokens: Arc<dyn Tokens>,
    pub asr: Arc<dyn StreamAsr>,
}

/// Loads a streaming ASR model and optional Silero VAD runner.
pub fn open(
    dir: &Path,
    manifest: Option<&str>,
    vad_spec: Option<&str>,
    overrides: &Overrides,
    settings: &Settings,
    progress: &Progress,
    max_frames: u64,
) -> Result<Opened, String> {
    let tokens = Hf::open_dir(dir).map_err(|e| e.to_string())?;
    let runner = NemotronAsrStreamRunner::open_with(dir, manifest, overrides, settings, max_frames)
        .map_err(|e| e.to_string())?;
    let vad = match vad_spec {
        Some(spec) => {
            let vad_dir = resolve_vad_dir(spec, progress)?;
            let loaded = SileroVad::open(&vad_dir, settings)?;
            note!(progress, "vad: silero_vad ({})", loaded.device());
            Some(Arc::new(loaded))
        }
        None => None,
    };
    Ok(Opened {
        tokens: Arc::new(HfTokens(tokens)),
        asr: Arc::new(NemotronStreamAsr { runner, vad }),
    })
}
