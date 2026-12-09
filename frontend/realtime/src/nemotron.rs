//! Binds `NemotronAsrStreamRunner` to the model-agnostic `StreamAsr` API.

use std::path::Path;
use std::sync::Arc;
use tessera_bundle::Overrides;
use tessera_bundle::family::nemotron_asr_stream::{
    AsrSessionConfig, AsrStreamError, NemotronAsrSession, NemotronAsrStreamRunner,
};
use tessera_engine::Settings;
use tessera_tasks::Error;
use tessera_tasks::api::{
    AsrStream, Refused, StreamAsr, StreamAsrConfig, StreamAsrInfo, Tokens, TranscriptDelta,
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

struct NemotronStreamAsr(NemotronAsrStreamRunner);

impl StreamAsr for NemotronStreamAsr {
    fn info(&self) -> StreamAsrInfo {
        let i = self.0.info();
        StreamAsrInfo {
            model: i.model,
            sample_rate: i.sample_rate,
            frame_ms: i.frame_ms,
            default_lookahead: i.default_lookahead,
            supported_lookaheads: i.supported_lookaheads,
        }
    }

    fn open_stream(&self, cfg: &StreamAsrConfig) -> Result<Box<dyn AsrStream>, Error> {
        let session = self.0.open_stream(&map_config(cfg)).map_err(map_error)?;
        Ok(Box::new(NemotronStreamSession(session)))
    }

    fn transcribe(&self, pcm_16k: &[f32], cfg: &StreamAsrConfig) -> Result<String, Error> {
        self.0
            .transcribe(pcm_16k, &map_config(cfg))
            .map_err(map_error)
    }
}

/// Loaded tokenizer and streaming ASR handle for serving.
pub struct Opened {
    pub tokens: Arc<dyn Tokens>,
    pub asr: Arc<dyn StreamAsr>,
}

/// Loads a streaming ASR model and wraps it for serving.
pub fn open(
    dir: &Path,
    manifest: Option<&str>,
    overrides: &Overrides,
    settings: &Settings,
    max_frames: u64,
) -> Result<Opened, String> {
    let tokens = Hf::open_dir(dir).map_err(|e| e.to_string())?;
    let runner = NemotronAsrStreamRunner::open_with(dir, manifest, overrides, settings, max_frames)
        .map_err(|e| e.to_string())?;
    Ok(Opened {
        tokens: Arc::new(HfTokens(tokens)),
        asr: Arc::new(NemotronStreamAsr(runner)),
    })
}
