//! Audio encoder worker thread for speech-to-text models.

use crate::Error;
use crate::audio::{PackedAudio, log_mel, longest_chunk, pack_audio};
use crate::vision::tower::{MakeInputs, ModelJob, expand_prompt, spawn_model_worker};
use std::sync::{Mutex, mpsc};
use tessera_bundle::DecoderAudio;
use tessera_engine::{Settings, VisualPrompt};

/// Running audio encoder for speech-to-text prompts.
pub struct AudioTower {
    jobs: Mutex<mpsc::Sender<ModelJob<PackedAudio>>>,
    audio_token: u32,
    d_model: usize,
    n_window: usize,
    n_window_infer: usize,
    max_frames: usize,
}

impl AudioTower {
    /// Loads the audio encoder on a dedicated worker thread.
    pub fn open(aud: DecoderAudio, settings: Settings) -> Result<Self, Error> {
        let audio_token = aud.audio_token;
        let d_model = aud.d_model;
        let n_window = aud.n_window;
        let n_window_infer = aud.n_window_infer;
        let max_frames = aud.max_frames;
        let longest = move || longest_chunk(n_window, n_window_infer, d_model, max_frames);
        let largest = tessera_engine::sizer::counting().then(|| Box::new(longest) as MakeInputs);
        let (jobs, ()) = spawn_model_worker(
            "tessera-audio",
            settings,
            move || {
                let l = tessera_bundle::load_audio(&aud).map_err(|e| e.to_string())?;
                Ok((l.graph, l.weights, l.pins, ()))
            },
            PackedAudio::into_tensors,
            largest,
        )?;
        Ok(Self {
            jobs,
            audio_token,
            d_model,
            n_window,
            n_window_infer,
            max_frames,
        })
    }

    /// Model identifier advertised on `/v1/models`.
    pub fn model_name(&self) -> &'static str {
        "qwen3_asr"
    }

    /// Encodes 16 kHz mono PCM and expands placeholder tokens.
    pub fn encode(
        &self,
        prompt: Vec<u32>,
        pcm_16k: &[f32],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let (mel, mel_frames) = log_mel(pcm_16k);
        if mel_frames == 0 {
            return Err("audio clip is too short".into());
        }
        let packed = pack_audio(
            &mel,
            mel_frames,
            self.n_window,
            self.n_window_infer,
            self.d_model,
            self.max_frames,
        );
        if packed.real_frames > self.max_frames {
            return Err(format!(
                "audio needs {} frames (max {})",
                packed.real_frames, self.max_frames
            )
            .into());
        }
        let real_frames = packed.real_frames;
        let frames = packed.frames;
        let (tx, rx) = mpsc::channel();
        self.jobs
            .lock()
            .map_err(|_| "audio worker poisoned")?
            .send((packed, tx))
            .map_err(|_| "audio worker stopped")?;
        let mut floats = rx
            .recv()
            .map_err(|_| "audio worker dropped reply")?
            .map_err(Error::from)?;
        let hidden = floats.len() / frames.max(1);
        floats.truncate(real_frames * hidden);
        let spans = vec![(real_frames as u32, 0u32, 1u32, real_frames as u32, 0u32)];
        expand_prompt(prompt, self.audio_token, spans, floats, hidden)
    }
}
