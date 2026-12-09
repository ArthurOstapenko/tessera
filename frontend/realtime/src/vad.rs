//! Energy-based server VAD and speech turn boundary detection.

use crate::audio::TARGET_RATE;
use std::collections::VecDeque;

const FRAME_MS: u64 = 20;
const FRAME_SAMPLES: usize = (TARGET_RATE as usize * FRAME_MS as usize) / 1000;

/// OpenAI Realtime `server_vad` parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ServerVad {
    pub threshold: f32,
    pub prefix_padding_ms: u32,
    pub silence_duration_ms: u32,
}

impl Default for ServerVad {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            prefix_padding_ms: 300,
            silence_duration_ms: 500,
        }
    }
}

impl ServerVad {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !self.threshold.is_finite() || !(0.0..=1.0).contains(&self.threshold) {
            return Err("turn_detection.threshold must be in 0.0..=1.0");
        }
        if self.prefix_padding_ms > 5_000 {
            return Err("turn_detection.prefix_padding_ms must be <= 5000");
        }
        if self.silence_duration_ms == 0 || self.silence_duration_ms > 30_000 {
            return Err("turn_detection.silence_duration_ms must be in 1..=30000");
        }
        Ok(self)
    }

    /// Maps normalized `[0, 1]` sensitivity into an RMS energy threshold.
    fn rms_gate(self) -> f32 {
        self.threshold * self.threshold * 0.08
    }
}

/// Ordered turn events produced by [`TurnManager`] per appended chunk.
#[derive(Debug, PartialEq)]
pub(crate) enum VadAction {
    SpeechStarted {
        audio_start_ms: u64,
        prefix: Vec<f32>,
    },
    Audio(Vec<f32>),
    SpeechStopped {
        audio_end_ms: u64,
    },
}

/// Tracks audio timeline and optional server VAD turn boundaries.
pub(crate) struct TurnManager {
    vad: Option<ServerVad>,
    pending: Vec<f32>,
    prefix: VecDeque<f32>,
    total_samples: u64,
    in_speech: bool,
    silence_ms: u64,
}

impl TurnManager {
    pub fn new(vad: Option<ServerVad>) -> Self {
        Self {
            vad,
            pending: Vec::new(),
            prefix: VecDeque::new(),
            total_samples: 0,
            in_speech: false,
            silence_ms: 0,
        }
    }

    pub fn vad(&self) -> Option<ServerVad> {
        self.vad
    }

    pub fn set_vad(&mut self, vad: Option<ServerVad>) {
        self.vad = vad;
        self.reset_state();
    }

    pub fn reset_state(&mut self) {
        self.pending.clear();
        self.prefix.clear();
        self.in_speech = false;
        self.silence_ms = 0;
    }

    pub fn reset_all(&mut self) {
        self.reset_state();
        self.total_samples = 0;
    }

    fn samples_to_ms(samples: u64) -> u64 {
        (samples * 1000) / u64::from(TARGET_RATE)
    }

    /// Consumes 16 kHz mono samples and emits ordered VAD actions.
    pub fn push(&mut self, pcm_16k: &[f32]) -> Vec<VadAction> {
        let Some(cfg) = self.vad else {
            self.total_samples += pcm_16k.len() as u64;
            if pcm_16k.is_empty() {
                return Vec::new();
            }
            return vec![VadAction::Audio(pcm_16k.to_vec())];
        };
        self.pending.extend_from_slice(pcm_16k);
        let mut actions = Vec::new();
        let max_prefix = (TARGET_RATE as usize * cfg.prefix_padding_ms as usize) / 1000;
        let gate = cfg.rms_gate();
        let mut consumed = 0usize;
        while self.pending.len() - consumed >= FRAME_SAMPLES {
            let frame = &self.pending[consumed..consumed + FRAME_SAMPLES];
            consumed += FRAME_SAMPLES;
            let frame_start = self.total_samples;
            self.total_samples += FRAME_SAMPLES as u64;
            let voiced = frame_rms(frame) > gate;
            if !self.in_speech {
                if voiced {
                    self.in_speech = true;
                    self.silence_ms = 0;
                    let prefix_samples = self.prefix.len() as u64;
                    let start_samples = frame_start.saturating_sub(prefix_samples);
                    let mut prefix: Vec<f32> = self.prefix.drain(..).collect();
                    prefix.extend_from_slice(frame);
                    actions.push(VadAction::SpeechStarted {
                        audio_start_ms: Self::samples_to_ms(start_samples),
                        prefix,
                    });
                } else if max_prefix > 0 {
                    self.prefix.extend(frame.iter().copied());
                    while self.prefix.len() > max_prefix {
                        self.prefix.pop_front();
                    }
                }
                continue;
            }
            actions.push(VadAction::Audio(frame.to_vec()));
            if voiced {
                self.silence_ms = 0;
            } else {
                self.silence_ms += FRAME_MS;
                if self.silence_ms >= u64::from(cfg.silence_duration_ms) {
                    self.in_speech = false;
                    self.silence_ms = 0;
                    actions.push(VadAction::SpeechStopped {
                        audio_end_ms: Self::samples_to_ms(self.total_samples),
                    });
                }
            }
        }
        if consumed > 0 {
            self.pending.drain(..consumed);
        }
        actions
    }
}

fn frame_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum: f32 = frame.iter().map(|&x| x * x).sum();
    (sum / frame.len() as f32).sqrt()
}
