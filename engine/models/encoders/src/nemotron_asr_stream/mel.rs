//! FP32 offline and incremental streaming NeMo log-mel frontend.

use crate::nemotron_transcribe::dsp::{
    HOP_LEN, N_FFT, N_MELS, SAMPLE_RATE, hann_window, mel_filterbank, mel_range, mel_spans,
};

const WIN_LEN: usize = 400;
const HALF_FFT: usize = N_FFT / 2;
const WIN_PAD: usize = (N_FFT - WIN_LEN) / 2;
const PREEMPH: f32 = 0.97;
/// Log-mel value of silence (`ln(2^-24)`).
pub const SILENCE_LOG_MEL: f32 = -16.635_532;

/// Precomputed FP32 Hann window and Slaney mel filterbank.
#[derive(Clone, Debug)]
pub struct MelExtractor {
    window: Vec<f32>,
    mel_fb: Vec<f32>,
    spans: Vec<(usize, usize)>,
    n_mels: usize,
}

impl Default for MelExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl MelExtractor {
    /// Builds the default 128-bin 16 kHz FP32 NeMo extractor.
    pub fn new() -> Self {
        let window = hann_window(false);
        let mel_fb = mel_filterbank(false);
        let spans = mel_spans(&mel_fb, N_MELS);
        Self {
            window,
            mel_fb,
            spans,
            n_mels: N_MELS,
        }
    }

    /// Sample rate in Hz.
    pub fn sample_rate(&self) -> usize {
        SAMPLE_RATE
    }

    /// Mel feature bins per frame.
    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    /// Offline log-mel features returning `(mel, valid_frames, total_frames)`.
    pub fn offline_mel(&self, pcm: &[f32]) -> (Vec<f32>, usize, usize) {
        if pcm.is_empty() {
            return (Vec::new(), 0, 0);
        }
        let valid = pcm.len() / HOP_LEN;
        let total = valid + 1;
        let mut sig = vec![0.0f32; HALF_FFT + pcm.len() + HALF_FFT];
        sig[HALF_FFT] = pcm[0];
        for i in 1..pcm.len() {
            sig[HALF_FFT + i] = pcm[i] - PREEMPH * pcm[i - 1];
        }
        let mut out = vec![0.0f32; total * self.n_mels];
        if valid > 0 {
            mel_range(
                &sig,
                &self.window,
                &self.mel_fb,
                &self.spans,
                (0, valid),
                &mut out[..valid * self.n_mels],
            );
        }
        (out, valid, total)
    }

    /// Starts an incremental streaming mel session.
    pub fn stream(&self) -> StreamMel {
        StreamMel::new()
    }
}

/// Per-session incremental streaming log-mel buffer.
#[derive(Clone, Debug)]
pub struct StreamMel {
    preemph: Vec<f32>,
    base_sample: usize,
    prev_sample: Option<f32>,
    total_samples: usize,
    emitted_frames: usize,
}

impl Default for StreamMel {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamMel {
    /// Creates an empty streaming buffer with `center=True` left padding.
    pub fn new() -> Self {
        Self {
            preemph: vec![0.0f32; HALF_FFT],
            base_sample: 0,
            prev_sample: None,
            total_samples: 0,
            emitted_frames: 0,
        }
    }

    /// Resets the buffer for a new utterance.
    pub fn reset(&mut self) {
        self.preemph.clear();
        self.preemph.resize(HALF_FFT, 0.0);
        self.base_sample = 0;
        self.prev_sample = None;
        self.total_samples = 0;
        self.emitted_frames = 0;
    }

    /// Appends 16 kHz mono PCM and emits complete mel frames.
    pub fn push(&mut self, ext: &MelExtractor, pcm: &[f32]) -> Vec<f32> {
        if pcm.is_empty() {
            return Vec::new();
        }
        self.preemph.reserve(pcm.len());
        let mut prev = self.prev_sample;
        for &s in pcm {
            let y = match prev {
                Some(p) => s - PREEMPH * p,
                None => s,
            };
            self.preemph.push(y);
            prev = Some(s);
        }
        self.prev_sample = prev;
        self.total_samples += pcm.len();
        self.drain(ext, None)
    }

    /// Zero-pads the stream tail and emits all remaining valid frames.
    pub fn flush(&mut self, ext: &MelExtractor) -> Vec<f32> {
        let valid = self.total_samples / HOP_LEN;
        if self.emitted_frames >= valid {
            return Vec::new();
        }
        self.preemph.resize(self.preemph.len() + HALF_FFT, 0.0);
        self.drain(ext, Some(valid))
    }

    fn drain(&mut self, ext: &MelExtractor, limit: Option<usize>) -> Vec<f32> {
        let need_end = WIN_PAD + WIN_LEN;
        let mut ready = 0usize;
        loop {
            let frame = self.emitted_frames + ready;
            if limit.is_some_and(|cap| frame >= cap) {
                break;
            }
            let pos = frame * HOP_LEN;
            if pos < self.base_sample {
                break;
            }
            let rel = pos - self.base_sample;
            if rel + need_end > self.preemph.len() {
                break;
            }
            ready += 1;
        }
        if ready == 0 {
            return Vec::new();
        }
        let first_off = self.emitted_frames * HOP_LEN - self.base_sample;
        let view = &self.preemph[first_off..];
        let mut out = vec![0.0f32; ready * ext.n_mels];
        mel_range(
            view,
            &ext.window,
            &ext.mel_fb,
            &ext.spans,
            (0, ready),
            &mut out,
        );
        self.emitted_frames += ready;
        self.compact();
        out
    }

    fn compact(&mut self) {
        let next_off = (self.emitted_frames * HOP_LEN).saturating_sub(self.base_sample);
        if next_off >= 4096 {
            self.preemph.drain(..next_off);
            self.base_sample += next_off;
        }
    }
}
