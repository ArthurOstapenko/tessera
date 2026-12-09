//! Drama-3 `modded_dac` (`exlr8-codec-v1`) streaming audio codec graphs.

mod blocks;
mod decode;
mod encode;
mod rvq;

pub use crate::audio_codec::{BATCH, FRAMES, STRIDE, causal_conv_ids, f32_to_s16, slot_axes};
pub use decode::decode_program;
pub use encode::encode_program;
pub use rvq::{RvqStage, RvqWeights, offset_codes, rvq_encode, tail_conv_ids};

use crate::audio_codec::{bigvgan_state_floats, checked_hop, decoder_tail_specs, tail_ids_len};

/// Native PCM sample rate in Hz.
pub const SAMPLE_RATE: u32 = 44_100;
/// PCM samples decoded per codec frame.
pub const FRAME_SAMPLES: usize = 2048;
/// Quantizer codebooks per frame (1 semantic + 9 acoustic).
pub const NUM_CODEBOOKS: usize = 10;

/// Architecture parameters for `modded_dac`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub latent: u64,
    pub ffn: u64,
    pub heads: u64,
    pub post_layers: usize,
    pub pre_layers: usize,
    pub enc_layers: usize,
    pub post_window: u64,
    pub enc_window: u64,
    pub dec_channels: [u64; 5],
    pub dec_strides: [u64; 4],
    pub enc_channels: [u64; 5],
    pub enc_strides: [u64; 4],
    pub dilations: [u64; 3],
    pub codebooks: u64,
    pub semantic_vocab: u64,
    pub acoustic_vocab: u64,
    pub codebook_dim: u64,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub context_bound: u64,
}

impl Config {
    /// Production `exlr8-codec-v1` (44.1 kHz, 2048 samples/frame).
    pub fn release() -> Self {
        Self {
            latent: 1024,
            ffn: 3072,
            heads: 16,
            post_layers: 8,
            pre_layers: 8,
            enc_layers: 4,
            post_window: 128,
            enc_window: 512,
            dec_channels: [1536, 768, 384, 192, 96],
            dec_strides: [8, 8, 4, 2],
            enc_channels: [64, 128, 256, 512, 1024],
            enc_strides: [2, 4, 8, 8],
            dilations: [1, 3, 9],
            codebooks: 10,
            semantic_vocab: 4096,
            acoustic_vocab: 1024,
            codebook_dim: 8,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            ln_eps: 1e-6,
            context_bound: 65_536,
        }
    }

    /// Tiny geometry for fast synthetic parity tests.
    pub fn small() -> Self {
        let mut c = Self::release();
        (c.latent, c.ffn, c.heads) = (16, 32, 2);
        (c.post_layers, c.pre_layers, c.enc_layers) = (1, 1, 1);
        (c.post_window, c.enc_window, c.context_bound) = (4, 8, 256);
        (c.dec_channels, c.dec_strides) = ([32, 16, 8, 8, 8], [2, 2, 2, 2]);
        (c.enc_channels, c.enc_strides) = ([8, 8, 8, 16, 16], [2, 2, 2, 2]);
        c.dilations = [1, 2, 3];
        (
            c.codebooks,
            c.semantic_vocab,
            c.acoustic_vocab,
            c.codebook_dim,
        ) = (4, 16, 8, 4);
        c
    }

    /// Per-head attention width.
    pub fn head_dim(&self) -> u64 {
        self.latent / self.heads
    }

    /// PCM samples per codec frame.
    pub fn frame_samples(&self) -> usize {
        checked_hop(4, &self.dec_strides, 4, &self.enc_strides)
    }

    /// Combined rows in `quantizer.projected_codes`.
    pub fn total_codes(&self) -> u64 {
        self.semantic_vocab + (self.codebooks - 1) * self.acoustic_vocab
    }

    /// `(mult, pad)` pairs slicing decoder conv tails directly from `x`.
    pub(crate) fn tail_specs(&self) -> Vec<(u64, u64)> {
        decoder_tail_specs(4, &self.dec_strides, &self.dilations)
    }

    /// Total per-batch entries in the packed decoder tail-gather table.
    pub fn tail_ids_per_batch(&self) -> usize {
        tail_ids_len(&self.tail_specs())
    }

    /// Packed streaming conv and carry floats per decoder slot.
    pub fn state_floats(&self) -> usize {
        bigvgan_state_floats(self.latent, &self.dec_channels, &self.dilations)
    }
}
