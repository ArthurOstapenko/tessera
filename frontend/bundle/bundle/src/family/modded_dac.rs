//! Drama-3 `modded_dac` (`exlr8-codec-v1`) streaming codec loader and runner.

use super::audio_codec::{
    CodecFamily, CodecRunner, Error, RawCache, StreamDecoderSpec, impl_stream_codec,
    load_resolved_weights, resolve_common_weight,
};
use std::path::Path;
use tessera_checkpoint::File;
use tessera_engine::modded_dac::{
    Config, RvqStage, RvqWeights, SAMPLE_RATE, causal_conv_ids, decode_program, encode_program,
    offset_codes, rvq_encode, tail_conv_ids,
};
use tessera_engine::{Graph, Settings, Tensor, Weight};

/// Expected `__metadata__.format` value in `exlr8-codec.safetensors`.
const CODEC_FORMAT: &str = "exlr8-codec-v1";
/// Initial frame bound when lazily opening the reference-voice encoder.
const DEFAULT_ENC_FRAMES: usize = 1024;
/// Decoder weights kept in FP32 for exact Snake/norm/output fidelity.
const DEC_F32_PATS: &[&str] = &[
    "*.bias",
    "*.alpha",
    "*.inv_alpha",
    "*norm*",
    "*gamma*",
    "*projected_codes*",
    "*dwconv*",
    "decoder.model.6.*",
];

/// Opens and validates `exlr8-codec.safetensors`.
fn open_file(path: &Path) -> Result<File, Error> {
    let file = File::open(path)?;
    match file.meta("format") {
        Some(CODEC_FORMAT) => Ok(file),
        other => Err(format!(
            "modded_dac: expected format={CODEC_FORMAT} in {}, got {other:?}",
            path.display()
        )
        .into()),
    }
}

/// Companion LayerScale gamma tensor folded into `name`, if any.
fn folded_gamma(name: &str) -> Option<String> {
    if let Some(p) = name.strip_suffix(".attention.wo.weight") {
        Some(format!("{p}.attention_layer_scale.gamma"))
    } else if let Some(p) = name.strip_suffix(".feed_forward.w2.weight") {
        Some(format!("{p}.ffn_layer_scale.gamma"))
    } else {
        name.strip_suffix(".pwconv2.weight")
            .or_else(|| name.strip_suffix(".pwconv2.bias"))
            .map(|p| format!("{p}.gamma"))
    }
}

/// Resolves and packs one graph weight from `cache`.
fn resolve_weight(cache: &mut RawCache<'_>, name: &str) -> Result<Vec<f32>, Error> {
    if let Some(prefix) = name.strip_suffix(".inv_alpha") {
        let (_, alpha) = cache.get(&format!("{prefix}.alpha"))?;
        return Ok(alpha.iter().map(|&a| 1.0 / (a + 1e-9)).collect());
    }
    resolve_common_weight(
        cache,
        name,
        "decoder.model.",
        "quantizer.upsample.",
        folded_gamma,
    )
}

/// Loads and packs every weight required by `graph`.
pub fn load_weights(file: &File, graph: &Graph) -> Result<Vec<Weight>, Error> {
    load_resolved_weights(file, "modded_dac", graph, resolve_weight)
}

/// Loads all 10 RVQ stages and `quantizer.projected_codes`.
fn load_rvq(file: &File, cfg: &Config) -> Result<RvqWeights, Error> {
    let projected_codes = file.floats("quantizer.projected_codes")?;
    let dim = cfg.codebook_dim as usize;
    let nq = cfg.codebooks as usize;
    let mut stages = Vec::with_capacity(nq);
    for q in 0..nq {
        let prefix = if q == 0 {
            "quantizer.semantic_quantizer.quantizers.0".to_string()
        } else {
            format!("quantizer.quantizer.quantizers.{}", q - 1)
        };
        let vocab = if q == 0 {
            cfg.semantic_vocab as usize
        } else {
            cfg.acoustic_vocab as usize
        };
        let offset = if q == 0 {
            0
        } else {
            cfg.semantic_vocab as usize + (q - 1) * cfg.acoustic_vocab as usize
        };
        let in_proj_w = file.floats(&format!("{prefix}.in_proj.weight"))?;
        let in_proj_b = file.floats(&format!("{prefix}.in_proj.bias"))?;
        let cb = file.floats(&format!("{prefix}.codebook.weight"))?;
        stages.push(RvqStage::from_raw(
            in_proj_w, in_proj_b, &cb, vocab, dim, offset,
        ));
    }
    Ok(RvqWeights {
        stages,
        projected_codes,
        latent: cfg.latent as usize,
        codebook_dim: dim,
    })
}

struct DacFamily;

impl CodecFamily for DacFamily {
    type Config = Config;
    type Rvq = RvqWeights;
    const DEC_F32_PATS: &'static [&'static str] = DEC_F32_PATS;
    const DEFAULT_ENC_FRAMES: usize = DEFAULT_ENC_FRAMES;

    fn open_file(path: &Path) -> Result<File, Error> {
        open_file(path)
    }
    fn decode_graph(cfg: &Config, max_slots: usize, max_stride: usize) -> Graph {
        decode_program(cfg, max_slots, max_stride)
    }
    fn encode_graph(cfg: &Config, max_frames: usize) -> Graph {
        encode_program(cfg, max_frames)
    }
    fn load_weights(file: &File, _cfg: &Config, graph: &Graph) -> Result<Vec<Weight>, Error> {
        load_weights(file, graph)
    }
    fn load_rvq(file: &File, cfg: &Config) -> Result<RvqWeights, Error> {
        load_rvq(file, cfg)
    }
    fn stream_spec(cfg: &Config, max_slots: usize, max_stride: usize) -> StreamDecoderSpec {
        StreamDecoderSpec {
            tag: "modded_dac",
            max_slots,
            max_stride,
            state_len: cfg.state_floats(),
            context_bound: cfg.context_bound,
            hop: cfg.frame_samples(),
            last_stride: cfg.dec_strides[3] as usize,
            dilations: cfg.dilations,
            up0: 2,
            up1: 4,
            codebooks: cfg.codebooks as usize,
            tail_per_b: cfg.tail_ids_per_batch(),
            with_k3: false,
        }
    }
    fn offset_codes(cfg: &Config, codes: &[i32]) -> Vec<u32> {
        offset_codes(cfg, codes)
    }
    fn tail_ids(cfg: &Config, m: usize, stride: usize) -> Vec<u32> {
        tail_conv_ids(cfg, m, stride)
    }
    fn enc_bucket(frames: usize) -> usize {
        frames.next_power_of_two()
    }
    fn enc_inputs(cfg: &Config, pcm: Tensor, zero: Tensor, bucket: usize) -> Vec<Tensor> {
        let id_len = bucket * cfg.frame_samples();
        let enc_pos = Tensor::u32(vec![4 * bucket], (0..(4 * bucket) as u32).collect());
        let [ids0, ids1, ids2] = std::array::from_fn(|r| {
            Tensor::u32(
                vec![id_len, 7],
                causal_conv_ids(id_len, 7, cfg.dilations[r] as usize),
            )
        });
        let ids_k3 = Tensor::u32(vec![4 * bucket, 3], causal_conv_ids(4 * bucket, 3, 1));
        vec![pcm, zero, enc_pos, ids0, ids1, ids2, ids_k3]
    }
    fn enc_hidden(cfg: &Config) -> usize {
        cfg.latent as usize
    }
    fn rvq_encode(rvq: &RvqWeights, latent: &[f32], frames: usize) -> Vec<i32> {
        rvq_encode(rvq, latent, frames)
    }
}

/// Streaming Drama-3 `modded_dac` decoder and reference-voice encoder.
pub struct ModdedDac(CodecRunner<DacFamily>);

impl ModdedDac {
    /// Opens `exlr8-codec.safetensors` for streaming decode (encoder loads lazily).
    pub fn open(
        path: &Path,
        max_slots: usize,
        max_stride: usize,
        settings: &Settings,
    ) -> Result<Self, Error> {
        Self::open_config(path, Config::release(), max_slots, max_stride, settings)
    }

    /// Opens `exlr8-codec.safetensors` with an explicit architecture config.
    pub fn open_config(
        path: &Path,
        cfg: Config,
        max_slots: usize,
        max_stride: usize,
        settings: &Settings,
    ) -> Result<Self, Error> {
        Ok(Self(CodecRunner::open(
            path, cfg, max_slots, max_stride, settings,
        )?))
    }

    /// Whether the decoder runner supports side-lane GPU overlap.
    pub fn supports_overlap(&self) -> bool {
        self.0.stream.supports_overlap()
    }

    /// Queues frame-major `[M, stride, 10]` decode asynchronously on `OVERLAP_LANE`.
    pub fn launch_decode_frames(
        &mut self,
        slots: &[usize],
        codes_frame_major: &[i32],
        stride: usize,
    ) -> Result<(), Error> {
        let nq = self.num_codebooks();
        self.0
            .stream
            .launch_decode_frames(slots, codes_frame_major, stride, nq)
    }

    /// Waits for the queued decode and returns mono 16-bit PCM.
    pub fn finish_decode_frames(&mut self) -> Result<Vec<i16>, Error> {
        Ok(tessera_engine::modded_dac::f32_to_s16(
            &self.0.stream.finish_decode_frames_f32()?,
        ))
    }

    /// Encodes 44.1 kHz f32 PCM into frame-major `[F * 10]` codes.
    pub fn encode_audio(&mut self, pcm_44k: &[f32]) -> Result<Vec<i32>, Error> {
        let hop = self.frame_samples();
        self.0.encode_audio(pcm_44k, hop)
    }
}

impl_stream_codec!(ModdedDac, SAMPLE_RATE);
