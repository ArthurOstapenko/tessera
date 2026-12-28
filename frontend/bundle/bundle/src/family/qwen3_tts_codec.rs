//! Qwen3-TTS 12Hz speech tokenizer and ECAPA-TDNN speaker encoder runners.

use super::audio_codec::{
    CodecFamily, CodecRunner, Error, RawCache, StreamDecoderSpec, bind_resolved,
    fp32_encoder_recipe, impl_stream_codec, load_resolved_weights, pack_conv1d,
    resolve_common_weight,
};
use std::collections::HashMap;
use std::path::Path;
use tessera_checkpoint::{File, Offer};
use tessera_engine::qwen3_tts_codec::{
    CodebookTable, CodecConfig, SAMPLE_RATE, SpeakerConfig, SplitRvq, causal_ids, decode_program,
    down_ids, encode_program, mel_24k, offset_codes, reflect_ids, rvq_encode, speaker_program,
    tail_conv_ids,
};
use tessera_engine::{Graph, Model, PathSeg, Settings, Tensor, Weight};

/// Initial encoder frame bound when lazily opening the Mimi encoder.
const DEFAULT_ENC_FRAMES: usize = 1024;
/// Initial mel frame bound when opening the ECAPA speaker encoder.
const DEFAULT_MEL_FRAMES: usize = 2048;
/// Decoder weights kept in FP32 for exact SnakeBeta/norm/output fidelity.
const DEC_F32_PATS: &[&str] = &[
    "*.bias",
    "*.exp_alpha",
    "*.inv_exp_beta",
    "*norm*",
    "*projected_codes*",
    "*dwconv*",
    "decoder.decoder.6.*",
];

/// Companion LayerScale tensor folded into `name`, if any.
fn folded_scale(name: &str) -> Option<String> {
    if let Some(p) = name.strip_suffix(".self_attn.o_proj.weight") {
        Some(format!("{p}.self_attn_layer_scale.scale"))
    } else if let Some(p) = name
        .strip_suffix(".mlp.down_proj.weight")
        .or_else(|| name.strip_suffix(".mlp.fc2.weight"))
    {
        Some(format!("{p}.mlp_layer_scale.scale"))
    } else {
        name.strip_suffix(".pwconv2.weight")
            .or_else(|| name.strip_suffix(".pwconv2.bias"))
            .map(|p| format!("{p}.gamma"))
    }
}

/// Pre-projects all 16 decoder codebooks through their RVQ `output_proj`.
fn build_projected_codes(cache: &mut RawCache<'_>, cfg: &CodecConfig) -> Result<Vec<f32>, Error> {
    let nq = cfg.codebooks as usize;
    let vocab = cfg.codebook_size as usize;
    let vq_dim = cfg.vq_dim as usize;
    let out_dim = cfg.codebook_dim as usize;
    let mut table = vec![0.0f32; nq * vocab * out_dim];

    let first_proj = cache
        .get("decoder.quantizer.rvq_first.output_proj.weight")?
        .1
        .to_vec();
    let rest_proj = cache
        .get("decoder.quantizer.rvq_rest.output_proj.weight")?
        .1
        .to_vec();

    for q in 0..nq {
        let (proj, prefix) = if q == 0 {
            (
                &first_proj,
                "decoder.quantizer.rvq_first.vq.layers.0._codebook".to_string(),
            )
        } else {
            (
                &rest_proj,
                format!("decoder.quantizer.rvq_rest.vq.layers.{}._codebook", q - 1),
            )
        };
        let emb_sum = cache.get(&format!("{prefix}.embedding_sum"))?.1.to_vec();
        let usage = cache.get(&format!("{prefix}.cluster_usage"))?.1.to_vec();
        let cb = CodebookTable::from_ema(&emb_sum, &usage, vocab, vq_dim);
        for v in 0..vocab {
            let src = &cb.vectors[v * vq_dim..(v + 1) * vq_dim];
            let dst = &mut table[(q * vocab + v) * out_dim..(q * vocab + v + 1) * out_dim];
            for (o, slot) in dst.iter_mut().enumerate() {
                let row = &proj[o * vq_dim..(o + 1) * vq_dim];
                let mut acc = 0.0f32;
                for (&a, &b) in row.iter().zip(src) {
                    acc += a * b;
                }
                *slot = acc;
            }
        }
    }
    Ok(table)
}

/// Resolves and packs one codec graph weight from `cache`.
fn resolve_codec(
    cache: &mut RawCache<'_>,
    cfg: &CodecConfig,
    name: &str,
) -> Result<Vec<f32>, Error> {
    if name == "decoder.quantizer.projected_codes" {
        return build_projected_codes(cache, cfg);
    }
    if let Some(prefix) = name.strip_suffix(".exp_alpha") {
        let (_, alpha) = cache.get(&format!("{prefix}.alpha"))?;
        return Ok(alpha.iter().map(|&a| a.exp()).collect());
    }
    if let Some(prefix) = name.strip_suffix(".inv_exp_beta") {
        let (_, beta) = cache.get(&format!("{prefix}.beta"))?;
        return Ok(beta.iter().map(|&b| 1.0 / (b.exp() + 1e-9)).collect());
    }
    if let Some(prefix) = name.strip_suffix(".qkv_proj.weight") {
        let q = cache.get(&format!("{prefix}.q_proj.weight"))?.1.to_vec();
        let k = cache.get(&format!("{prefix}.k_proj.weight"))?.1.to_vec();
        let v = cache.get(&format!("{prefix}.v_proj.weight"))?.1.to_vec();
        let mut stacked = Vec::with_capacity(q.len() + k.len() + v.len());
        stacked.extend_from_slice(&q);
        stacked.extend_from_slice(&k);
        stacked.extend_from_slice(&v);
        return Ok(stacked);
    }
    resolve_common_weight(
        cache,
        name,
        "decoder.decoder.",
        "decoder.upsample.",
        folded_scale,
    )
}

/// Loads and packs every weight required by a codec `graph`.
pub fn load_weights(file: &File, cfg: &CodecConfig, graph: &Graph) -> Result<Vec<Weight>, Error> {
    load_resolved_weights(file, "qwen3_tts_codec", graph, |cache, name| {
        resolve_codec(cache, cfg, name)
    })
}

/// Loads the Mimi encoder split RVQ tables.
fn load_rvq(file: &File, cfg: &CodecConfig) -> Result<SplitRvq, Error> {
    let vocab = cfg.codebook_size as usize;
    let vq_dim = cfg.vq_dim as usize;
    let hidden = cfg.enc_hidden as usize;
    let sem_pref = "encoder.quantizer.semantic_residual_vector_quantizer";
    let aco_pref = "encoder.quantizer.acoustic_residual_vector_quantizer";
    let sem_proj = file.floats(&format!("{sem_pref}.input_proj.weight"))?;
    let sem_sum = file.floats(&format!("{sem_pref}.layers.0.codebook.embed_sum"))?;
    let sem_use = file.floats(&format!("{sem_pref}.layers.0.codebook.cluster_usage"))?;
    let sem_cb = CodebookTable::from_ema(&sem_sum, &sem_use, vocab, vq_dim);

    let aco_proj = file.floats(&format!("{aco_pref}.input_proj.weight"))?;
    let n_aco = (cfg.codebooks - 1) as usize;
    let mut aco_cbs = Vec::with_capacity(n_aco);
    for q in 0..n_aco {
        let s = file.floats(&format!("{aco_pref}.layers.{q}.codebook.embed_sum"))?;
        let u = file.floats(&format!("{aco_pref}.layers.{q}.codebook.cluster_usage"))?;
        aco_cbs.push(CodebookTable::from_ema(&s, &u, vocab, vq_dim));
    }
    Ok(SplitRvq {
        hidden,
        vq_dim,
        sem_proj,
        sem_cb,
        aco_proj,
        aco_cbs,
    })
}

struct QwenFamily;

impl CodecFamily for QwenFamily {
    type Config = CodecConfig;
    type Rvq = SplitRvq;
    const DEC_F32_PATS: &'static [&'static str] = DEC_F32_PATS;
    const DEFAULT_ENC_FRAMES: usize = DEFAULT_ENC_FRAMES;

    fn open_file(path: &Path) -> Result<File, Error> {
        Ok(File::open(path)?)
    }
    fn decode_graph(cfg: &CodecConfig, max_slots: usize, max_stride: usize) -> Graph {
        decode_program(cfg, max_slots, max_stride)
    }
    fn encode_graph(cfg: &CodecConfig, max_frames: usize) -> Graph {
        encode_program(cfg, max_frames)
    }
    fn load_weights(file: &File, cfg: &CodecConfig, graph: &Graph) -> Result<Vec<Weight>, Error> {
        load_weights(file, cfg, graph)
    }
    fn load_rvq(file: &File, cfg: &CodecConfig) -> Result<SplitRvq, Error> {
        load_rvq(file, cfg)
    }
    fn stream_spec(cfg: &CodecConfig, max_slots: usize, max_stride: usize) -> StreamDecoderSpec {
        let up0 = cfg.up_ratios[0] as usize;
        StreamDecoderSpec {
            tag: "qwen3_tts_codec",
            max_slots,
            max_stride,
            state_len: cfg.state_floats(),
            context_bound: cfg.context_bound,
            hop: cfg.frame_samples(),
            last_stride: cfg.dec_rates[3] as usize,
            dilations: cfg.dilations,
            up0,
            up1: up0 * cfg.up_ratios[1] as usize,
            codebooks: cfg.codebooks as usize,
            tail_per_b: cfg.tail_ids_per_batch(),
            with_k3: true,
        }
    }
    fn offset_codes(cfg: &CodecConfig, codes: &[i32]) -> Vec<u32> {
        offset_codes(cfg, codes)
    }
    fn tail_ids(cfg: &CodecConfig, m: usize, stride: usize) -> Vec<u32> {
        tail_conv_ids(cfg, m, stride)
    }
    fn enc_bucket(frames: usize) -> usize {
        frames.next_multiple_of(8)
    }
    fn enc_inputs(cfg: &CodecConfig, pcm: Tensor, zero: Tensor, bucket: usize) -> Vec<Tensor> {
        let id_len = bucket * cfg.frame_samples();
        let pos = Tensor::u32(vec![2 * bucket], (0..(2 * bucket) as u32).collect());
        let ids_k3 = Tensor::u32(vec![id_len, 3], causal_ids(id_len, 3, 1));
        let ids_dn = Tensor::u32(vec![bucket, 4], down_ids(bucket));
        vec![pcm, zero, pos, ids_k3, ids_dn]
    }
    fn enc_hidden(cfg: &CodecConfig) -> usize {
        cfg.enc_hidden as usize
    }
    fn rvq_encode(rvq: &SplitRvq, latent: &[f32], frames: usize) -> Vec<i32> {
        rvq_encode(rvq, latent, frames)
    }
}

/// Streaming Qwen3-TTS 12Hz decoder and Mimi 24 kHz encoder runner.
pub struct Qwen3TtsCodec(CodecRunner<QwenFamily>);

impl Qwen3TtsCodec {
    /// Opens `speech_tokenizer/model.safetensors` from a model or tokenizer directory.
    pub fn open_dir(
        dir: &Path,
        max_slots: usize,
        max_stride: usize,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let nested = dir.join("speech_tokenizer").join("model.safetensors");
        let path = if nested.is_file() {
            nested
        } else {
            dir.join("model.safetensors")
        };
        Self::open_config(
            &path,
            CodecConfig::release(),
            max_slots,
            max_stride,
            settings,
        )
    }

    /// Opens a tokenizer safetensors file with an explicit architecture config.
    pub fn open_config(
        path: &Path,
        cfg: CodecConfig,
        max_slots: usize,
        max_stride: usize,
        settings: &Settings,
    ) -> Result<Self, Error> {
        Ok(Self(CodecRunner::open(
            path, cfg, max_slots, max_stride, settings,
        )?))
    }

    /// Encodes 24 kHz f32 PCM into frame-major `[F * 16]` codes.
    pub fn encode_audio(&mut self, pcm_24k: &[f32]) -> Result<Vec<i32>, Error> {
        let hop = self.frame_samples();
        self.0.encode_audio(pcm_24k, hop)
    }
}

impl_stream_codec!(Qwen3TtsCodec, SAMPLE_RATE);

/// Loads and packs ECAPA-TDNN weights from a checkpoint `Offer`.
pub fn load_speaker_weights(offer: &dyn Offer, graph: &Graph) -> Result<Vec<Weight>, Error> {
    let shapes: HashMap<String, Vec<usize>> = offer
        .slices()
        .into_iter()
        .map(|s| (s.name, s.shape))
        .collect();
    let mut resolved = Vec::with_capacity(graph.weights.len());
    for w in &graph.weights {
        let name = PathSeg::dotted(&w.path);
        let shape = shapes
            .get(&name)
            .ok_or_else(|| format!("qwen3_tts_speaker: missing tensor {name}"))?;
        let raw = offer.floats(&name)?;
        let data = if shape.len() == 3 && shape[1] > 1 && shape[2] > 1 {
            pack_conv1d(&raw, shape)?
        } else {
            raw
        };
        resolved.push((name, Tensor::f32(vec![data.len()], data)));
    }
    bind_resolved(graph, resolved)
}

/// ECAPA-TDNN speaker embedding extractor for Qwen3-TTS Base voice cloning.
pub struct Qwen3TtsSpeaker {
    cfg: SpeakerConfig,
    settings: Settings,
    weights: Vec<Weight>,
    model: Model,
    max_frames: usize,
}

impl Qwen3TtsSpeaker {
    /// Opens ECAPA-TDNN with `enc_dim` outputs when the checkpoint has it.
    pub fn open(
        dir: &Path,
        manifest: Option<&str>,
        enc_dim: u64,
        settings: &Settings,
    ) -> Result<Option<Self>, Error> {
        let offer = tessera_bundle_core::offer(dir, manifest)?;
        // CustomVoice and VoiceDesign checkpoints ship none.
        if !offer
            .slices()
            .iter()
            .any(|s| s.name.starts_with("speaker_encoder."))
        {
            return Ok(None);
        }
        let cfg = SpeakerConfig {
            enc_dim,
            ..SpeakerConfig::release()
        };
        Self::open_offer(offer.as_ref(), cfg, settings).map(Some)
    }

    /// Opens ECAPA-TDNN weights from an existing checkpoint `Offer`.
    pub fn open_offer(
        offer: &dyn Offer,
        cfg: SpeakerConfig,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let max_frames = DEFAULT_MEL_FRAMES;
        let graph = speaker_program(&cfg, max_frames);
        let weights = if tessera_engine::sizer::counting() {
            Vec::new()
        } else {
            load_speaker_weights(offer, &graph)?
        };
        let mut model = Model::open(graph, &fp32_encoder_recipe(), settings)?;
        if !weights.is_empty() {
            model.load(&weights)?;
        }
        Ok(Self {
            cfg,
            settings: settings.clone(),
            weights,
            model,
            max_frames,
        })
    }

    /// Output speaker embedding dimension.
    pub fn enc_dim(&self) -> usize {
        self.cfg.enc_dim as usize
    }

    /// Active runner device string.
    pub fn device(&self) -> String {
        self.model.device()
    }

    /// Extracts an `[enc_dim]` speaker embedding from `[T, mel_dim]` log-mel frames.
    pub fn extract_mel(&mut self, mel: &[f32], frames: usize) -> Result<Vec<f32>, Error> {
        let mel_dim = self.cfg.mel_dim as usize;
        if frames == 0 || mel.len() != frames * mel_dim {
            return Err(format!(
                "qwen3_tts_speaker: expected {frames} * {mel_dim} mel floats, got {}",
                mel.len()
            )
            .into());
        }
        if frames > self.max_frames {
            let next_max = frames.next_power_of_two();
            let graph = speaker_program(&self.cfg, next_max);
            let mut model = Model::open(graph, &fp32_encoder_recipe(), &self.settings)?;
            model.load(&self.weights)?;
            self.model = model;
            self.max_frames = next_max;
        }
        let k0 = self.cfg.kernels[0] as usize;
        let mels = Tensor::f32(vec![frames, mel_dim], mel.to_vec());
        let ids_k5 = Tensor::u32(vec![frames, k0], reflect_ids(frames, k0, 1));
        let ids_d2 = Tensor::u32(
            vec![frames, 3],
            reflect_ids(frames, 3, self.cfg.dilations[1] as usize),
        );
        let ids_d3 = Tensor::u32(
            vec![frames, 3],
            reflect_ids(frames, 3, self.cfg.dilations[2] as usize),
        );
        let ids_d4 = Tensor::u32(
            vec![frames, 3],
            reflect_ids(frames, 3, self.cfg.dilations[3] as usize),
        );
        let outs = self.model.run(&[mels, ids_k5, ids_d2, ids_d3, ids_d4])?;
        Ok(outs[0].floats()?.to_vec())
    }

    /// Extracts an `[enc_dim]` speaker embedding from 24 kHz PCM.
    pub fn extract_audio(&mut self, pcm_24k: &[f32]) -> Result<Vec<f32>, Error> {
        let (mel, frames) = mel_24k(pcm_24k);
        if frames == 0 {
            return Err("qwen3_tts_speaker: reference audio too short for mel STFT".into());
        }
        self.extract_mel(&mel, frames)
    }
}
