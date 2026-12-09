//! Drama-3 `modded_dac` (`exlr8-codec-v1`) streaming codec loader and runner.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tessera_checkpoint::File;
use tessera_engine::form::{F16_FORM, F32_FORM};
use tessera_engine::modded_dac::{
    Config, RvqStage, RvqWeights, SAMPLE_RATE, causal_conv_ids, decode_program, encode_program,
    f32_to_s16, offset_codes, rvq_encode, slot_axes, tail_conv_ids,
};
use tessera_engine::{Graph, Model, PathSeg, Pins, Recipe, Settings, Tensor, Weight, bind};

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// Expected `__metadata__.format` value in `exlr8-codec.safetensors`.
const CODEC_FORMAT: &str = "exlr8-codec-v1";
/// Initial frame bound when lazily opening the reference-voice encoder.
const DEFAULT_ENC_FRAMES: usize = 1024;

/// Barred BF16 attention rules that diverge across streaming strides.
fn barred_attn() -> Vec<String> {
    [
        "flash_sunk_cuda",
        "flash_sunk_cuda_fallback",
        "flash_sunk_rocm",
        "cuda_decode_verify_tc",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

/// Decoder recipe: F16 weights with FP32 activations, norms, and Snake.
fn decoder_recipe() -> Recipe {
    let mut pins = Pins::all(F16_FORM).activations(F32_FORM).kept(F32_FORM);
    for pat in [
        "*.bias",
        "*.alpha",
        "*.inv_alpha",
        "*norm*",
        "*gamma*",
        "*projected_codes*",
        "*dwconv*",
        "decoder.model.6.*",
    ] {
        pins.named.push((pat.to_string(), F32_FORM));
    }
    let mut barred = barred_attn();
    barred.push("cuda_decode_sunk".to_string());
    Recipe {
        pins,
        barred,
        ..Recipe::default()
    }
}

/// Strict FP32 encoder recipe preserving exact RVQ code parity.
fn encoder_recipe() -> Recipe {
    Recipe {
        pins: Pins::default().activations(F32_FORM).kept(F32_FORM),
        barred: barred_attn(),
        ..Recipe::default()
    }
}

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

/// Cached float reader avoiding redundant reads of multi-tap conv weights.
struct RawCache<'a> {
    file: &'a File,
    cache: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl<'a> RawCache<'a> {
    fn new(file: &'a File) -> Self {
        Self {
            file,
            cache: HashMap::new(),
        }
    }

    fn get(&mut self, name: &str) -> Result<(&[usize], &[f32]), Error> {
        if !self.cache.contains_key(name) {
            let shape = self
                .file
                .shape(name)
                .ok_or_else(|| format!("modded_dac: missing tensor {name}"))?
                .to_vec();
            let vals = self.file.floats(name)?;
            self.cache.insert(name.to_string(), (shape, vals));
        }
        let (shape, vals) = &self.cache[name];
        Ok((shape, vals))
    }
}

/// Packs Conv1d `[co, ci, taps]` into tap-major `[co, taps * ci]`.
fn pack_conv1d(raw: &[f32], shape: &[usize]) -> Result<Vec<f32>, Error> {
    let &[co, ci, taps] = shape else {
        return Err(format!("expected rank-3 conv weight, got {shape:?}").into());
    };
    let mut out = vec![0.0f32; co * taps * ci];
    for o in 0..co {
        for t in 0..taps {
            for i in 0..ci {
                out[o * (taps * ci) + t * ci + i] = raw[(o * ci + i) * taps + t];
            }
        }
    }
    Ok(out)
}

/// Packs ConvTranspose1d `[ci, co, 2*s]` into `[s * co, 2 * ci]`.
fn pack_transconv_near(raw: &[f32], shape: &[usize]) -> Result<Vec<f32>, Error> {
    let &[ci, co, k] = shape else {
        return Err(format!("expected rank-3 transconv weight, got {shape:?}").into());
    };
    if k % 2 != 0 {
        return Err(format!("expected even kernel for transconv, got {shape:?}").into());
    }
    let s = k / 2;
    let mut out = vec![0.0f32; s * co * 2 * ci];
    for i in 0..ci {
        for o in 0..co {
            for u in 0..s {
                let row = (u * co + o) * (2 * ci);
                out[row + i] = raw[(i * co + o) * k + (s + u)];
                out[row + ci + i] = raw[(i * co + o) * k + u];
            }
        }
    }
    Ok(out)
}

/// Packs non-overlapping ConvTranspose1d `[ci, co, k]` into `[k * co, ci]`.
fn pack_transconv(raw: &[f32], shape: &[usize]) -> Result<Vec<f32>, Error> {
    let &[ci, co, k] = shape else {
        return Err(format!("expected rank-3 transconv weight, got {shape:?}").into());
    };
    let mut out = vec![0.0f32; k * co * ci];
    for i in 0..ci {
        for o in 0..co {
            for t in 0..k {
                out[(t * co + o) * ci + i] = raw[(i * co + o) * k + t];
            }
        }
    }
    Ok(out)
}

/// Packs strided Conv1d half (`[co, ci, 2*s]` -> `[co, s * ci]`).
fn pack_strided(raw: &[f32], shape: &[usize], hi: bool) -> Result<Vec<f32>, Error> {
    let &[co, ci, k] = shape else {
        return Err(format!("expected rank-3 strided conv weight, got {shape:?}").into());
    };
    if k % 2 != 0 {
        return Err(format!("expected even kernel for strided conv, got {shape:?}").into());
    }
    let s = k / 2;
    let base = if hi { s } else { 0 };
    let mut out = vec![0.0f32; co * s * ci];
    for o in 0..co {
        for j in 0..s {
            for i in 0..ci {
                out[o * (s * ci) + j * ci + i] = raw[(o * ci + i) * k + (base + j)];
            }
        }
    }
    Ok(out)
}

/// Whether `name` is a 2-tap overlap-add decoder ConvTranspose1d tensor.
fn is_dec_transconv(name: &str, suffix: &str) -> bool {
    name.starts_with("decoder.model.") && name.ends_with(suffix) && name.split('.').count() == 7
}

/// Whether `name` needs non-overlapping transposed-conv `[k * co, ci]` layout.
fn is_upsample_transconv(name: &str) -> bool {
    name.starts_with("quantizer.upsample.") && name.ends_with(".0.conv.weight")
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
    if let Some(base) = name.strip_suffix(".lo") {
        let (shape, raw) = cache.get(base)?;
        return pack_strided(raw, shape, false);
    }
    if let Some(base) = name.strip_suffix(".hi") {
        let (shape, raw) = cache.get(base)?;
        return pack_strided(raw, shape, true);
    }
    if let Some(prefix) = name
        .strip_suffix(".block.1.conv.bias")
        .filter(|_| is_dec_transconv(name, ".block.1.conv.bias"))
    {
        let s = {
            let (wshape, _) = cache.get(&format!("{prefix}.block.1.conv.weight"))?;
            wshape[2] / 2
        };
        let (_, raw) = cache.get(name)?;
        return Ok(raw.repeat(s));
    }
    let mut vals = {
        let (shape, raw) = cache.get(name)?;
        if is_dec_transconv(name, ".block.1.conv.weight") {
            pack_transconv_near(raw, shape)?
        } else if is_upsample_transconv(name) {
            pack_transconv(raw, shape)?
        } else if shape.len() == 3 && shape[1] > 1 && shape[2] > 1 {
            pack_conv1d(raw, shape)?
        } else {
            raw.to_vec()
        }
    };
    if let Some(gamma_name) = folded_gamma(name) {
        let (_, gamma) = cache.get(&gamma_name)?;
        let rows = gamma.len();
        let cols = vals.len() / rows;
        for (o, &g) in gamma.iter().enumerate() {
            for v in &mut vals[o * cols..(o + 1) * cols] {
                *v *= g;
            }
        }
    }
    Ok(vals)
}

/// Loads and packs every weight required by `graph`.
pub fn load_weights(file: &File, graph: &Graph) -> Result<Vec<Weight>, Error> {
    let mut cache = RawCache::new(file);
    let mut resolved = Vec::with_capacity(graph.weights.len());
    for w in &graph.weights {
        let name = PathSeg::dotted(&w.path);
        let data = resolve_weight(&mut cache, &name)?;
        resolved.push((name, Tensor::f32(vec![data.len()], data)));
    }
    let by_name = RefCell::new(resolved.into_iter().collect::<HashMap<String, Tensor>>());
    let tensors = bind(graph, |p| by_name.borrow_mut().remove(&PathSeg::dotted(p)))?;
    Ok(tensors.into_iter().map(Weight::Floats).collect())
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

/// Lazily opened encoder model and RVQ tables.
struct EncoderState {
    model: Model,
    max_frames: usize,
    rvq: RvqWeights,
}

/// Streaming Drama-3 `modded_dac` decoder and reference-voice encoder.
pub struct ModdedDac {
    path: PathBuf,
    cfg: Config,
    settings: Settings,
    max_slots: usize,
    max_stride: usize,
    decoder: Model,
    dec_ids: Vec<[Vec<u32>; 3]>,
    dec_ids_k2: Vec<Vec<u32>>,
    slot_pos: Vec<u32>,
    slot_state: Vec<Vec<f32>>,
    encoder: Option<EncoderState>,
}

/// Builds `(slots, positions)` tensors at upsample factor `scale`.
fn axis_tensors(
    slots: &[usize],
    slot_pos: &[u32],
    stride: usize,
    scale: usize,
) -> (Tensor, Tensor) {
    let (s, p) = slot_axes(slots, slot_pos, stride, scale);
    let rows = s.len();
    (Tensor::u32(vec![rows], s), Tensor::u32(vec![rows], p))
}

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
        if max_slots == 0 || max_stride == 0 {
            return Err("modded_dac: max_slots and max_stride must be positive".into());
        }
        let file = open_file(path)?;
        let graph = decode_program(&cfg, max_slots, max_stride);
        let weights = load_weights(&file, &graph)?;
        let mut decoder = Model::open(graph, &decoder_recipe(), settings)?;
        decoder.load(&weights)?;
        let hop = cfg.frame_samples();
        let max_up_in = hop / cfg.dec_strides[3] as usize;
        let dec_ids = (1..=max_stride)
            .map(|s| {
                std::array::from_fn(|r| causal_conv_ids(s * hop, 7, cfg.dilations[r] as usize))
            })
            .collect();
        let dec_ids_k2 = (1..=max_stride)
            .map(|s| causal_conv_ids(s * max_up_in, 2, 1))
            .collect();
        let state_len = cfg.state_floats();
        Ok(Self {
            path: path.to_path_buf(),
            cfg,
            settings: settings.clone(),
            max_slots,
            max_stride,
            decoder,
            dec_ids,
            dec_ids_k2,
            slot_pos: vec![0; max_slots],
            slot_state: vec![vec![0.0; state_len]; max_slots],
            encoder: None,
        })
    }

    /// Native PCM sample rate (`44_100`).
    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    /// PCM samples emitted per frame (`2048`).
    pub fn frame_samples(&self) -> usize {
        self.cfg.frame_samples()
    }

    /// Codebooks per frame (`10`).
    pub fn num_codebooks(&self) -> usize {
        self.cfg.codebooks as usize
    }

    /// Maximum concurrent streaming slots.
    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Maximum frames decoded per slot in one launch.
    pub fn max_stride(&self) -> usize {
        self.max_stride
    }

    /// Active runner device string (e.g. CUDA, ROCm, Metal, CPU).
    pub fn device(&self) -> String {
        self.decoder.device()
    }

    /// Resets per-slot streaming history before a new utterance.
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), Error> {
        if slot >= self.max_slots {
            return Err(format!("modded_dac: slot {slot} >= {}", self.max_slots).into());
        }
        self.slot_pos[slot] = 0;
        self.slot_state[slot].fill(0.0);
        Ok(())
    }

    /// Decodes frame-major `[M, stride, 10]` codes to float PCM.
    pub fn decode_frames_f32(
        &mut self,
        slots: &[usize],
        codes_frame_major: &[i32],
        stride: usize,
    ) -> Result<Vec<f32>, Error> {
        let m = slots.len();
        let nq = self.num_codebooks();
        if m == 0 || m > self.max_slots {
            return Err(format!("modded_dac: batch {m} outside 1..={}", self.max_slots).into());
        }
        if stride == 0 || stride > self.max_stride {
            return Err(format!(
                "modded_dac: stride {stride} outside 1..={}",
                self.max_stride
            )
            .into());
        }
        let want = m * stride * nq;
        if codes_frame_major.len() != want {
            return Err(format!(
                "modded_dac: expected {want} codes, got {}",
                codes_frame_major.len()
            )
            .into());
        }
        for (i, &s) in slots.iter().enumerate() {
            if s >= self.max_slots {
                return Err(format!("modded_dac: slot {s} >= {}", self.max_slots).into());
            }
            if slots[..i].contains(&s) {
                return Err(format!("modded_dac: duplicate slot {s} in batch").into());
            }
            if u64::from(self.slot_pos[s]) + stride as u64 > self.cfg.context_bound {
                return Err(format!("modded_dac: slot {s} exceeded context bound").into());
            }
        }

        let codes = Tensor::u32(
            vec![m, stride, nq],
            offset_codes(&self.cfg, codes_frame_major),
        );
        let (slots_t, pos_t) = axis_tensors(slots, &self.slot_pos, stride, 1);
        let (slots_u0, pos_u0) = axis_tensors(slots, &self.slot_pos, stride, 2);
        let (slots_u1, pos_u1) = axis_tensors(slots, &self.slot_pos, stride, 4);

        let state_len = self.cfg.state_floats();
        let mut state_buf = Vec::with_capacity(m * state_len);
        for &s in slots {
            state_buf.extend_from_slice(&self.slot_state[s]);
        }
        let state = Tensor::f32(vec![m, state_len], state_buf);

        let id_len = stride * self.frame_samples();
        let ids = &self.dec_ids[stride - 1];
        let [ids0, ids1, ids2] =
            std::array::from_fn(|r| Tensor::u32(vec![id_len, 7], ids[r].clone()));
        let up_len = stride * (self.frame_samples() / self.cfg.dec_strides[3] as usize);
        let ids_k2 = Tensor::u32(vec![up_len, 2], self.dec_ids_k2[stride - 1].clone());
        let tail_len = m * self.cfg.tail_ids_per_batch();
        let tail_ids = Tensor::u32(vec![tail_len], tail_conv_ids(&self.cfg, m, stride));
        let outs = self.decoder.run(&[
            codes, slots_t, pos_t, slots_u0, pos_u0, slots_u1, pos_u1, state, ids0, ids1, ids2,
            ids_k2, tail_ids,
        ])?;
        let next = outs[1].floats()?;
        for (i, &s) in slots.iter().enumerate() {
            self.slot_state[s].copy_from_slice(&next[i * state_len..(i + 1) * state_len]);
            self.slot_pos[s] += stride as u32;
        }
        Ok(outs[0].floats()?.to_vec())
    }

    /// Decodes frame-major `[M, stride, 10]` codes to mono 16-bit PCM.
    pub fn decode_frames(
        &mut self,
        slots: &[usize],
        codes_frame_major: &[i32],
        stride: usize,
    ) -> Result<Vec<i16>, Error> {
        let pcm = self.decode_frames_f32(slots, codes_frame_major, stride)?;
        Ok(f32_to_s16(&pcm))
    }

    /// Decodes one utterance using a stride schedule.
    pub fn decode_streamed(
        &mut self,
        slot: usize,
        codes_frame_major: &[i32],
        strides: &[usize],
    ) -> Result<Vec<i16>, Error> {
        let nq = self.num_codebooks();
        if !codes_frame_major.len().is_multiple_of(nq) {
            return Err("modded_dac: codes length not divisible by codebooks".into());
        }
        let total_frames = codes_frame_major.len() / nq;
        self.reset_slot(slot)?;
        if total_frames == 0 {
            return Ok(Vec::new());
        }
        let sched = if strides.is_empty() {
            &[1, 1, 2, 4][..]
        } else {
            strides
        };
        let mut out = Vec::with_capacity(total_frames * self.frame_samples());
        let mut at = 0usize;
        let mut step = 0usize;
        while at < total_frames {
            let want = sched[step.min(sched.len() - 1)].min(self.max_stride);
            let st = want.min(total_frames - at);
            let slice = &codes_frame_major[at * nq..(at + st) * nq];
            let chunk = self.decode_frames(&[slot], slice, st)?;
            out.extend_from_slice(&chunk);
            at += st;
            step += 1;
        }
        Ok(out)
    }

    /// Encodes 44.1 kHz f32 PCM into frame-major `[F * 10]` codes.
    pub fn encode_audio(&mut self, pcm_44k: &[f32]) -> Result<Vec<i32>, Error> {
        if pcm_44k.is_empty() {
            return Ok(Vec::new());
        }
        let hop = self.frame_samples();
        let frames = pcm_44k.len().div_ceil(hop);
        // Causal encoder: power-of-two padding reuses cached plans identically.
        let bucket = frames.next_power_of_two();
        let need_open = self.encoder.as_ref().is_none_or(|e| e.max_frames < bucket);
        if need_open {
            let max_frames = bucket.max(DEFAULT_ENC_FRAMES);
            let file = open_file(&self.path)?;
            let graph = encode_program(&self.cfg, max_frames);
            let weights = load_weights(&file, &graph)?;
            let rvq = load_rvq(&file, &self.cfg)?;
            let mut model = Model::open(graph, &encoder_recipe(), &self.settings)?;
            model.load(&weights)?;
            self.encoder = Some(EncoderState {
                model,
                max_frames,
                rvq,
            });
        }
        let enc = self.encoder.as_mut().expect("encoder opened");
        let mut padded = vec![0.0f32; bucket * hop];
        padded[..pcm_44k.len()].copy_from_slice(pcm_44k);
        let pcm = Tensor::f32(vec![bucket, hop], padded);
        let zero = Tensor::f32(vec![1], vec![0.0]);
        let enc_pos = Tensor::u32(vec![4 * bucket], (0..(4 * bucket) as u32).collect());
        let id_len = bucket * hop;
        let [ids0, ids1, ids2] = std::array::from_fn(|r| {
            Tensor::u32(
                vec![id_len, 7],
                causal_conv_ids(id_len, 7, self.cfg.dilations[r] as usize),
            )
        });
        let ids_k3 = Tensor::u32(vec![4 * bucket, 3], causal_conv_ids(4 * bucket, 3, 1));
        let outs = enc
            .model
            .run(&[pcm, zero, enc_pos, ids0, ids1, ids2, ids_k3])?;
        let latent = &outs[0].floats()?[..frames * self.cfg.latent as usize];
        Ok(rvq_encode(&enc.rvq, latent, frames))
    }
}
