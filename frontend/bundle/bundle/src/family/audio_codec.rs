//! Shared streaming audio codec weight packers, recipes, and slot state.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tessera_checkpoint::File;
use tessera_engine::form::{F16_FORM, F32_FORM};
use tessera_engine::modded_dac::{causal_conv_ids, f32_to_s16, slot_axes};
use tessera_engine::{Graph, Model, PathSeg, Pins, Recipe, Settings, Tensor, Weight, bind};

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// Barred BF16 attention rules that diverge across streaming strides.
pub(crate) fn barred_attn() -> Vec<String> {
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

/// F16 decoder recipe keeping norms, biases, and Snake FP32.
pub(crate) fn f16_decoder_recipe(f32_patterns: &[&str]) -> Recipe {
    let mut pins = Pins::all(F16_FORM).activations(F32_FORM).kept(F32_FORM);
    for &pat in f32_patterns {
        pins.named.push((pat.to_string(), F32_FORM));
    }
    let mut barred = barred_attn();
    barred.push("cuda_decode_sunk".to_string());
    barred.push("rocm_decode_sunk".to_string());
    Recipe {
        pins,
        barred,
        ..Recipe::default()
    }
}

/// Strict FP32 recipe preserving exact reference-voice encoder parity.
pub(crate) fn fp32_encoder_recipe() -> Recipe {
    Recipe {
        pins: Pins::all(F32_FORM).activations(F32_FORM).kept(F32_FORM),
        barred: barred_attn(),
        ..Recipe::default()
    }
}

/// Cached float reader avoiding redundant reads of shared tensors.
pub(crate) struct RawCache<'a> {
    file: &'a File,
    tag: &'static str,
    cache: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl<'a> RawCache<'a> {
    pub(crate) fn new(file: &'a File, tag: &'static str) -> Self {
        Self {
            file,
            tag,
            cache: HashMap::new(),
        }
    }

    pub(crate) fn get(&mut self, name: &str) -> Result<(&[usize], &[f32]), Error> {
        if !self.cache.contains_key(name) {
            let shape = self
                .file
                .shape(name)
                .ok_or_else(|| format!("{}: missing tensor {name}", self.tag))?
                .to_vec();
            let vals = self.file.floats(name)?;
            self.cache.insert(name.to_string(), (shape, vals));
        }
        let (shape, vals) = &self.cache[name];
        Ok((shape, vals))
    }
}

/// Packs Conv1d `[co, ci, taps]` into tap-major `[co, taps * ci]`.
pub(crate) fn pack_conv1d(raw: &[f32], shape: &[usize]) -> Result<Vec<f32>, Error> {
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
pub(crate) fn pack_transconv_near(raw: &[f32], shape: &[usize]) -> Result<Vec<f32>, Error> {
    let &[ci, co, k] = shape else {
        return Err(format!("expected rank-3 transconv weight, got {shape:?}").into());
    };
    if !k.is_multiple_of(2) {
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
pub(crate) fn pack_transconv(raw: &[f32], shape: &[usize]) -> Result<Vec<f32>, Error> {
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
pub(crate) fn pack_strided(raw: &[f32], shape: &[usize], hi: bool) -> Result<Vec<f32>, Error> {
    let &[co, ci, k] = shape else {
        return Err(format!("expected rank-3 strided conv weight, got {shape:?}").into());
    };
    if !k.is_multiple_of(2) {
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

/// Scales each output channel row of `vals` by `gamma`.
pub(crate) fn fold_gamma(vals: &mut [f32], gamma: &[f32]) {
    let rows = gamma.len();
    let cols = vals.len() / rows;
    for (o, &g) in gamma.iter().enumerate() {
        for v in &mut vals[o * cols..(o + 1) * cols] {
            *v *= g;
        }
    }
}

/// Resolves standard strided, transposed, causal conv, and LayerScale weights.
pub(crate) fn resolve_common_weight(
    cache: &mut RawCache<'_>,
    name: &str,
    dec_root: &str,
    up_root: &str,
    folded_scale: impl Fn(&str) -> Option<String>,
) -> Result<Vec<f32>, Error> {
    let is_dec = |suffix: &str| {
        name.starts_with(dec_root) && name.ends_with(suffix) && name.split('.').count() == 7
    };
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
        .filter(|_| is_dec(".block.1.conv.bias"))
    {
        let s = cache.get(&format!("{prefix}.block.1.conv.weight"))?.0[2] / 2;
        return Ok(cache.get(name)?.1.repeat(s));
    }
    let mut vals = {
        let (shape, raw) = cache.get(name)?;
        if is_dec(".block.1.conv.weight") {
            pack_transconv_near(raw, shape)?
        } else if name.starts_with(up_root) && name.ends_with(".0.conv.weight") {
            pack_transconv(raw, shape)?
        } else if shape.len() == 3 && shape[1] > 1 && shape[2] > 1 {
            pack_conv1d(raw, shape)?
        } else {
            raw.to_vec()
        }
    };
    if let Some(scale_name) = folded_scale(name) {
        let (_, scale) = cache.get(&scale_name)?;
        fold_gamma(&mut vals, scale);
    }
    Ok(vals)
}

/// Loads and binds every graph weight via a model-specific resolver.
pub(crate) fn load_resolved_weights(
    file: &File,
    tag: &'static str,
    graph: &Graph,
    mut resolve: impl FnMut(&mut RawCache<'_>, &str) -> Result<Vec<f32>, Error>,
) -> Result<Vec<Weight>, Error> {
    let mut cache = RawCache::new(file, tag);
    let mut resolved = Vec::with_capacity(graph.weights.len());
    for w in &graph.weights {
        let name = PathSeg::dotted(&w.path);
        let data = resolve(&mut cache, &name)?;
        resolved.push((name, Tensor::f32(vec![data.len()], data)));
    }
    bind_resolved(graph, resolved)
}

/// Binds resolved `(name, tensor)` pairs into graph weight order.
pub(crate) fn bind_resolved(
    graph: &Graph,
    resolved: Vec<(String, Tensor)>,
) -> Result<Vec<Weight>, Error> {
    let by_name = RefCell::new(resolved.into_iter().collect::<HashMap<String, Tensor>>());
    let tensors = bind(graph, |p| by_name.borrow_mut().remove(&PathSeg::dotted(p)))?;
    Ok(tensors.into_iter().map(Weight::Floats).collect())
}

/// Builds `(slots, positions)` tensors at upsample factor `scale`.
pub(crate) fn axis_tensors(
    slots: &[usize],
    slot_pos: &[u32],
    stride: usize,
    scale: usize,
) -> (Tensor, Tensor) {
    let (s, p) = slot_axes(slots, slot_pos, stride, scale);
    let rows = s.len();
    (Tensor::u32(vec![rows], s), Tensor::u32(vec![rows], p))
}

/// Per-slot position and streaming conv-tail state shared across audio codecs.
pub(crate) struct StreamSlots {
    tag: &'static str,
    max_slots: usize,
    max_stride: usize,
    context_bound: u64,
    state_len: usize,
    pub(crate) pos: Vec<u32>,
    state: Vec<Vec<f32>>,
}

impl StreamSlots {
    pub(crate) fn new(
        tag: &'static str,
        max_slots: usize,
        max_stride: usize,
        state_len: usize,
        context_bound: u64,
    ) -> Result<Self, Error> {
        if max_slots == 0 || max_stride == 0 {
            return Err(format!("{tag}: max_slots and max_stride must be positive").into());
        }
        Ok(Self {
            tag,
            max_slots,
            max_stride,
            context_bound,
            state_len,
            pos: vec![0; max_slots],
            state: vec![vec![0.0; state_len]; max_slots],
        })
    }

    pub(crate) fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub(crate) fn max_stride(&self) -> usize {
        self.max_stride
    }

    pub(crate) fn reset_slot(&mut self, slot: usize) -> Result<(), Error> {
        if slot >= self.max_slots {
            return Err(format!("{}: slot {slot} >= {}", self.tag, self.max_slots).into());
        }
        self.pos[slot] = 0;
        self.state[slot].fill(0.0);
        Ok(())
    }

    pub(crate) fn validate_batch(
        &self,
        slots: &[usize],
        codes_len: usize,
        nq: usize,
        stride: usize,
    ) -> Result<(), Error> {
        let m = slots.len();
        if m == 0 || m > self.max_slots {
            return Err(format!("{}: batch {m} outside 1..={}", self.tag, self.max_slots).into());
        }
        if stride == 0 || stride > self.max_stride {
            return Err(format!(
                "{}: stride {stride} outside 1..={}",
                self.tag, self.max_stride
            )
            .into());
        }
        let want = m * stride * nq;
        if codes_len != want {
            return Err(format!("{}: expected {want} codes, got {codes_len}", self.tag).into());
        }
        for (i, &s) in slots.iter().enumerate() {
            if s >= self.max_slots {
                return Err(format!("{}: slot {s} >= {}", self.tag, self.max_slots).into());
            }
            if slots[..i].contains(&s) {
                return Err(format!("{}: duplicate slot {s} in batch", self.tag).into());
            }
            if u64::from(self.pos[s]) + stride as u64 > self.context_bound {
                return Err(format!("{}: slot {s} exceeded context bound", self.tag).into());
            }
        }
        Ok(())
    }

    pub(crate) fn pack_state(&self, slots: &[usize]) -> Tensor {
        let mut buf = Vec::with_capacity(slots.len() * self.state_len);
        for &s in slots {
            buf.extend_from_slice(&self.state[s]);
        }
        Tensor::f32(vec![slots.len(), self.state_len], buf)
    }

    pub(crate) fn commit(&mut self, slots: &[usize], next: &[f32], stride: usize) {
        for (i, &s) in slots.iter().enumerate() {
            self.state[s].copy_from_slice(&next[i * self.state_len..(i + 1) * self.state_len]);
            self.pos[s] += stride as u32;
        }
    }
}

/// Geometry and bounds for a shared streaming audio codec decoder.
pub(crate) struct StreamDecoderSpec {
    pub tag: &'static str,
    pub max_slots: usize,
    pub max_stride: usize,
    pub state_len: usize,
    pub context_bound: u64,
    pub hop: usize,
    pub last_stride: usize,
    pub dilations: [u64; 3],
    pub up0: usize,
    pub up1: usize,
    pub codebooks: usize,
    pub tail_per_b: usize,
    pub with_k3: bool,
}

type OffsetFn = Box<dyn Fn(&[i32]) -> Vec<u32> + Send + Sync>;
type TailFn = Box<dyn Fn(usize, usize) -> Vec<u32> + Send + Sync>;

/// In-flight overlapped decode batch awaiting `finish_decode_frames`.
struct PendingDecode {
    slots: Vec<usize>,
    stride: usize,
}

fn decode_refs<'a>(
    dyn_in: &'a [Tensor; 9],
    k3: Option<&'a Tensor>,
    ids: &'a [Tensor; 3],
    ids_k2: &'a Tensor,
) -> Vec<&'a Tensor> {
    let mut refs = Vec::with_capacity(14);
    refs.extend(dyn_in[..8].iter());
    if let Some(t) = k3 {
        refs.push(t);
    }
    refs.extend([&ids[0], &ids[1], &ids[2], ids_k2, &dyn_in[8]]);
    refs
}

/// Shared streaming audio codec decoder runtime across DAC/BigVGAN families.
pub(crate) struct StreamDecoder {
    slots: StreamSlots,
    model: Model,
    dec_k3: Option<Vec<Tensor>>,
    dec_ids: Vec<[Tensor; 3]>,
    dec_ids_k2: Vec<Tensor>,
    hop: usize,
    up0: usize,
    up1: usize,
    codebooks: usize,
    tail_per_b: usize,
    offset_fn: OffsetFn,
    tail_fn: TailFn,
    pending: Option<PendingDecode>,
}

impl StreamDecoder {
    pub(crate) fn open(
        spec: StreamDecoderSpec,
        graph: Graph,
        weights: &[Weight],
        f32_pats: &[&str],
        settings: &Settings,
        offset_fn: impl Fn(&[i32]) -> Vec<u32> + Send + Sync + 'static,
        tail_fn: impl Fn(usize, usize) -> Vec<u32> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        let slots = StreamSlots::new(
            spec.tag,
            spec.max_slots,
            spec.max_stride,
            spec.state_len,
            spec.context_bound,
        )?;
        let mut model = Model::open(graph, &f16_decoder_recipe(f32_pats), settings)?;
        if !weights.is_empty() {
            model.load(weights)?;
        }
        let max_up_in = spec.hop / spec.last_stride;
        let dec_k3 = spec.with_k3.then(|| {
            (1..=spec.max_stride)
                .map(|s| Tensor::u32(vec![s, 3], causal_conv_ids(s, 3, 1)))
                .collect()
        });
        let dec_ids = (1..=spec.max_stride)
            .map(|s| {
                let id_len = s * spec.hop;
                std::array::from_fn(|r| {
                    Tensor::u32(
                        vec![id_len, 7],
                        causal_conv_ids(id_len, 7, spec.dilations[r] as usize),
                    )
                })
            })
            .collect();
        let dec_ids_k2 = (1..=spec.max_stride)
            .map(|s| {
                let up_len = s * max_up_in;
                Tensor::u32(vec![up_len, 2], causal_conv_ids(up_len, 2, 1))
            })
            .collect();
        Ok(Self {
            slots,
            model,
            dec_k3,
            dec_ids,
            dec_ids_k2,
            hop: spec.hop,
            up0: spec.up0,
            up1: spec.up1,
            codebooks: spec.codebooks,
            tail_per_b: spec.tail_per_b,
            offset_fn: Box::new(offset_fn),
            tail_fn: Box::new(tail_fn),
            pending: None,
        })
    }

    pub(crate) fn frame_samples(&self) -> usize {
        self.hop
    }

    pub(crate) fn num_codebooks(&self) -> usize {
        self.codebooks
    }

    pub(crate) fn max_slots(&self) -> usize {
        self.slots.max_slots()
    }

    pub(crate) fn max_stride(&self) -> usize {
        self.slots.max_stride()
    }

    pub(crate) fn device(&self) -> String {
        self.model.device()
    }

    pub(crate) fn supports_overlap(&self) -> bool {
        self.model.supports_overlap()
    }

    pub(crate) fn drain_pending(&mut self) -> Result<(), Error> {
        if self.pending.is_some() {
            let _ = self.finish_decode_frames_f32()?;
        }
        Ok(())
    }

    pub(crate) fn reset_slot(&mut self, slot: usize) -> Result<(), Error> {
        self.drain_pending()?;
        self.slots.reset_slot(slot)
    }

    fn build_decode_inputs(
        &self,
        slots: &[usize],
        codes_frame_major: &[i32],
        stride: usize,
        nq: usize,
    ) -> Result<[Tensor; 9], Error> {
        let m = slots.len();
        self.slots
            .validate_batch(slots, codes_frame_major.len(), nq, stride)?;
        let codes = Tensor::u32(vec![m, stride, nq], (self.offset_fn)(codes_frame_major));
        let (slots_t, pos_t) = axis_tensors(slots, &self.slots.pos, stride, 1);
        let (slots_u0, pos_u0) = axis_tensors(slots, &self.slots.pos, stride, self.up0);
        let (slots_u1, pos_u1) = axis_tensors(slots, &self.slots.pos, stride, self.up1);
        let state = self.slots.pack_state(slots);
        let tail_ids = Tensor::u32(vec![m * self.tail_per_b], (self.tail_fn)(m, stride));
        Ok([
            codes, slots_t, pos_t, slots_u0, pos_u0, slots_u1, pos_u1, state, tail_ids,
        ])
    }

    fn apply_decode_outputs(
        &mut self,
        slots: &[usize],
        stride: usize,
        outs: &[Tensor],
    ) -> Result<Vec<f32>, Error> {
        self.slots.commit(slots, outs[1].floats()?, stride);
        Ok(outs[0].floats()?.to_vec())
    }

    pub(crate) fn decode_frames_f32(
        &mut self,
        slots: &[usize],
        codes_frame_major: &[i32],
        stride: usize,
        nq: usize,
    ) -> Result<Vec<f32>, Error> {
        self.drain_pending()?;
        let dyn_in = self.build_decode_inputs(slots, codes_frame_major, stride, nq)?;
        let k3 = self.dec_k3.as_ref().map(|v| &v[stride - 1]);
        let refs = decode_refs(
            &dyn_in,
            k3,
            &self.dec_ids[stride - 1],
            &self.dec_ids_k2[stride - 1],
        );
        let outs = self.model.run_refs(&refs)?;
        self.apply_decode_outputs(slots, stride, &outs)
    }

    pub(crate) fn launch_decode_frames(
        &mut self,
        slots: &[usize],
        codes_frame_major: &[i32],
        stride: usize,
        nq: usize,
    ) -> Result<(), Error> {
        self.drain_pending()?;
        let dyn_in = self.build_decode_inputs(slots, codes_frame_major, stride, nq)?;
        let k3 = self.dec_k3.as_ref().map(|v| &v[stride - 1]);
        let refs = decode_refs(
            &dyn_in,
            k3,
            &self.dec_ids[stride - 1],
            &self.dec_ids_k2[stride - 1],
        );
        self.model.launch_overlap(&refs)?;
        self.pending = Some(PendingDecode {
            slots: slots.to_vec(),
            stride,
        });
        Ok(())
    }

    pub(crate) fn finish_decode_frames_f32(&mut self) -> Result<Vec<f32>, Error> {
        let Some(p) = self.pending.take() else {
            return Err(format!("{}: no pending decode to finish", self.slots.tag).into());
        };
        let outs = self
            .model
            .finish_overlap()?
            .ok_or_else(|| format!("{}: decoder had no pending overlap", self.slots.tag))?;
        self.apply_decode_outputs(&p.slots, p.stride, &outs)
    }

    pub(crate) fn decode_streamed(
        &mut self,
        slot: usize,
        codes_frame_major: &[i32],
        strides: &[usize],
    ) -> Result<Vec<i16>, Error> {
        let nq = self.codebooks;
        if !codes_frame_major.len().is_multiple_of(nq) {
            return Err(format!(
                "{}: codes length not divisible by codebooks",
                self.slots.tag
            )
            .into());
        }
        let total = codes_frame_major.len() / nq;
        self.reset_slot(slot)?;
        if total == 0 {
            return Ok(Vec::new());
        }
        let sched = if strides.is_empty() {
            &[1, 1, 2, 4][..]
        } else {
            strides
        };
        let max_s = self.slots.max_stride();
        let mut out = Vec::with_capacity(total * self.hop);
        let mut at = 0usize;
        let mut step = 0usize;
        while at < total {
            let want = sched[step.min(sched.len() - 1)].min(max_s);
            let st = want.min(total - at);
            let pcm = self.decode_frames_f32(
                &[slot],
                &codes_frame_major[at * nq..(at + st) * nq],
                st,
                nq,
            )?;
            out.extend_from_slice(&f32_to_s16(&pcm));
            at += st;
            step += 1;
        }
        Ok(out)
    }
}

/// Lazily opened FP32 encoder model and RVQ codebook tables.
pub(crate) struct LazyEncoder<R> {
    pub(crate) model: Model,
    pub(crate) max_frames: usize,
    pub(crate) rvq: R,
}

impl<R> LazyEncoder<R> {
    /// Opens or grows an FP32 encoder to `bucket` frames.
    pub(crate) fn ensure<'a>(
        slot: &'a mut Option<Self>,
        bucket: usize,
        default_frames: usize,
        settings: &Settings,
        build: impl FnOnce(usize) -> Result<(Graph, Vec<Weight>, R), Error>,
    ) -> Result<&'a mut Self, Error> {
        if slot.as_ref().is_none_or(|e| e.max_frames < bucket) {
            let max_frames = bucket.max(default_frames);
            let (graph, weights, rvq) = build(max_frames)?;
            let mut model = Model::open(graph, &fp32_encoder_recipe(), settings)?;
            model.load(&weights)?;
            *slot = Some(Self {
                model,
                max_frames,
                rvq,
            });
        }
        Ok(slot.as_mut().expect("encoder opened"))
    }
}

/// Zero-pads mono PCM into `[bucket, hop]` plus scalar zero.
pub(crate) fn enc_pcm_inputs(pcm: &[f32], bucket: usize, hop: usize) -> (Tensor, Tensor) {
    let mut padded = vec![0.0f32; bucket * hop];
    padded[..pcm.len()].copy_from_slice(pcm);
    (
        Tensor::f32(vec![bucket, hop], padded),
        Tensor::f32(vec![1], vec![0.0]),
    )
}

/// Model-specific hooks for a streaming audio codec family.
pub(crate) trait CodecFamily: Sized {
    type Config: Clone + Send + Sync + 'static;
    type Rvq;
    const DEC_F32_PATS: &'static [&'static str];
    const DEFAULT_ENC_FRAMES: usize;

    fn open_file(path: &Path) -> Result<File, Error>;
    fn decode_graph(cfg: &Self::Config, max_slots: usize, max_stride: usize) -> Graph;
    fn encode_graph(cfg: &Self::Config, max_frames: usize) -> Graph;
    fn load_weights(file: &File, cfg: &Self::Config, graph: &Graph) -> Result<Vec<Weight>, Error>;
    fn load_rvq(file: &File, cfg: &Self::Config) -> Result<Self::Rvq, Error>;
    fn stream_spec(cfg: &Self::Config, max_slots: usize, max_stride: usize) -> StreamDecoderSpec;
    fn offset_codes(cfg: &Self::Config, codes: &[i32]) -> Vec<u32>;
    fn tail_ids(cfg: &Self::Config, m: usize, stride: usize) -> Vec<u32>;
    fn enc_bucket(frames: usize) -> usize;
    fn enc_inputs(cfg: &Self::Config, pcm: Tensor, zero: Tensor, bucket: usize) -> Vec<Tensor>;
    fn enc_hidden(cfg: &Self::Config) -> usize;
    fn rvq_encode(rvq: &Self::Rvq, latent: &[f32], frames: usize) -> Vec<i32>;
}

/// Combined streaming decoder and lazy FP32 encoder runtime.
pub(crate) struct CodecRunner<F: CodecFamily> {
    path: PathBuf,
    cfg: F::Config,
    settings: Settings,
    pub(crate) stream: StreamDecoder,
    encoder: Option<LazyEncoder<F::Rvq>>,
}

impl<F: CodecFamily> CodecRunner<F> {
    /// Opens a codec file and initializes its streaming decoder.
    pub(crate) fn open(
        path: &Path,
        cfg: F::Config,
        max_slots: usize,
        max_stride: usize,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let file = F::open_file(path)?;
        let graph = F::decode_graph(&cfg, max_slots, max_stride);
        let weights = if tessera_engine::sizer::counting() {
            Vec::new()
        } else {
            F::load_weights(&file, &cfg, &graph)?
        };
        let (cfg_off, cfg_tail) = (cfg.clone(), cfg.clone());
        let stream = StreamDecoder::open(
            F::stream_spec(&cfg, max_slots, max_stride),
            graph,
            &weights,
            F::DEC_F32_PATS,
            settings,
            move |c| F::offset_codes(&cfg_off, c),
            move |m, s| F::tail_ids(&cfg_tail, m, s),
        )?;
        Ok(Self {
            path: path.to_path_buf(),
            cfg,
            settings: settings.clone(),
            stream,
            encoder: None,
        })
    }

    /// Lazily opens the FP32 encoder and encodes mono PCM.
    pub(crate) fn encode_audio(&mut self, pcm: &[f32], hop: usize) -> Result<Vec<i32>, Error> {
        self.stream.drain_pending()?;
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        let frames = pcm.len().div_ceil(hop);
        let bucket = F::enc_bucket(frames);
        let (path, cfg) = (&self.path, &self.cfg);
        let enc = LazyEncoder::ensure(
            &mut self.encoder,
            bucket,
            F::DEFAULT_ENC_FRAMES,
            &self.settings,
            |max_frames| {
                let file = F::open_file(path)?;
                let graph = F::encode_graph(cfg, max_frames);
                let weights = F::load_weights(&file, cfg, &graph)?;
                let rvq = F::load_rvq(&file, cfg)?;
                Ok((graph, weights, rvq))
            },
        )?;
        let (pcm_t, zero) = enc_pcm_inputs(pcm, bucket, hop);
        let inputs = F::enc_inputs(&self.cfg, pcm_t, zero, bucket);
        let outs = enc.model.run(&inputs)?;
        let latent = &outs[0].floats()?[..frames * F::enc_hidden(&self.cfg)];
        Ok(F::rvq_encode(&enc.rvq, latent, frames))
    }
}

/// Implements standard streaming-decoder forwarding methods on a codec wrapper.
macro_rules! impl_stream_codec {
    ($ty:ty, $rate:expr) => {
        impl $ty {
            /// Native PCM sample rate in Hz.
            pub fn sample_rate(&self) -> u32 {
                $rate
            }

            /// PCM samples emitted per codec frame.
            pub fn frame_samples(&self) -> usize {
                self.0.stream.frame_samples()
            }

            /// Codebooks decoded per frame.
            pub fn num_codebooks(&self) -> usize {
                self.0.stream.num_codebooks()
            }

            /// Maximum concurrent streaming slots.
            pub fn max_slots(&self) -> usize {
                self.0.stream.max_slots()
            }

            /// Maximum frames decoded per slot in one launch.
            pub fn max_stride(&self) -> usize {
                self.0.stream.max_stride()
            }

            /// Active runner device string.
            pub fn device(&self) -> String {
                self.0.stream.device()
            }

            /// Resets per-slot streaming history before a new utterance.
            pub fn reset_slot(
                &mut self,
                slot: usize,
            ) -> Result<(), $crate::family::audio_codec::Error> {
                self.0.stream.reset_slot(slot)
            }

            /// Decodes frame-major codes to float PCM.
            pub fn decode_frames_f32(
                &mut self,
                slots: &[usize],
                codes_frame_major: &[i32],
                stride: usize,
            ) -> Result<Vec<f32>, $crate::family::audio_codec::Error> {
                let nq = self.num_codebooks();
                self.0
                    .stream
                    .decode_frames_f32(slots, codes_frame_major, stride, nq)
            }

            /// Decodes frame-major codes to mono 16-bit PCM.
            pub fn decode_frames(
                &mut self,
                slots: &[usize],
                codes_frame_major: &[i32],
                stride: usize,
            ) -> Result<Vec<i16>, $crate::family::audio_codec::Error> {
                Ok(tessera_engine::modded_dac::f32_to_s16(
                    &self.decode_frames_f32(slots, codes_frame_major, stride)?,
                ))
            }

            /// Whether the decoder runner supports side-lane GPU overlap.
            pub fn supports_overlap(&self) -> bool {
                self.0.stream.supports_overlap()
            }

            /// Queues frame-major decode asynchronously on `OVERLAP_LANE`.
            pub fn launch_decode_frames(
                &mut self,
                slots: &[usize],
                codes_frame_major: &[i32],
                stride: usize,
            ) -> Result<(), $crate::family::audio_codec::Error> {
                let nq = self.num_codebooks();
                self.0
                    .stream
                    .launch_decode_frames(slots, codes_frame_major, stride, nq)
            }

            /// Waits for the queued decode and returns mono 16-bit PCM.
            pub fn finish_decode_frames(
                &mut self,
            ) -> Result<Vec<i16>, $crate::family::audio_codec::Error> {
                Ok(tessera_engine::modded_dac::f32_to_s16(
                    &self.0.stream.finish_decode_frames_f32()?,
                ))
            }

            /// Decodes one utterance using a streaming stride schedule.
            pub fn decode_streamed(
                &mut self,
                slot: usize,
                codes_frame_major: &[i32],
                strides: &[usize],
            ) -> Result<Vec<i16>, $crate::family::audio_codec::Error> {
                self.0
                    .stream
                    .decode_streamed(slot, codes_frame_major, strides)
            }
        }
    };
}

pub(crate) use impl_stream_codec;
