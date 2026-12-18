//! Resolve formats once and size the pinned graphs.

use super::{CpResult, Result, RowFp8, Transformer, build_transformer};
use crate::Overrides;
use crate::family::qwen3_vl::{TextTaps, text_taps};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use tessera_checkpoint::{Error as CpError, Offer, Shards, Slice};
use tessera_engine::ideogram46::{IN_CHANNELS, REF_CHANNELS};
use tessera_engine::{Bf16, E4M3, Filed, Graph, Pins};
use tessera_overlay::adapters::Dynamic;
use tessera_overlay::merge::SliceOp;
use tessera_overlay::{Modules, OverlayFile, OverlaySpec};

const QWEN3_VL_TAPS: [u64; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];

/// Hardware support and preferred block-scaled weight layout.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Portable,
    Flat,
    Tiled,
}

impl Layout {
    /// Explicit plans can be inspected on another machine.
    pub(super) fn explicit(dtype: &str) -> Result<Self> {
        if dtype == "auto" {
            return Err("auto needs a target layout, use WeightPlan::open".into());
        }
        Ok(Self::Flat)
    }
}

/// A checkpoint and adapter set with a concrete DiT format.
pub(super) struct Format<'a> {
    pub dtype: &'a str,
    pub native: Option<RowFp8>,
}

impl<'a> Format<'a> {
    pub fn resolve(
        dir: &Path,
        requested: &'a str,
        layout: Layout,
        loras: &[OverlaySpec],
    ) -> Result<Self> {
        let explicit = matches!(requested, "fp8" | "fp8_tile");
        if layout == Layout::Portable
            && (explicit || requested == "mxfp8_tile" || requested.starts_with("nvfp4"))
        {
            return Err(format!(
                "--transformer-dtype {requested} needs block-scaled MMA on CUDA sm_120 or sm_121; use auto or mxfp8"
            ).into());
        }
        let active = loras.iter().any(|s| s.scale != 0.0);
        if explicit && active {
            return Err(format!(
                "--transformer-dtype {requested} cannot keep native FP8 codes with active LoRA; use auto or mxfp8"
            ).into());
        }
        let mut rows = RowFp8::open(&dir.join("transformer"))?;
        // A LoRA's matrices get new codes in the same form.
        let native = explicit || (requested == "auto" && layout != Layout::Portable);
        let native = native && rows.covers();
        if explicit && !native {
            return Err(format!(
                "--transformer-dtype {requested} requires E4M3 weights and F32 row scales for every DiT block matrix; use auto or mxfp8"
            ).into());
        }
        let dtype = match (requested, layout, native) {
            ("auto", Layout::Portable, _) => "bf16",
            ("auto", Layout::Tiled, true) => "fp8_tile",
            ("auto", Layout::Tiled, false) => "mxfp8_tile",
            ("auto", Layout::Flat, true) => "fp8",
            ("auto", Layout::Flat, false) => "mxfp8",
            _ => requested,
        };
        rows.tiled = dtype == "fp8_tile";
        Ok(Self {
            dtype,
            native: native.then_some(rows),
        })
    }
}

/// The flat reservation used by the engine's weight slots.
fn weight_bytes(graph: &Graph, pins: &Pins) -> Result<u64> {
    let mut total = 0u64;
    for w in &graph.weights {
        let elements =
            w.ty.shape
                .0
                .iter()
                .try_fold(1usize, |n, d| {
                    let axis = d.value(&graph.dims, &|_| None)?;
                    n.checked_mul(usize::try_from(axis).ok()?)
                })
                .ok_or("invalid Ideogram weight shape")?;
        let bytes = pins.form(&w.path).bytes(elements);
        total = total
            .checked_add(bytes as u64)
            .ok_or("Ideogram weight size overflow")?;
    }
    Ok(total)
}

#[derive(Clone, Copy, Default)]
struct VaeBytes {
    packed: u64,
    floats: u64,
    largest: u64,
}

impl VaeBytes {
    fn add(&mut self, shape: &[usize]) -> Result<()> {
        let n = shape
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d as u64))
            .ok_or("invalid VAE weight shape")?;
        let width = if shape.len() >= 2 { 2 } else { 4 };
        self.packed = self.packed.saturating_add(n.saturating_mul(width));
        let bytes = n.saturating_mul(size_of::<f32>() as u64);
        self.floats = self.floats.saturating_add(bytes);
        self.largest = self.largest.max(bytes);
        Ok(())
    }

    fn peak(&self) -> u64 {
        // Transposing the largest convolution can hold both layouts.
        self.floats.saturating_add(self.largest)
    }
}

/// Graphs and their checkpoint streams, reusable after offload.
pub struct WeightPlan {
    pub dit: Transformer,
    pub text: TextTaps,
    pub dit_dtype: String,
    pub text_dtype: String,
    pub stages: [u64; 3],
    /// DiT conditioning, AdaLN and step graph bytes.
    pub dit_stages: [u64; 3],
    /// Cold VAE host bytes for generation and editing respectively.
    pub vae_host: [u64; 2],
    sizes: [u64; 4],
    layout: Layout,
    requested: String,
}

impl WeightPlan {
    /// Resolves adapters, shapes and storage without reading weight data.
    pub fn open(
        dir: &Path,
        sizes: [u64; 4],
        [dit_dtype, text_dtype]: [&str; 2],
        layout: Layout,
        overrides: &Overrides,
        loras: &[OverlaySpec],
    ) -> Result<Self> {
        let requested = dit_dtype.to_owned();
        let format = Format::resolve(dir, dit_dtype, layout, loras)?;
        let dit_dtype = format.dtype.to_owned();
        let dit = build_transformer(dir, sizes, format, overrides, loras)?;
        let channels = [
            ("in_channels", dit.config.in_channels, IN_CHANNELS),
            ("ref_in_channels", dit.config.ref_in_channels, REF_CHANNELS),
        ];
        for (key, held, want) in channels {
            if held != want {
                let msg = format!("Ideogram packs {want} latent channels but {key} is {held}");
                return Err(msg.into());
            }
        }
        let text_dtype = if text_dtype == "auto" {
            "bf16"
        } else {
            text_dtype
        };
        let text = text_taps(
            &dir.join("text_encoder"),
            sizes[0],
            &QWEN3_VL_TAPS,
            Some(text_dtype),
            &overrides.under("text_encoder"),
        )?;
        let features = (text.hidden * QWEN3_VL_TAPS.len()) as u64;
        if dit.config.llm_features_dim != features {
            return Err(format!(
                "Ideogram expects {} text features but Qwen3-VL taps return {features}",
                dit.config.llm_features_dim
            )
            .into());
        }
        let mut dit_stages = [0; 3];
        for (bytes, stage) in dit_stages
            .iter_mut()
            .zip([&dit.cond, &dit.adaln, &dit.step])
        {
            *bytes = weight_bytes(&stage.graph, &stage.pins)?;
        }
        let text_bytes = weight_bytes(&text.graph, &text.pins)?;
        let mut stages = [dit_stages.iter().sum(), text_bytes, 0];
        let mut vae = [VaeBytes::default(); 2];
        for slice in tessera_bundle_core::offer(&dir.join("vae"), None)?.slices() {
            let encoder =
                slice.name.starts_with("encoder.") || slice.name.starts_with("quant_conv.");
            vae[usize::from(encoder)].add(&slice.shape)?;
        }
        let [decode, encode] = vae;
        stages[2] = decode.packed.saturating_add(encode.packed);
        let vae_host = [
            decode.peak(),
            decode
                .peak()
                .saturating_add(encode.packed)
                .max(encode.peak().saturating_add(decode.packed)),
        ];
        Ok(Self {
            dit,
            text,
            dit_dtype,
            text_dtype: text_dtype.into(),
            stages,
            dit_stages,
            vae_host,
            sizes,
            layout,
            requested,
        })
    }

    /// The actual pins, including mixed or unaligned matrices.
    pub fn summary(&self) -> String {
        let counts = |graph: &Graph, pins: &Pins| {
            let mut forms = BTreeMap::new();
            for w in &graph.weights {
                *forms.entry(pins.form(&w.path).name()).or_insert(0) += 1;
            }
            forms
        };
        let note = self
            .dit
            .note
            .as_deref()
            .map_or(String::new(), |n| format!("; {n}"));
        format!(
            "Ideogram weights: DiT {} step {:?}, conditioning {:?}, AdaLN {:?}, text {} {:?}, VAE bf16, stage bytes {:?}{note}",
            self.dit_dtype,
            counts(&self.dit.step.graph, &self.dit.step.pins),
            counts(&self.dit.cond.graph, &self.dit.cond.pins),
            counts(&self.dit.adaln.graph, &self.dit.adaln.pins),
            self.text_dtype,
            counts(&self.text.graph, &self.text.pins),
            self.stages,
        )
    }
}

/// Explicit-format estimate without adapters or configuration overrides.
pub fn stage_bytes(dir: &Path, dit: &str, te: &str) -> Result<[u64; 3]> {
    Ok(WeightPlan::open(
        dir,
        [1, 1, 2, 1],
        [dit, te],
        Layout::explicit(dit)?,
        &Overrides::default(),
        &[],
    )?
    .stages)
}

impl WeightPlan {
    /// Build a separate transformer without reopening text or vision.
    pub fn merged(
        &self,
        dir: &Path,
        overrides: &Overrides,
        specs: &[OverlaySpec],
    ) -> Result<Transformer> {
        let format = Format::resolve(dir, &self.requested, self.layout, specs)?;
        build_transformer(dir, self.sizes, format, overrides, specs)
    }

    /// Resolve checkpoint stems against the fused denoiser graph.
    pub fn dynamic(&self, specs: &[OverlaySpec]) -> Result<tessera_overlay::adapters::Dynamic> {
        let stage = &self.dit.step;
        let names = targets(&stage.graph)?;
        let named = (specs, Some(&*self.dit.modules));
        Dynamic::stage(
            &stage.graph,
            stage.pins.clone(),
            named,
            |_| true,
            |stem| names.get(stem).copied().into_iter().collect(),
        )
    }

    /// The first adapter stem on the conditioning graph, if any.
    pub fn conditioned(&self, specs: &[OverlaySpec]) -> Result<Option<String>> {
        let names = targets(&self.dit.cond.graph)?;
        for spec in specs {
            for entry in OverlayFile::named(spec, Some(&*self.dit.modules))?.entries() {
                if names.contains_key(&entry.stem) {
                    return Ok(Some(entry.stem.clone()));
                }
            }
        }
        Ok(None)
    }

    /// Split LoRA files between denoising and timestep projections.
    pub fn branches(&self, specs: &[OverlaySpec]) -> Result<(Dynamic, Option<Dynamic>)> {
        if let Some(stem) = self.conditioned(specs)? {
            return Err(format!(
                "dynamic LoRA has no branch for the conditioning weight `{stem}`: \
                 use lora_mode merged or cached"
            )
            .into());
        }
        let step = &self.dit.step;
        let time = &self.dit.adaln;
        let step_names = targets(&step.graph)?;
        let time_names = targets(&time.graph)?;
        let named = (specs, Some(&*self.dit.modules));
        let is_time = |stem: &str| time_names.contains_key(stem);
        let denoise = Dynamic::stage(
            &step.graph,
            step.pins.clone(),
            named,
            |stem| !is_time(stem),
            |stem| step_names.get(stem).copied().into_iter().collect(),
        )?;
        let schedule = Dynamic::stage(&time.graph, time.pins.clone(), named, is_time, |stem| {
            time_names.get(stem).copied().into_iter().collect()
        })?;
        Ok((denoise, (schedule.bytes() > 0).then_some(schedule)))
    }
}

/// Checkpoint stems of `graph`'s weights, with split attention names.
fn targets(graph: &Graph) -> Result<BTreeMap<String, (usize, SliceOp)>> {
    let mut names = BTreeMap::new();
    let rules = super::repo("ideogram46").ok_or("missing Ideogram weight rules")?;
    for (index, w) in graph.weights.iter().enumerate() {
        let path = tessera_engine::PathSeg::dotted(&w.path);
        let mut add = |name, op| {
            names.insert(name, (index, op));
        };
        if let Some((id, kind)) = path.strip_prefix("layers.").and_then(|s| s.split_once('.')) {
            let key = format!("layers.*.{kind}");
            if let Some((_, stem)) = rules.iter().find(|r| r.0 == key) {
                add(stem.replace('*', id), SliceOp::Full);
            }
            let prefix = format!("layers.{id}.attention");
            if kind == "qkv" {
                for (n, letter) in ["q", "k", "v"].iter().enumerate() {
                    add(format!("{prefix}.to_{letter}"), SliceOp::IntoThird(n));
                }
            } else if kind == "o" {
                add(format!("{prefix}.to_out.0"), SliceOp::Full);
            }
        } else if let Some((_, stem)) = rules.iter().find(|r| r.0 == path) {
            add(stem.clone(), SliceOp::Full);
        }
    }
    Ok(names)
}

/// Every module name of the conditioning, AdaLN and step graphs.
pub(super) fn modules(graphs: [&Graph; 3]) -> Result<Modules> {
    let mut names = Vec::new();
    for graph in graphs {
        names.extend(targets(graph)?.into_keys());
    }
    // Dynamic LoRA has no branch for the conditioning graph.
    let cond = targets(graphs[0])?.into_keys();
    Ok(Modules::new(names).merge_only(cond))
}

tessera_bundle_core::arch::scatter! {
    #[scatter(tessera_bundle_core::hooks::OFFER_HOOKS)]
    static ROW_SCALED: tessera_bundle_core::hooks::OfferHook = row_scaled;
}

/// The Ideogram FP8 marker or transformer class, past explicit schemes.
fn row_scaled_dir(dir: &Path) -> bool {
    let read = std::fs::read_to_string(dir.join("config.json"));
    let Some(root) = read
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
    else {
        return false;
    };
    let quant = (root.get("quantization_config"))
        .or_else(|| root.pointer("/text_config/quantization_config"));
    if quant.is_some_and(|q| q.get("quant_method").is_some())
        || dir.join("hf_quant_config.json").is_file()
    {
        return false;
    }
    let marked = |v: Option<&Value>| {
        v.and_then(|o| o.get("ideogram_fp8_weight_only")) == Some(&Value::Bool(true))
    };
    let class = root.get("_class_name").and_then(Value::as_str);
    marked(Some(&root))
        || marked(root.get("quantization_config"))
        || class == Some("Ideogram46Transformer2DModel")
}

/// Wraps the offer of an Ideogram FP8 folder in [`RowScaled`].
fn row_scaled(dir: &Path, inner: Box<dyn Offer>) -> Result<Box<dyn Offer>> {
    if !row_scaled_dir(dir) {
        return Ok(inner);
    }
    let shards = Shards::open(dir)?;
    let mut rows = HashMap::new();
    for slice in shards.slices() {
        let Some(stem) = slice.name.strip_suffix(".weight") else {
            continue;
        };
        let scale = format!("{stem}.weight_scale");
        if let &[r, c] = slice.shape.as_slice()
            && shards.dtype(&slice.name) == Some("F8_E4M3")
            && shards.dtype(&scale) == Some("F32")
            && shards.shape(&scale) == Some(&[r][..])
            && shards.dtype(&format!("{scale}_inv")).is_none()
        {
            rows.insert(slice.name, [r, c]);
        }
    }
    if rows.is_empty() {
        return Ok(inner);
    }
    Ok(Box::new(RowScaled {
        inner,
        shards,
        rows,
    }))
}

/// Ideogram FP8: E4M3 codes, one F32 scale per row.
struct RowScaled {
    inner: Box<dyn Offer>,
    shards: Shards,
    /// `[rows, cols]` of each row-scaled weight.
    rows: HashMap<String, [usize; 2]>,
}

impl RowScaled {
    /// Rows `range` of row-scaled `name`, each value through `put`.
    fn read<T: Copy + Default + Send>(
        &self,
        name: &str,
        range: Option<(usize, usize)>,
        put: impl Fn(Bf16) -> T + Sync,
    ) -> Option<CpResult<Vec<T>>> {
        let &[rows, cols] = self.rows.get(name)?;
        let (first, count) = range.unwrap_or((0, rows));
        if first.checked_add(count).is_none_or(|end| end > rows) {
            let end = first.saturating_add(count);
            let past = format!("{name}: rows {first}..{end} past {rows}");
            return Some(Err(CpError::Format(past)));
        }
        if count * cols == 0 {
            return Some(Ok(Vec::new()));
        }
        let (from, len) = ((first * cols) as u64, Some((count * cols) as u64));
        let read = |codes: Vec<u8>, scales: Vec<f32>| {
            let Some(used) = scales.get(first..first + count) else {
                let short = format!("{name}_scale: {} of {rows} row scales", scales.len());
                return Err(CpError::Format(short));
            };
            if used.iter().any(|&s| !f32::from(Bf16::from(s)).is_finite()) {
                let bad = format!("{name}_scale: non-finite FP8 row scale");
                return Err(CpError::Format(bad));
            }
            let cores = std::thread::available_parallelism()
                .map_err(|e| CpError::Format(format!("cannot count CPU cores: {e}")))?;
            let mut out = vec![T::default(); count * cols];
            let per = count.div_ceil(cores.get()) * cols;
            std::thread::scope(|s| {
                for (part, (dst, src)) in out.chunks_mut(per).zip(codes.chunks(per)).enumerate() {
                    let (put, scales) = (&put, &scales[first + part * per / cols..]);
                    s.spawn(move || {
                        let rows = dst.chunks_mut(cols).zip(src.chunks(cols)).zip(scales);
                        for ((dst, src), &scale) in rows {
                            // As the reference: scale, then value, to BF16.
                            let scale = f32::from(Bf16::from(scale));
                            for (d, &c) in dst.iter_mut().zip(src) {
                                *d = put(Bf16::from(f32::from(E4M3(c)) * scale));
                            }
                        }
                    });
                }
            });
            Ok(out)
        };
        let codes: CpResult<Vec<u8>> = self.shards.bytes_at(name, from, len);
        let scales = self.shards.floats(&format!("{name}_scale"));
        Some(codes.and_then(|codes| scales.and_then(|scales| read(codes, scales))))
    }

    fn bf16(&self, name: &str, rows: Option<(usize, usize)>) -> Option<CpResult<Vec<u8>>> {
        let words = self.read(name, rows, |v| v.0.to_le_bytes())?;
        Some(words.map(|w| w.concat()))
    }
}

impl Offer for RowScaled {
    fn slices(&self) -> Vec<Slice> {
        self.inner.slices()
    }

    fn floats(&self, name: &str) -> CpResult<Vec<f32>> {
        (self.read(name, None, f32::from)).unwrap_or_else(|| self.inner.floats(name))
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> CpResult<Vec<f32>> {
        let read = self.read(name, Some(rows), f32::from);
        read.unwrap_or_else(|| self.inner.float_rows(name, rows))
    }

    fn packed(&self, name: &str) -> CpResult<Vec<u8>> {
        (self.bf16(name, None)).unwrap_or_else(|| self.inner.packed(name))
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> CpResult<Vec<u8>> {
        let read = self.bf16(name, Some(rows));
        read.unwrap_or_else(|| self.inner.packed_rows(name, rows))
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> CpResult<Vec<u8>> {
        let read = self.bf16(name, Some(rows));
        read.unwrap_or_else(|| self.inner.packed_share(name, rows))
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> CpResult<Vec<u8>> {
        match (self.rows.contains_key(name), axis) {
            (true, 0) => self.packed_share(name, range),
            (true, _) => self.packed(name),
            (false, _) => self.inner.packed_axis(name, axis, range),
        }
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> CpResult<Vec<u8>> {
        let Some(&[_, cols]) = self.rows.get(name) else {
            return self.inner.packed_axes(name, axis0, inner);
        };
        if inner.0 == 1 && inner.1.checked_add(inner.2).is_none_or(|end| end > cols) {
            let end = inner.1.saturating_add(inner.2);
            let past = format!("{name}: axis 1 {}..{end} past {cols}", inner.1);
            return Err(CpError::Format(past));
        }
        self.packed(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.inner.filed(name)
    }

    tessera_checkpoint::forward_offer!(self.inner, name => name;
        mixed_widths, is_decoded_float, i64s, origin, notes, max_readers);

    fn raw_span(&self, name: &str) -> CpResult<Option<tessera_checkpoint::RawSpan>> {
        self.inner.raw_span(name)
    }
}
