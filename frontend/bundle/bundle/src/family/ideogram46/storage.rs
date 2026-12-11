//! Resolve formats once and size the pinned graphs.

use super::{Result, RowFp8, Transformer, build_transformer};
use crate::Overrides;
use crate::family::qwen3_vl::{TextTaps, text_taps};
use std::collections::BTreeMap;
use std::path::Path;
use tessera_engine::{Graph, Pins};
use tessera_overlay::OverlaySpec;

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
    pub nf4: bool,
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
        let nf4 = rows.has_nf4();
        let native = explicit || (requested == "auto" && layout != Layout::Portable && !active);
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
            nf4,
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

/// Graphs and their checkpoint streams, reusable after offload.
pub struct WeightPlan {
    pub dit: Transformer,
    pub text: TextTaps,
    pub dit_dtype: String,
    pub text_dtype: String,
    pub stages: [u64; 3],
    nf4: bool,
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
        let format = Format::resolve(dir, dit_dtype, layout, loras)?;
        let dit_dtype = format.dtype.to_owned();
        let nf4 = format.nf4;
        let dit = build_transformer(dir, sizes, format, overrides, loras)?;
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
        let mut stages = [0, weight_bytes(&text.graph, &text.pins)?, 0];
        for stage in [&dit.cond, &dit.adaln, &dit.step] {
            stages[0] += weight_bytes(&stage.graph, &stage.pins)?;
        }
        for slice in tessera_bundle_core::offer(&dir.join("vae"), None)?.slices() {
            stages[2] += 2 * slice.elements() as u64;
        }
        Ok(Self {
            dit,
            text,
            dit_dtype,
            text_dtype: text_dtype.into(),
            stages,
            nf4,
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
        let source = if self.nf4 { "NF4 via BF16, " } else { "" };
        format!(
            "Ideogram weights: {source}DiT {} step {:?}, conditioning {:?}, AdaLN {:?}, text {} {:?}, VAE bf16, stage bytes {:?}",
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
