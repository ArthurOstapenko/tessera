//! Ideogram 4.6 transformer loader with QKV fusion and permutation.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::arch::Spot;
use tessera_bundle_core::names::repo;
use tessera_bundle_core::repack::{self, Repack};
use tessera_bundle_core::{Overrides, Weights, streamed};
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::ideogram46::{
    Config, MAX_ADALN_STEPS, adaln_program, cond_program, step_program,
};
use tessera_engine::{Filed, Graph, PathSeg, Pins};
use tessera_overlay::{OverlayOffer, OverlaySpec};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

tessera_bundle_core::arch!(
    "ideogram46",
    [Spot::Class("Ideogram46Transformer2DModel")],
    rules: include_str!("../../names/ideogram46.json"),
);

const NUM_LLM_TAPS: usize = 13;

/// Shared offer handle for conditioning and step weight streams.
struct ArcOffer(Arc<dyn Offer>);

impl Offer for ArcOffer {
    fn slices(&self) -> Vec<Slice> {
        self.0.slices()
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.0.mixed_widths(name)
    }
    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, CpError> {
        self.0.floats(name)
    }
    fn float_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<f32>, CpError> {
        self.0.float_rows(name, rows)
    }
    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, CpError> {
        self.0.packed(name)
    }
    fn i64s(&self, name: &str) -> std::result::Result<Vec<i64>, CpError> {
        self.0.i64s(name)
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.0.filed(name)
    }
    fn packed_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        self.0.packed_rows(name, rows)
    }
    fn packed_share(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        self.0.packed_share(name, rows)
    }
    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        self.0.packed_axis(name, axis, range)
    }
    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        self.0.packed_axes(name, axis0, inner)
    }
    fn origin(&self) -> Option<String> {
        self.0.origin()
    }
    fn notes(&self) -> Vec<String> {
        self.0.notes()
    }
    fn max_readers(&self) -> usize {
        self.0.max_readers()
    }
}

/// Adapts split attention weights to fused `qkv`/`o` and permutes cond.
struct IdeogramOffer {
    inner: Box<dyn Offer>,
    slices: Vec<Slice>,
    fused_qkv: HashMap<String, [String; 3]>,
    alias_o: HashMap<String, String>,
    num_taps: usize,
}

impl IdeogramOffer {
    /// Wraps `inner` and permutes `llm_cond_*` tap axes.
    fn new(inner: Box<dyn Offer>, num_taps: usize) -> Self {
        let raw = inner.slices();
        let by_name: HashMap<String, Slice> =
            raw.iter().map(|s| (s.name.clone(), s.clone())).collect();
        let mut fused_qkv = HashMap::new();
        let mut alias_o = HashMap::new();
        let mut extra = Vec::new();
        for s in &raw {
            let Some(prefix) = s.name.strip_suffix(".attention.to_q.weight") else {
                continue;
            };
            let qkv_name = format!("{prefix}.attention.qkv.weight");
            if by_name.contains_key(&qkv_name) {
                continue;
            }
            let k_name = format!("{prefix}.attention.to_k.weight");
            let v_name = format!("{prefix}.attention.to_v.weight");
            if let (Some(ks), Some(vs)) = (by_name.get(&k_name), by_name.get(&v_name))
                && s.shape.len() == 2
                && ks.shape == s.shape
                && vs.shape == s.shape
            {
                let shape = vec![s.shape[0] * 3, s.shape[1]];
                extra.push(Slice {
                    name: qkv_name.clone(),
                    shape,
                    stored: s.stored,
                });
                fused_qkv.insert(qkv_name, [s.name.clone(), k_name, v_name]);
            }
            let o_src = format!("{prefix}.attention.to_out.0.weight");
            let o_dst = format!("{prefix}.attention.o.weight");
            if !by_name.contains_key(&o_dst)
                && let Some(os) = by_name.get(&o_src)
            {
                extra.push(Slice {
                    name: o_dst.clone(),
                    shape: os.shape.clone(),
                    stored: os.stored,
                });
                alias_o.insert(o_dst, o_src);
            }
        }
        let mut slices = raw;
        slices.extend(extra);
        Self {
            inner,
            slices,
            fused_qkv,
            alias_o,
            num_taps,
        }
    }

    fn permute_target(&self, name: &str) -> bool {
        self.num_taps > 1 && matches!(name, "llm_cond_norm.weight" | "llm_cond_proj.weight")
    }

    fn shape_of(&self, name: &str) -> Option<&[usize]> {
        self.slices
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.shape.as_slice())
    }

    fn stored_of(&self, name: &str) -> Option<Stored> {
        self.slices
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.stored)
    }
}

/// Permutes rows from `(h_dim, taps)` to `(taps, h_dim)` into `dst`.
fn permute_cols_into<T: Copy + Send + Sync>(src: &[T], dst: &mut [T], cols: usize, taps: usize) {
    let h_dim = cols / taps;
    let rows = src.len() / cols;
    let permute_rows = |s: &[T], d: &mut [T]| {
        for (s_row, d_row) in s.chunks_exact(cols).zip(d.chunks_exact_mut(cols)) {
            for l in 0..taps {
                let base = l * h_dim;
                for h in 0..h_dim {
                    d_row[base + h] = s_row[h * taps + l];
                }
            }
        }
    };
    let threads = if src.len() >= (1 << 18) && rows >= 8 {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(rows / 4)
            .max(1)
    } else {
        1
    };
    if threads <= 1 {
        permute_rows(src, dst);
        return;
    }
    let chunk_rows = rows.div_ceil(threads);
    let chunk_elems = chunk_rows * cols;
    std::thread::scope(|scope| {
        for (s, d) in src.chunks(chunk_elems).zip(dst.chunks_mut(chunk_elems)) {
            scope.spawn(move || permute_rows(s, d));
        }
    });
}

/// Permutes rows from `(h_dim, taps)` to `(taps, h_dim)`.
fn permute_cols<T: Copy + Default + Send + Sync>(src: &[T], cols: usize, taps: usize) -> Vec<T> {
    if taps <= 1 || !cols.is_multiple_of(taps) {
        return src.to_vec();
    }
    let mut dst = vec![T::default(); src.len()];
    permute_cols_into(src, &mut dst, cols, taps);
    dst
}

fn permute_bytes(raw: &[u8], cols: usize, taps: usize, elem_bytes: usize) -> Vec<u8> {
    if taps <= 1 || !cols.is_multiple_of(taps) {
        return raw.to_vec();
    }
    match elem_bytes {
        2 => {
            let mut dst = vec![0u8; raw.len()];
            permute_cols_into(
                raw.as_chunks::<2>().0,
                dst.as_chunks_mut::<2>().0,
                cols,
                taps,
            );
            dst
        }
        4 => {
            let mut dst = vec![0u8; raw.len()];
            permute_cols_into(
                raw.as_chunks::<4>().0,
                dst.as_chunks_mut::<4>().0,
                cols,
                taps,
            );
            dst
        }
        _ => raw.to_vec(),
    }
}

fn elem_width(stored: Stored) -> Option<usize> {
    match stored {
        s if s == Stored::BF16 || s == Stored::F16 => Some(2),
        s if s == Stored::F32 => Some(4),
        _ => None,
    }
}

impl Offer for IdeogramOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.mixed_widths(src);
        }
        if self.fused_qkv.contains_key(name) || self.permute_target(name) {
            return None;
        }
        self.inner.mixed_widths(name)
    }

    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, CpError> {
        if let Some([q, k, v]) = self.fused_qkv.get(name) {
            let mut out = self.inner.floats(q)?;
            let part = out.len();
            out.reserve_exact(part * 2);
            out.extend_from_slice(&self.inner.floats(k)?);
            out.extend_from_slice(&self.inner.floats(v)?);
            return Ok(out);
        }
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.floats(src);
        }
        let vals = self.inner.floats(name)?;
        if self.permute_target(name)
            && let Some(&cols) = self.shape_of(name).and_then(|s| s.last())
        {
            return Ok(permute_cols(&vals, cols, self.num_taps));
        }
        Ok(vals)
    }

    fn float_rows(
        &self,
        name: &str,
        (first, count): (usize, usize),
    ) -> std::result::Result<Vec<f32>, CpError> {
        if let Some(parts) = self.fused_qkv.get(name) {
            let total = self
                .shape_of(name)
                .and_then(|s| s.first())
                .copied()
                .unwrap_or(0);
            let part = total / 3;
            let end = first + count;
            let mut out = Vec::new();
            for (i, p) in parts.iter().enumerate() {
                let p_lo = i * part;
                let lo = first.max(p_lo);
                let hi = end.min(p_lo + part);
                if lo < hi {
                    out.extend_from_slice(&self.inner.float_rows(p, (lo - p_lo, hi - lo))?);
                }
            }
            return Ok(out);
        }
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.float_rows(src, (first, count));
        }
        let vals = self.inner.float_rows(name, (first, count))?;
        if self.permute_target(name)
            && let Some(&cols) = self.shape_of(name).and_then(|s| s.last())
        {
            return Ok(permute_cols(&vals, cols, self.num_taps));
        }
        Ok(vals)
    }

    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, CpError> {
        if let Some([q, k, v]) = self.fused_qkv.get(name) {
            let mut out = self.inner.packed(q)?;
            let part = out.len();
            out.reserve_exact(part * 2);
            out.extend_from_slice(&self.inner.packed(k)?);
            out.extend_from_slice(&self.inner.packed(v)?);
            return Ok(out);
        }
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.packed(src);
        }
        let raw = self.inner.packed(name)?;
        if self.permute_target(name) {
            let cols = self
                .shape_of(name)
                .and_then(|s| s.last().copied())
                .ok_or_else(|| CpError::Format(format!("{name}: missing shape")))?;
            let width = self.stored_of(name).and_then(elem_width).ok_or_else(|| {
                CpError::Format(format!("{name}: unsupported stored form for tap permute"))
            })?;
            return Ok(permute_bytes(&raw, cols, self.num_taps, width));
        }
        Ok(raw)
    }

    fn i64s(&self, name: &str) -> std::result::Result<Vec<i64>, CpError> {
        self.inner.i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if self.fused_qkv.contains_key(name) || self.permute_target(name) {
            return None;
        }
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.filed(src);
        }
        self.inner.filed(name)
    }

    fn packed_rows(
        &self,
        name: &str,
        (first, count): (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        if let Some(parts) = self.fused_qkv.get(name) {
            let total = self
                .shape_of(name)
                .and_then(|s| s.first())
                .copied()
                .unwrap_or(0);
            let part = total / 3;
            let end = first + count;
            let mut out = Vec::new();
            for (i, p) in parts.iter().enumerate() {
                let p_lo = i * part;
                let lo = first.max(p_lo);
                let hi = end.min(p_lo + part);
                if lo < hi {
                    out.extend_from_slice(&self.inner.packed_rows(p, (lo - p_lo, hi - lo))?);
                }
            }
            return Ok(out);
        }
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.packed_rows(src, (first, count));
        }
        let raw = self.inner.packed_rows(name, (first, count))?;
        if self.permute_target(name) {
            let cols = self
                .shape_of(name)
                .and_then(|s| s.last().copied())
                .ok_or_else(|| CpError::Format(format!("{name}: missing shape")))?;
            let width = self.stored_of(name).and_then(elem_width).ok_or_else(|| {
                CpError::Format(format!("{name}: unsupported stored form for tap permute"))
            })?;
            return Ok(permute_bytes(&raw, cols, self.num_taps, width));
        }
        Ok(raw)
    }

    fn packed_share(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.packed_share(src, rows);
        }
        if !self.fused_qkv.contains_key(name) && !self.permute_target(name) {
            return self.inner.packed_share(name, rows);
        }
        self.packed_rows(name, rows)
    }

    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.packed_axis(src, axis, range);
        }
        if !self.fused_qkv.contains_key(name) && !self.permute_target(name) {
            return self.inner.packed_axis(name, axis, range);
        }
        if axis == 0 {
            return self.packed_rows(name, range);
        }
        Err(CpError::Format(format!(
            "{name}: axis-{axis} sharding unsupported on fused/permuted Ideogram tensor"
        )))
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.packed_axes(src, axis0, inner);
        }
        if !self.fused_qkv.contains_key(name) && !self.permute_target(name) {
            return self.inner.packed_axes(name, axis0, inner);
        }
        Err(CpError::Format(format!(
            "{name}: multi-axis sharding unsupported on fused/permuted Ideogram tensor"
        )))
    }

    fn max_readers(&self) -> usize {
        self.inner.max_readers()
    }
    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }
    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }
}

/// One traced stage (conditioning or denoising step) of the transformer.
pub struct Stage {
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
}

/// Split conditioning, AdaLN, and denoising-step graphs for Ideogram 4.6.
pub struct Transformer {
    pub cond: Stage,
    pub adaln: Stage,
    pub step: Stage,
    pub config: Config,
}

fn pick_repack(form: Option<&str>) -> Result<Option<Repack>> {
    match form {
        None | Some("mxfp8") => Ok(Some(
            Repack::mxfp8().ok_or("mxfp8 weight form unavailable")?,
        )),
        Some("bf16") => Ok(None),
        Some("mxint8") => Ok(Some(
            Repack::body("mxint8").ok_or("mxint8 weight form unavailable")?,
        )),
        Some("int4_g32") => Ok(Some(
            Repack::int4_g32().ok_or("int4_g32 weight form unavailable")?,
        )),
        Some(other) => Err(format!("unsupported transformer dtype `{other}`").into()),
    }
}

fn is_body_matmul(path: &[PathSeg]) -> bool {
    matches!(
        path.last(),
        Some(PathSeg::Field(f))
            if matches!(f.as_str(), "qkv" | "o" | "w1" | "w2" | "w3" | "llm_cond_proj")
    )
}

fn build_stage(
    graph: Graph,
    offer: Box<dyn Offer>,
    layers: u64,
    rules: Vec<(String, String)>,
    target: Option<Repack>,
) -> Result<Stage> {
    let Some(repack_to) = target else {
        let (graph, weights, pins) = streamed(graph, offer, layers, rules)?;
        return Ok(Stage {
            graph,
            weights,
            pins,
        });
    };
    let pins = repack::pins(&graph, offer.as_ref(), layers, &[&rules], |path, _| {
        is_body_matmul(path).then_some(repack_to)
    })?;
    let stream = repack::Streamed {
        graph: graph.clone(),
        offer,
        rules,
        pins: pins.clone(),
    };
    Ok(Stage {
        graph,
        weights: Weights::Streamed(Box::new(stream)),
        pins,
    })
}

/// Loads `dir/transformer` into split conditioning and denoising-step graphs.
pub fn transformer(
    dir: &Path,
    [max_text, max_ref, max_cond, max_img]: [u64; 4],
    weight_dtype: Option<&str>,
    overrides: &Overrides,
    loras: &[OverlaySpec],
) -> Result<Transformer> {
    const FILE: &str = "transformer/config.json";
    let config = overrides.read(FILE, Some(&dir.join(FILE)), |k| {
        Config::read(k, max_cond, max_img)
    })?;
    let base = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let with_lora: Box<dyn Offer> = if loras.is_empty() {
        base
    } else {
        Box::new(OverlayOffer::open(base, loras)?)
    };
    let adapted: Arc<dyn Offer> = Arc::new(IdeogramOffer::new(with_lora, NUM_LLM_TAPS));
    let rules = repo("ideogram46").unwrap_or_default();
    let target = pick_repack(weight_dtype)?;

    let cond_graph = cond_program(&config, max_text, max_ref);
    let adaln_graph = adaln_program(&config, MAX_ADALN_STEPS);
    let step_graph = step_program(&config);
    let cond = build_stage(
        cond_graph,
        Box::new(ArcOffer(Arc::clone(&adapted))),
        0,
        rules.clone(),
        target,
    )?;
    let adaln = build_stage(
        adaln_graph,
        Box::new(ArcOffer(Arc::clone(&adapted))),
        config.layers,
        rules.clone(),
        None,
    )?;
    let step = build_stage(
        step_graph,
        Box::new(ArcOffer(adapted)),
        config.layers,
        rules,
        target,
    )?;
    Ok(Transformer {
        cond,
        adaln,
        step,
        config,
    })
}
