//! Ideogram 4.6 transformer loader with QKV fusion and permutation.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::arch::Spot;
use tessera_bundle_core::names::repo;
use tessera_bundle_core::repack::{self, Repack};
use tessera_bundle_core::{Overrides, Weights, streamed};
use tessera_checkpoint::{Error as CpError, Offer, Shards, Slice, Stored};
use tessera_engine::Bf16;
use tessera_engine::form::named;
use tessera_engine::ideogram46::{
    Config, MAX_ADALN_STEPS, adaln_program, cond_program, step_program,
};
use tessera_engine::mxfp8_rs::{Mxfp8Rs, Mxfp8TileRs, assemble, assemble_tiled};
use tessera_engine::{Filed, Graph, PathSeg, Pins};
use tessera_overlay::{OverlayOffer, OverlaySpec};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type CpResult<T> = std::result::Result<T, CpError>;

tessera_bundle_core::arch!(
    "ideogram46",
    [Spot::Class("Ideogram46Transformer2DModel")],
    rules: include_str!("../../names/ideogram46.json"),
);

const TAP_TARGETS: [&str; 2] = ["llm_cond_norm.weight", "llm_cond_proj.weight"];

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

/// Body matmul weights that may stay FP8 codes.
const NATIVE_FP8: [&str; 5] = [
    ".attention.qkv.weight",
    ".attention.o.weight",
    ".feed_forward.w1.weight",
    ".feed_forward.w2.weight",
    ".feed_forward.w3.weight",
];

/// Raw Ideogram FP8 codes with one F32 scale per row.
pub(super) struct RowFp8 {
    shards: Shards,
    tiled: bool,
}

impl RowFp8 {
    /// Reads `dir`, a folder of safetensors shards.
    pub(super) fn open(dir: &Path) -> Result<Self> {
        Ok(Self {
            shards: Shards::open(dir)?,
            tiled: false,
        })
    }

    /// The row width of `name` when it holds per-row FP8.
    fn cols(&self, name: &str) -> Option<usize> {
        let scale = format!("{}.weight_scale", name.strip_suffix(".weight")?);
        let &[rows, cols] = self.shards.shape(name)? else {
            return None;
        };
        let fp8 = self.shards.dtype(name)? == "F8_E4M3" && self.shards.dtype(&scale)? == "F32";
        (fp8 && self.shards.shape(&scale)? == [rows] && cols.is_multiple_of(256)).then_some(cols)
    }

    /// Whether every body matmul weight is per-row FP8.
    fn covers(&self) -> bool {
        let body = |n: &str| NATIVE_FP8.iter().any(|b| n.ends_with(b));
        let names: Vec<_> = self.shards.slices().into_iter().map(|s| s.name).collect();
        names.iter().any(|n| body(n))
            && names
                .iter()
                .filter(|n| body(n))
                .all(|n| self.cols(n).is_some())
    }

    /// Native FP8 codes with BF16-rounded row scales.
    pub(super) fn bytes(&self, name: &str) -> CpResult<Vec<u8>> {
        let cols = self
            .cols(name)
            .ok_or_else(|| CpError::Missing(name.into()))?;
        let scale = name.replace(".weight", ".weight_scale");
        let codes = self.shards.bytes_at(name, 0, None)?;
        let scales: Vec<f32> = (self.shards.floats(&scale)?.into_iter())
            .map(|s| f32::from(Bf16::from(s)))
            .collect();
        Ok(if self.tiled {
            assemble_tiled(cols, &codes, &scales)
        } else {
            assemble(cols, &codes, &scales)
        })
    }
}

/// Adapts split attention weights to fused `qkv`/`o` and permutes cond.
struct IdeogramOffer {
    inner: Box<dyn Offer>,
    slices: Vec<Slice>,
    fused_qkv: HashMap<String, [String; 3]>,
    alias_o: HashMap<String, String>,
    num_taps: usize,
    /// Body weights kept as row-scaled FP8.
    native: Option<(RowFp8, Vec<String>)>,
}

impl IdeogramOffer {
    /// Wraps `inner` and permutes `llm_cond_*` tap axes.
    fn new(
        inner: Box<dyn Offer>,
        num_taps: usize,
        features: usize,
        rows: Option<RowFp8>,
    ) -> Result<Self> {
        let raw = inner.slices();
        let by_name: HashMap<String, Slice> =
            raw.iter().map(|s| (s.name.clone(), s.clone())).collect();
        for name in TAP_TARGETS {
            let shape = by_name.get(name).map(|s| s.shape.as_slice());
            if shape.and_then(<[usize]>::last) != Some(&features) {
                return Err(format!("{name} has shape {shape:?}, not ending in {features}").into());
            }
        }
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
        let native = rows.map(|rows| {
            let mut names = Vec::new();
            for s in &mut slices {
                if NATIVE_FP8.iter().any(|b| s.name.ends_with(b)) && rows.cols(&s.name).is_some() {
                    s.stored = if rows.tiled {
                        Stored::Form(&Mxfp8TileRs)
                    } else {
                        Stored::Form(&Mxfp8Rs)
                    };
                    names.push(s.name.clone());
                }
            }
            (rows, names)
        });
        Ok(Self {
            inner,
            slices,
            fused_qkv,
            alias_o,
            num_taps,
            native,
        })
    }

    fn is_native(&self, name: &str) -> bool {
        (self.native.as_ref()).is_some_and(|(_, names)| names.iter().any(|n| n == name))
    }

    /// Whole row-scaled bytes for native FP8 weights.
    fn native_bytes(&self, name: &str, rows: Option<(usize, usize)>) -> Option<CpResult<Vec<u8>>> {
        let (src, _) = self.native.as_ref().filter(|_| self.is_native(name))?;
        let whole = self.slice_of(name).ok()?.shape.first().map(|&n| (0, n));
        Some(match rows {
            Some(r) if Some(r) != whole => {
                Err(CpError::Format(format!("{name}: FP8 rows read whole")))
            }
            _ => src.bytes(name),
        })
    }

    fn permute_target(&self, name: &str) -> bool {
        self.num_taps > 1 && TAP_TARGETS.contains(&name)
    }

    fn slice_of(&self, name: &str) -> CpResult<&Slice> {
        let found = self.slices.iter().find(|s| s.name == name);
        found.ok_or_else(|| CpError::Missing(name.into()))
    }

    fn stored_of(&self, name: &str) -> Option<Stored> {
        self.slices
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.stored)
    }

    /// Rows per fused part. Packed reads need plain storage.
    fn fused_part(&self, name: &str, parts: &[String; 3], packed: bool) -> CpResult<usize> {
        let fused = self.slice_of(name)?;
        let plain = elem_width(fused.stored).is_some()
            && parts
                .iter()
                .all(|p| self.stored_of(p) == Some(fused.stored));
        if packed && !plain {
            let form = fused.stored.name();
            return Err(CpError::DType(format!("{name}: cannot fuse {form} bytes")));
        }
        Ok(fused.shape[0] / 3)
    }

    /// The tap target's row width. A vector reads only whole.
    fn tap_cols(&self, name: &str, rows: Option<(usize, usize)>) -> CpResult<usize> {
        let shape = &self.slice_of(name)?.shape;
        if let ([len], Some(range)) = (shape.as_slice(), rows)
            && range != (0, *len)
        {
            return Err(CpError::Format(format!("{name}: cannot permute a part")));
        }
        shape
            .last()
            .copied()
            .ok_or_else(|| CpError::Format(format!("{name}: scalar tap target")))
    }

    /// Rows of fused `name`, read part by part with `read`.
    fn fused_rows<T>(
        &self,
        name: &str,
        parts: &[String; 3],
        (first, count): (usize, usize),
        packed: bool,
        read: impl Fn(&str, (usize, usize)) -> CpResult<Vec<T>>,
    ) -> CpResult<Vec<T>> {
        let part = self.fused_part(name, parts, packed)?;
        let end = first + count;
        let mut out = Vec::new();
        for (i, p) in parts.iter().enumerate() {
            let p_lo = i * part;
            let (lo, hi) = (first.max(p_lo), end.min(p_lo + part));
            if lo < hi {
                out.extend(read(p, (lo - p_lo, hi - lo))?);
            }
        }
        Ok(out)
    }

    fn permuted<T: Copy + Default + Send + Sync>(
        &self,
        name: &str,
        vals: Vec<T>,
        rows: Option<(usize, usize)>,
    ) -> CpResult<Vec<T>> {
        if !self.permute_target(name) {
            return Ok(vals);
        }
        let cols = self.tap_cols(name, rows)?;
        permute_cols(&vals, cols, self.num_taps)
            .map_err(|e| CpError::Format(format!("{name}: {e}")))
    }

    fn permuted_bytes(
        &self,
        name: &str,
        raw: Vec<u8>,
        rows: Option<(usize, usize)>,
    ) -> CpResult<Vec<u8>> {
        if !self.permute_target(name) {
            return Ok(raw);
        }
        let cols = self.tap_cols(name, rows)?;
        let width = self.stored_of(name).and_then(elem_width).ok_or_else(|| {
            CpError::Format(format!("{name}: unsupported stored form for tap permute"))
        })?;
        permute_bytes(&raw, cols, self.num_taps, width)
            .map_err(|e| CpError::Format(format!("{name}: {e}")))
    }
}

/// Permutes rows from `(h_dim, taps)` to `(taps, h_dim)` into `dst`.
fn permute_cols_into<T: Copy + Send + Sync>(
    src: &[T],
    dst: &mut [T],
    cols: usize,
    taps: usize,
) -> std::result::Result<(), String> {
    if taps == 0
        || cols == 0
        || !cols.is_multiple_of(taps)
        || src.len() != dst.len()
        || !src.len().is_multiple_of(cols)
    {
        let n = src.len();
        return Err(format!(
            "cannot permute {n} values in rows of {cols} over {taps} taps"
        ));
    }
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
        return Ok(());
    }
    let chunk_rows = rows.div_ceil(threads);
    let chunk_elems = chunk_rows * cols;
    std::thread::scope(|scope| {
        for (s, d) in src.chunks(chunk_elems).zip(dst.chunks_mut(chunk_elems)) {
            scope.spawn(move || permute_rows(s, d));
        }
    });
    Ok(())
}

/// Permutes rows from `(h_dim, taps)` to `(taps, h_dim)`.
pub(super) fn permute_cols<T: Copy + Default + Send + Sync>(
    src: &[T],
    cols: usize,
    taps: usize,
) -> std::result::Result<Vec<T>, String> {
    let mut dst = vec![T::default(); src.len()];
    permute_cols_into(src, &mut dst, cols, taps)?;
    Ok(dst)
}

pub(super) fn permute_bytes(
    raw: &[u8],
    cols: usize,
    taps: usize,
    elem_bytes: usize,
) -> std::result::Result<Vec<u8>, String> {
    let mut dst = vec![0u8; raw.len()];
    if !raw.len().is_multiple_of(elem_bytes) {
        return Err(format!(
            "{} bytes hold no whole {elem_bytes}-byte values",
            raw.len()
        ));
    }
    match elem_bytes {
        2 => permute_cols_into(
            raw.as_chunks::<2>().0,
            dst.as_chunks_mut::<2>().0,
            cols,
            taps,
        )?,
        4 => permute_cols_into(
            raw.as_chunks::<4>().0,
            dst.as_chunks_mut::<4>().0,
            cols,
            taps,
        )?,
        _ => return Err(format!("cannot permute {elem_bytes}-byte values")),
    }
    Ok(dst)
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
        self.permuted(name, vals, None)
    }

    fn float_rows(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<f32>, CpError> {
        if let Some(parts) = self.fused_qkv.get(name) {
            return self.fused_rows(name, parts, rows, false, |p, r| self.inner.float_rows(p, r));
        }
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.float_rows(src, rows);
        }
        let vals = self.inner.float_rows(name, rows)?;
        self.permuted(name, vals, Some(rows))
    }

    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, CpError> {
        if let Some(bytes) = self.native_bytes(name, None) {
            return bytes;
        }
        if let Some(parts @ [q, k, v]) = self.fused_qkv.get(name) {
            self.fused_part(name, parts, true)?;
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
        self.permuted_bytes(name, raw, None)
    }

    fn i64s(&self, name: &str) -> std::result::Result<Vec<i64>, CpError> {
        self.inner.i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if self.is_native(name) || self.fused_qkv.contains_key(name) || self.permute_target(name) {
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
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        if let Some(bytes) = self.native_bytes(name, Some(rows)) {
            return bytes;
        }
        if let Some(parts) = self.fused_qkv.get(name) {
            return self.fused_rows(name, parts, rows, true, |p, r| self.inner.packed_rows(p, r));
        }
        if let Some(src) = self.alias_o.get(name) {
            return self.inner.packed_rows(src, rows);
        }
        let raw = self.inner.packed_rows(name, rows)?;
        self.permuted_bytes(name, raw, Some(rows))
    }

    fn packed_share(
        &self,
        name: &str,
        rows: (usize, usize),
    ) -> std::result::Result<Vec<u8>, CpError> {
        if let Some(bytes) = self.native_bytes(name, Some(rows)) {
            return bytes;
        }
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
        if self.is_native(name) {
            return Err(CpError::Format(format!("{name}: FP8 rows read whole")));
        }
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
        if self.is_native(name) {
            return Err(CpError::Format(format!("{name}: FP8 rows read whole")));
        }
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

/// The block matmuls that may store NVFP4.
const BODY: [&str; 5] = ["qkv", "o", "w1", "w2", "w3"];

/// Weight forms for the body matmuls of each stage.
#[derive(Clone)]
struct Picker {
    base: Option<Repack>,
    /// Block matmuls in `mxfp8_tile`, for the warp-specialized GEMM.
    tile: Option<Repack>,
    /// NVFP4, its MXFP8 edge layers, and the fields kept MXFP8.
    fp4: Option<(Repack, u64, Vec<&'static str>)>,
    layers: u64,
}

impl Picker {
    fn at(&self, path: &[PathSeg]) -> Option<Repack> {
        let Some(PathSeg::Field(field)) = path.last() else {
            return None;
        };
        if !BODY.contains(&field.as_str()) && field != "llm_cond_proj" {
            return None;
        }
        let Some((fp4, edge, kept)) = &self.fp4 else {
            let block = field != "llm_cond_proj";
            return self.tile.filter(|_| block).or(self.base);
        };
        let layer = path.iter().find_map(|s| match s {
            PathSeg::Index(i) => Some(u64::from(*i)),
            PathSeg::Field(_) => None,
        });
        match layer {
            Some(i) if i >= *edge && i + edge < self.layers && !kept.contains(&field.as_str()) => {
                Some(*fp4)
            }
            _ => self.base,
        }
    }
}

fn mxfp8() -> Result<Option<Repack>> {
    Ok(Some(
        Repack::mxfp8().ok_or("mxfp8 weight form unavailable")?,
    ))
}

/// Parses `nvfp4[:edge=N][:mx=w2+o]` and the plain forms.
fn pick_repack(form: Option<&str>, layers: u64) -> Result<Picker> {
    let plain = |base| Picker {
        base,
        tile: None,
        fp4: None,
        layers,
    };
    let text = match form {
        None | Some("mxfp8" | "fp8" | "fp8_tile") => return Ok(plain(mxfp8()?)),
        Some("mxfp8_tile") => {
            let tile = Repack {
                form: named("mxfp8_tile").ok_or("mxfp8_tile weight form unavailable")?,
                align: [16, 256],
                min_cols: 256,
            };
            return Ok(Picker {
                tile: Some(tile),
                ..plain(mxfp8()?)
            });
        }
        Some("bf16") => return Ok(plain(None)),
        Some("mxint8") => {
            let r = Repack::body("mxint8").ok_or("mxint8 weight form unavailable")?;
            return Ok(plain(Some(r)));
        }
        Some("int4_g32") => {
            let r = Repack::int4_g32().ok_or("int4_g32 weight form unavailable")?;
            return Ok(plain(Some(r)));
        }
        Some(text) => text,
    };
    let mut parts = text.split(':');
    if parts.next() != Some("nvfp4") {
        return Err(format!("unsupported transformer dtype `{text}`").into());
    }
    let fp4 = Repack {
        form: named("nvfp4_mma").ok_or("nvfp4_mma weight form unavailable")?,
        align: [16, 256],
        min_cols: 256,
    };
    // The first and last blocks keep MXFP8 unless `edge=0`.
    let (mut edge, mut kept): (u64, Vec<&'static str>) = (1, Vec::new());
    for part in parts {
        match part.split_once('=') {
            Some(("edge", n)) => edge = n.parse().map_err(|e| format!("`{part}`: {e}"))?,
            Some(("mx", fields)) => {
                for f in fields.split('+') {
                    let at = BODY.iter().find(|b| **b == f);
                    kept.push(at.ok_or_else(|| format!("`{f}` is not one of {BODY:?}"))?);
                }
            }
            _ => return Err(format!("unknown nvfp4 option `{part}` in `{text}`").into()),
        }
    }
    Ok(Picker {
        base: mxfp8()?,
        tile: None,
        fp4: Some((fp4, edge, kept)),
        layers,
    })
}

fn build_stage(
    graph: Graph,
    offer: Box<dyn Offer>,
    layers: u64,
    rules: Vec<(String, String)>,
    target: Option<Picker>,
) -> Result<Stage> {
    let Some(picker) = target.filter(|p| p.base.is_some() || p.fp4.is_some()) else {
        let (graph, weights, pins) = streamed(graph, offer, layers, rules)?;
        return Ok(Stage {
            graph,
            weights,
            pins,
        });
    };
    let pins = repack::pins(&graph, offer.as_ref(), layers, &[&rules], |path, _| {
        picker.at(path)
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

/// Checkpoint suffixes of DiT matmuls, and their step graph fields.
const DIT_BODY: [(&str, &str); 9] = [
    (".qkv.weight", "qkv"),
    (".o.weight", "o"),
    (".to_q.weight", "qkv"),
    (".to_k.weight", "qkv"),
    (".to_v.weight", "qkv"),
    (".to_out.0.weight", "o"),
    (".w1.weight", "w1"),
    (".w2.weight", "w2"),
    (".w3.weight", "w3"),
];

/// The block index of checkpoint weight `name`.
fn layer_of(name: &str) -> Option<u32> {
    name.strip_prefix("layers.")?
        .split('.')
        .next()?
        .parse()
        .ok()
}

/// The graph path that `Picker` reads for DiT matmul `name`.
fn body_path(name: &str) -> Option<Vec<PathSeg>> {
    if name == "llm_cond_proj.weight" {
        return Some(vec![PathSeg::Field("llm_cond_proj".into())]);
    }
    let (_, field) = DIT_BODY.iter().find(|(b, _)| name.ends_with(b))?;
    let mut path = vec![PathSeg::Field("layers".into())];
    path.extend(layer_of(name).map(PathSeg::Index));
    path.push(PathSeg::Field((*field).into()));
    Some(path)
}

/// Resident bytes of transformer, text encoder and VAE weights.
pub fn stage_bytes(dir: &Path, dit: &str, te: &str) -> Result<[u64; 3]> {
    let size = |form: &str| -> Result<f64> {
        let name = match form {
            "fp8" => "mxfp8_rs",
            "fp8_tile" => "mxfp8_tile_rs",
            _ => form,
        };
        let load = named(name).ok_or(format!("no weight form `{form}`"))?;
        Ok(load.element_bytes())
    };
    let te_b = size(te)?;
    let dit_slices = tessera_bundle_core::offer(&dir.join("transformer"), None)?.slices();
    let layers = dit_slices.iter().filter_map(|s| layer_of(&s.name)).max();
    // The load's picker: edge blocks, `mx=` fields and `llm_cond_proj`.
    let picker = pick_repack(Some(dit), layers.map_or(0, |l| u64::from(l) + 1))?;
    // Native FP8 keeps body codes and a BF16 text projection.
    let native = matches!(dit, "fp8" | "fp8_tile")
        .then(|| size(dit))
        .transpose()?;
    let mut stages = [0; 3];
    let mut total = 0.0;
    for s in &dit_slices {
        let per = match (body_path(&s.name), native) {
            (Some(_), Some(_)) if s.name == "llm_cond_proj.weight" => 2.0,
            (Some(_), Some(rs)) => rs,
            (Some(path), None) => picker.at(&path).map_or(2.0, |r| r.form.element_bytes()),
            (None, _) => 2.0,
        };
        total += per * s.shape.iter().product::<usize>() as f64;
    }
    stages[0] = total as u64;
    for (stage, sub) in stages[1..].iter_mut().zip(["text_encoder", "vae"]) {
        let mut total = 0.0;
        for s in tessera_bundle_core::offer(&dir.join(sub), None)?.slices() {
            let per = match sub {
                "text_encoder" if s.name.starts_with("visual.") => 0.0,
                "text_encoder" if s.name.contains(".layers.") => te_b,
                _ => 2.0,
            };
            total += per * s.shape.iter().product::<usize>() as f64;
        }
        *stage = total as u64;
    }
    Ok(stages)
}

/// Whether `dir/transformer` holds every body matmul as per-row FP8.
pub fn fp8_rows(dir: &Path) -> Result<bool> {
    Ok(RowFp8::open(&dir.join("transformer"))?.covers())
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
    const TEXT_FILE: &str = "text_encoder/config.json";
    let text_hidden: u64 = overrides.read(TEXT_FILE, Some(&dir.join(TEXT_FILE)), |k| {
        k.need(&["text_config.hidden_size", "hidden_size"])
    })?;
    let features = config.llm_features_dim;
    if text_hidden == 0 || !features.is_multiple_of(text_hidden) {
        let msg = format!("llm_features_dim {features} is not a multiple of {text_hidden}");
        return Err(msg.into());
    }
    let taps = (features / text_hidden) as usize;
    let base = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let with_lora: Box<dyn Offer> = if loras.is_empty() {
        base
    } else {
        Box::new(OverlayOffer::open(base, loras)?)
    };
    // `fp8` keeps FP8 body codes, the text projection in BF16.
    let native = matches!(weight_dtype, Some("fp8" | "fp8_tile")) && loras.is_empty();
    let mut rows = native
        .then(|| RowFp8::open(&dir.join("transformer")))
        .transpose()?;
    if let Some(rows) = &mut rows {
        rows.tiled = weight_dtype == Some("fp8_tile");
    }
    let adapted: Arc<dyn Offer> = Arc::new(IdeogramOffer::new(
        with_lora,
        taps,
        features as usize,
        rows,
    )?);
    let rules = repo("ideogram46").unwrap_or_default();
    let target = Some(pick_repack(weight_dtype, config.layers)?);

    let cond_graph = cond_program(&config, max_text, max_ref);
    let adaln_graph = adaln_program(&config, MAX_ADALN_STEPS);
    let step_graph = step_program(&config);
    let cond = build_stage(
        cond_graph,
        Box::new(ArcOffer(Arc::clone(&adapted))),
        0,
        rules.clone(),
        target.clone().filter(|_| !native),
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
