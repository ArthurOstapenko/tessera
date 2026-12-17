//! Ideogram 4.6 transformer loader with QKV fusion and permutation.

mod storage;
use storage::Format;
pub use storage::{Layout, WeightPlan, stage_bytes};

use std::collections::{HashMap, HashSet};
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
    ADALN_CHUNK_STEPS, Config, adaln_program, cond_program, step_program,
};
use tessera_engine::mxfp8_tile::rows::{Mxfp8Rs, Mxfp8TileRs, assemble, assemble_tiled};
use tessera_engine::storage::Form;
use tessera_engine::{Filed, Graph, PathSeg, Pins};
use tessera_overlay::merge::SliceOp;
use tessera_overlay::{Modules, OverlayOffer, OverlaySpec};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type CpResult<T> = std::result::Result<T, CpError>;

tessera_bundle_core::arch!(
    "ideogram46",
    [Spot::Class("Ideogram46Transformer2DModel")],
    rules: include_str!("../../names/ideogram46.json"),
);

const TAP_TARGETS: [&str; 2] = ["llm_cond_norm.weight", "llm_cond_proj.weight"];

tessera_overlay::key_mapper!(attention_targets);

/// Attention weights in the other layout: split or fused.
fn attention_targets(stem: &str) -> Option<Vec<(String, SliceOp)>> {
    let (layer, tail) = stem.strip_prefix("layers.")?.split_once(".attention.")?;
    let at = |name: &str| format!("layers.{layer}.attention.{name}.weight");
    let part = |k| vec![(at("qkv"), SliceOp::IntoThird(k))];
    Some(match tail {
        "qkv" => (0..3)
            .map(|k| (at(["to_q", "to_k", "to_v"][k]), SliceOp::Third(k)))
            .collect(),
        "to_q" => part(0),
        "to_k" => part(1),
        "to_v" => part(2),
        "o" => vec![(at("to_out.0"), SliceOp::Full)],
        "to_out.0" => vec![(at("o"), SliceOp::Full)],
        _ => return None,
    })
}

/// Shared offer handle for conditioning and step weight streams.
struct ArcOffer(Arc<dyn Offer>);

macro_rules! offer_reader {
    ($name:ident, $result:ty $(,$arg:ident:$ty:ty)*) => {
        fn $name(&self,name:&str,$($arg:$ty),*) -> CpResult<$result> {
            self.0.$name(name,$($arg),*)
        }
    };
}

impl Offer for ArcOffer {
    fn slices(&self) -> Vec<Slice> {
        self.0.slices()
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.0.mixed_widths(name)
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.0.filed(name)
    }
    offer_reader!(floats, Vec<f32>);
    offer_reader!(float_rows, Vec<f32>, rows:(usize,usize));
    offer_reader!(packed, Vec<u8>);
    offer_reader!(i64s, Vec<i64>);
    offer_reader!(packed_rows, Vec<u8>, rows:(usize,usize));
    offer_reader!(packed_share, Vec<u8>, rows:(usize,usize));
    offer_reader!(packed_axis, Vec<u8>, axis:u32, range:(usize,usize));
    offer_reader!(packed_axes, Vec<u8>, axis0:(usize,usize), inner:(u32,usize,usize));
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
struct RowFp8 {
    shards: Shards,
    tiled: bool,
}

impl RowFp8 {
    /// Reads `dir`, a folder of safetensors shards.
    fn open(dir: &Path) -> Result<Self> {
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
        let code_bytes = rows.checked_mul(cols)? as u64;
        let scale_bytes = rows.checked_mul(size_of::<f32>())? as u64;
        (fp8 && rows > 0
            && cols > 0
            && cols.is_multiple_of(256)
            && self.shards.shape(&scale)? == [rows]
            && self.shards.location(name)?.2 == code_bytes
            && self.shards.location(&scale)?.2 == scale_bytes)
            .then_some(cols)
    }

    /// Check all five matrices in each layer, including split QKV.
    fn covers(&self) -> bool {
        let slices = self.shards.slices();
        let layers = slices.iter().filter_map(|s| {
            let (index, _) = s.name.strip_prefix("layers.")?.split_once('.')?;
            index.parse::<usize>().ok()
        });
        let Some(last) = layers.max() else {
            return false;
        };
        (0..=last).all(|i| {
            NATIVE_FP8.iter().all(|suffix| {
                let name = format!("layers.{i}{suffix}");
                if self.shards.shape(&name).is_some() {
                    return self.cols(&name).is_some();
                }
                let split =
                    |field: &str| self.cols(&format!("layers.{i}.attention.{field}.weight"));
                match *suffix {
                    ".attention.qkv.weight" => {
                        ["to_q", "to_k", "to_v"].iter().all(|k| split(k).is_some())
                    }
                    ".attention.o.weight" => split("to_out.0").is_some(),
                    _ => false,
                }
            })
        })
    }

    /// Preserve FP8 codes and round each scale once.
    fn bytes(&self, names: &[&str]) -> CpResult<Vec<u8>> {
        let mut codes = self.shards.bytes_at(names[0], 0, None)?;
        codes.reserve_exact((names.len() - 1) * codes.len());
        let mut scales = Vec::new();
        let cols = self
            .cols(names[0])
            .ok_or_else(|| CpError::Missing(names[0].into()))?;
        for (i, &name) in names.iter().enumerate() {
            if i > 0 {
                codes.extend(self.shards.bytes_at(name, 0, None)?);
            }
            let scale = name.replace(".weight", ".weight_scale");
            for s in self.shards.floats(&scale)? {
                let rounded = f32::from(Bf16::from(s));
                if !rounded.is_finite() {
                    return Err(CpError::Format(format!(
                        "{scale}: non-finite FP8 row scale"
                    )));
                }
                scales.push(rounded);
            }
        }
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
    native: Option<RowFp8>,
    /// Body weights a LoRA changes, with new FP8 codes.
    merged: HashSet<String>,
}

impl IdeogramOffer {
    /// Wraps `inner` and permutes `llm_cond_*` tap axes.
    fn new(
        inner: Box<dyn Offer>,
        num_taps: usize,
        features: usize,
        rows: Option<RowFp8>,
        touched: &HashSet<String>,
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
            if let Some(prefix) = s.name.strip_suffix(".attention.to_out.0.weight") {
                let name = format!("{prefix}.attention.o.weight");
                if by_name.contains_key(&name) {
                    return Err(format!("ambiguous output weights: {name} and {}", s.name).into());
                }
                extra.push(Slice {
                    name: name.clone(),
                    ..s.clone()
                });
                alias_o.insert(name, s.name.clone());
            }
            let Some((prefix, part)) = s.name.rsplit_once(".attention.to_") else {
                continue;
            };
            if !matches!(part, "q.weight" | "k.weight" | "v.weight") {
                continue;
            }
            let qkv_name = format!("{prefix}.attention.qkv.weight");
            if by_name.contains_key(&qkv_name) {
                return Err(
                    format!("ambiguous attention weights: {qkv_name} and {}", s.name).into(),
                );
            }
            if part != "q.weight" {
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
                    stored: if ks.stored == s.stored && vs.stored == s.stored {
                        s.stored
                    } else {
                        Stored::F32
                    },
                });
                fused_qkv.insert(qkv_name, [s.name.clone(), k_name, v_name]);
            }
        }
        let mut slices = raw;
        slices.extend(extra);
        let mut merged = HashSet::new();
        if let Some(src) = &rows {
            for s in &mut slices {
                if !NATIVE_FP8.iter().any(|b| s.name.ends_with(b)) {
                    continue;
                }
                let alias = alias_o.get(&s.name).unwrap_or(&s.name);
                let parts = fused_qkv
                    .get(&s.name)
                    .map_or(std::slice::from_ref(alias), |p| &p[..]);
                if parts.iter().any(|p| touched.contains(p)) {
                    merged.insert(s.name.clone());
                }
                s.stored = if src.tiled {
                    Stored::Form(&Mxfp8TileRs)
                } else {
                    Stored::Form(&Mxfp8Rs)
                };
            }
        }
        Ok(Self {
            inner,
            slices,
            fused_qkv,
            alias_o,
            num_taps,
            native: rows,
            merged,
        })
    }

    fn is_native(&self, name: &str) -> bool {
        self.native.is_some() && NATIVE_FP8.iter().any(|suffix| name.ends_with(suffix))
    }

    /// Whole row-scaled bytes for native FP8 weights.
    fn native_bytes(&self, name: &str, rows: Option<(usize, usize)>) -> Option<CpResult<Vec<u8>>> {
        let src = self.native.as_ref().filter(|_| self.is_native(name))?;
        let whole = self.slice_of(name).ok()?.shape.first().map(|&n| (0, n));
        Some(match rows {
            Some(r) if Some(r) != whole => {
                Err(CpError::Format(format!("{name}: FP8 rows read whole")))
            }
            _ if self.merged.contains(name) => self.requantised(name, src.tiled),
            _ => match self.fused_qkv.get(name) {
                Some(parts) => src.bytes(&parts.each_ref().map(String::as_str)),
                None => src.bytes(&[self.alias_o.get(name).map_or(name, String::as_str)]),
            },
        })
    }

    /// Merged floats as FP8 codes with one scale per row.
    fn requantised(&self, name: &str, tiled: bool) -> CpResult<Vec<u8>> {
        let (shape, w) = (&self.slice_of(name)?.shape, self.floats(name)?);
        Ok(match tiled {
            true => Mxfp8TileRs.pack_shape(shape, &w),
            false => Mxfp8Rs.pack_shape(shape, &w),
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
            "{} bytes are not a multiple of {elem_bytes}",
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
    /// The FP8 matrices a LoRA re-quantised, if any.
    pub note: Option<String>,
    /// Module names that adapter stems resolve to.
    pub modules: Arc<Modules>,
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
            Some(i)
                if i >= *edge
                    && i < self.layers.saturating_sub(*edge)
                    && !kept.contains(&field.as_str()) =>
            {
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
fn pick_repack(form: &str, layers: u64) -> Result<Picker> {
    let plain = |base| Picker {
        base,
        tile: None,
        fp4: None,
        layers,
    };
    let text = match form {
        "mxfp8" => return Ok(plain(mxfp8()?)),
        "mxfp8_tile" => {
            let tile = Repack {
                form: named("mxfp8_tile").ok_or("mxfp8_tile weight form unavailable")?,
                align: [16, 256],
                min_cols: 256,
                sets: false,
            };
            return Ok(Picker {
                tile: Some(tile),
                ..plain(mxfp8()?)
            });
        }
        "bf16" => return Ok(plain(None)),
        "mxint8" => {
            let r = Repack::body("mxint8").ok_or("mxint8 weight form unavailable")?;
            return Ok(plain(Some(r)));
        }
        "int4_g32" => {
            let r = Repack::int4_g32().ok_or("int4_g32 weight form unavailable")?;
            return Ok(plain(Some(r)));
        }
        text => text,
    };
    let mut parts = text.split(':');
    if parts.next() != Some("nvfp4") {
        return Err(format!("unsupported transformer dtype `{text}`").into());
    }
    let fp4 = Repack {
        form: named("nvfp4_mma").ok_or("nvfp4_mma weight form unavailable")?,
        align: [16, 256],
        min_cols: 256,
        sets: false,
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

/// Loads `dir/transformer` into split conditioning and denoising-step graphs.
pub fn transformer(
    dir: &Path,
    sizes: [u64; 4],
    weight_dtype: Option<&str>,
    overrides: &Overrides,
    loras: &[OverlaySpec],
) -> Result<Transformer> {
    let dtype = weight_dtype.unwrap_or("mxfp8");
    let format = Format::resolve(dir, dtype, Layout::explicit(dtype)?, loras)?;
    build_transformer(dir, sizes, format, overrides, loras)
}

fn build_transformer(
    dir: &Path,
    [max_text, max_ref, max_cond, max_img]: [u64; 4],
    format: Format<'_>,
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
    let cond_graph = cond_program(&config, max_text, max_ref);
    let adaln_graph = adaln_program(&config, ADALN_CHUNK_STEPS);
    let step_graph = step_program(&config);
    let modules = Arc::new(storage::modules([&cond_graph, &adaln_graph, &step_graph])?);
    let base = tessera_bundle_core::offer(&dir.join("transformer"), None)?;
    let mut touched = HashSet::new();
    let with_lora: Box<dyn Offer> = if loras.is_empty() {
        base
    } else {
        let merged = OverlayOffer::named(base, loras, Some(&modules))?;
        merged.check_factors()?;
        touched.extend(merged.targets().map(str::to_owned));
        Box::new(merged)
    };
    let target = match format.native {
        Some(_) => None,
        None => Some(pick_repack(format.dtype, config.layers)?),
    };
    let adapted = IdeogramOffer::new(with_lora, taps, features as usize, format.native, &touched)?;
    let merged = adapted.merged.len();
    let note = (merged > 0).then(|| {
        format!("LoRA changes FP8 DiT matrices: {merged} re-quantised with row scales, the rest keep their FP8 codes")
    });
    let adapted: Arc<dyn Offer> = Arc::new(adapted);
    let rules = repo("ideogram46").ok_or("missing Ideogram weight rules")?;
    let cond = build_stage(
        cond_graph,
        Box::new(ArcOffer(Arc::clone(&adapted))),
        0,
        rules.clone(),
        target.clone(),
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
        note,
        modules,
    })
}
