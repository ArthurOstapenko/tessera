//! Composable `quantization_config` tensor-pairing adapter over `Shards`.

mod pair;
#[cfg(test)]
mod quant_test;

use crate::file::{Error, File, Shards};
use crate::offer::{Offer, Slice, Stored};
use pair::{
    RawIndex, add_split, bare_expert, decode_fp8_row, encode_fp8_bf16_row, is_ideogram, match_pair,
    round_bf16,
};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, LazyLock};
use tessera_engine::bnb::{FP4_MAP, NF4_MAP, decode_nf4_row, encode_nf4_bf16_row};
use tessera_engine::storage::Form;
use tessera_engine::{Bf16, E4M3, F16, Filed};

/// Minimum elements before FP8 decoding fans out across threads.
const PARALLEL_ELEMS: usize = 65_536;

/// Calibration scale suffixes hidden when quantized weights exist.
const AUX_SUFFIXES: [&str; 6] = [
    ".input_scale",
    "_input_scale",
    ".k_scale",
    ".v_scale",
    ".q_scale",
    ".kv_scale",
];

/// Precomputed f32 table for every OCP E4M3 byte value.
static E4M3_LUT: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|b| f32::from(E4M3(b as u8))));

/// Runs `work` over contiguous row strips, in parallel when large.
fn for_row_strips<T: Send>(
    dst: &mut [T],
    row_len: usize,
    rows: usize,
    work: impl Fn(usize, &mut [T]) + Sync,
) {
    let threads = if rows * row_len >= PARALLEL_ELEMS {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(rows)
    } else {
        1
    };
    if threads <= 1 {
        work(0, dst);
        return;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (ti, chunk) in dst.chunks_mut(per * row_len).enumerate() {
            let start = ti * per;
            let f = &work;
            scope.spawn(move || f(start, chunk));
        }
    });
}

/// Quantization layout parsed from `config.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Scheme {
    /// FP8 E4M3 weights paired with float scales.
    Fp8 { block: Option<[usize; 2]> },
    /// OCP MXFP8: E4M3 codes with per-32 E8M0 scales.
    MxFp8,
    /// OCP MXFP4: packed E2M1 nibbles with per-32 E8M0 scales.
    MxFp4,
    /// NVFP4: E2M1 nibbles with per-16 E4M3 and global scales.
    NvFp4,
    /// Bitsandbytes 4-bit NF4/FP4 with blockwise absmax.
    Bnb,
    /// Mixed, with FP8 row scales rounded as Ideogram 4.6 does.
    Ideogram,
    /// Mixed per-tensor quantization such as `compressed-tensors` or `modelopt`.
    Mixed,
}

fn parse_algo(obj: &serde_json::Map<String, serde_json::Value>) -> Scheme {
    match obj.get("quant_algo").and_then(|v| v.as_str()) {
        Some(algo) if algo.eq_ignore_ascii_case("nvfp4") => Scheme::NvFp4,
        Some(algo) if algo.eq_ignore_ascii_case("mxfp4") => Scheme::MxFp4,
        Some(algo) if algo.eq_ignore_ascii_case("mxfp8") => Scheme::MxFp8,
        Some(algo) if algo.to_ascii_lowercase().contains("fp8") => Scheme::Fp8 {
            block: parse_block(obj.get("weight_block_size")),
        },
        _ => Scheme::Mixed,
    }
}

impl Scheme {
    /// Parses `quantization_config` from a Hugging Face `config.json` string.
    pub fn parse(config_json: &str) -> Option<Self> {
        let root: serde_json::Value = serde_json::from_str(config_json).ok()?;
        let qcfg = root.get("quantization_config").or_else(|| {
            root.get("text_config")
                .and_then(|t| t.get("quantization_config"))
        })?;
        let obj = qcfg.as_object()?;
        let method = obj.get("quant_method")?.as_str()?.to_ascii_lowercase();
        match method.as_str() {
            "fp8" => Some(Self::Fp8 {
                block: parse_block(obj.get("weight_block_size")),
            }),
            "mxfp8" => Some(Self::MxFp8),
            "mxfp4" => Some(Self::MxFp4),
            "nvfp4" => Some(Self::NvFp4),
            "bitsandbytes" => Some(Self::Bnb),
            "modelopt" => Some(parse_algo(obj)),
            "compressed-tensors" => Some(Self::Mixed),
            _ => None,
        }
    }

    /// Parses ModelOpt `hf_quant_config.json`.
    pub fn parse_hf_quant(json: &str) -> Option<Self> {
        let root: serde_json::Value = serde_json::from_str(json).ok()?;
        let obj = root
            .get("quantization")
            .and_then(|v| v.as_object())
            .or_else(|| root.as_object())?;
        if !obj.contains_key("quant_algo") && !obj.contains_key("quantized_layers") {
            return None;
        }
        Some(parse_algo(obj))
    }

    pub(crate) fn allows_fp8(&self) -> bool {
        matches!(
            self,
            Self::Fp8 { .. } | Self::NvFp4 | Self::Ideogram | Self::Mixed
        )
    }

    pub(crate) fn allows_mxfp8(&self) -> bool {
        matches!(self, Self::MxFp8 | Self::Ideogram | Self::Mixed)
    }

    pub(crate) fn allows_mxfp4(&self) -> bool {
        matches!(self, Self::MxFp4 | Self::Ideogram | Self::Mixed)
    }

    pub(crate) fn allows_nvfp4(&self) -> bool {
        matches!(self, Self::NvFp4 | Self::Ideogram | Self::Mixed)
    }

    pub(crate) fn allows_nf4(&self) -> bool {
        matches!(self, Self::Bnb | Self::Ideogram | Self::Mixed)
    }

    pub(crate) fn fp8_block(&self) -> Option<[usize; 2]> {
        match *self {
            Self::Fp8 { block } => block,
            _ => None,
        }
    }
}

fn parse_block(val: Option<&serde_json::Value>) -> Option<[usize; 2]> {
    let arr = val?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let bm = arr[0].as_u64()? as usize;
    let bk = arr[1].as_u64()? as usize;
    (bm > 0 && bk > 0).then_some([bm, bk])
}

/// Optional row half of a fused `[.., 2 * rows, cols]` matrix.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Split {
    Whole,
    First,
    Second,
}

/// Double-quantized bitsandbytes absmax metadata.
#[derive(Clone)]
pub(crate) struct NestedAbsmax {
    pub absmax: String,
    pub quant_map: String,
    pub blocksize: usize,
    pub offset: f32,
}

/// How one logical quantized or split weight is assembled.
#[derive(Clone)]
pub(crate) enum Recipe {
    /// Interleaved block form with optional f32 tensor head.
    Block {
        form: &'static dyn Form,
        shape: Vec<usize>,
        codes: String,
        scales: String,
        /// Optional `(tensor_name, invert)` for scalar or per-outer head.
        head: Option<(String, bool)>,
        scale_bytes: usize,
        code_bytes: usize,
        split: Split,
    },
    /// E4M3 codes scaled by float block/row/tensor/expert scales.
    Fp8 {
        shape: Vec<usize>,
        codes: String,
        scales: String,
        block: [usize; 2],
        per_outer: bool,
        /// Rounds scales and products to BF16, as the reference does.
        bf16_scale: bool,
        split: Split,
    },
    /// Bitsandbytes 4-bit NF4/FP4 packed nibbles with per-block absmax.
    Nf4 {
        shape: Vec<usize>,
        codes: String,
        absmax: String,
        quant_map: Option<String>,
        is_fp4: bool,
        blocksize: usize,
        nested: Option<NestedAbsmax>,
        split: Split,
    },
    /// Plain float tensor aliased or split from fused `gate_up_proj`.
    Plain {
        shape: Vec<usize>,
        stored: Stored,
        weight: String,
        split: Split,
    },
}

impl Recipe {
    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            Recipe::Block { shape, .. }
            | Recipe::Fp8 { shape, .. }
            | Recipe::Nf4 { shape, .. }
            | Recipe::Plain { shape, .. } => shape,
        }
    }

    pub(crate) fn stored(&self) -> Stored {
        match self {
            Recipe::Block { form, .. } => Stored::Form(*form),
            Recipe::Fp8 { .. } | Recipe::Nf4 { .. } => Stored::BF16,
            Recipe::Plain { stored, .. } => *stored,
        }
    }

    pub(crate) fn with_split(&self, shape: Vec<usize>, split: Split) -> Self {
        let mut next = self.clone();
        match &mut next {
            Recipe::Block {
                shape: s,
                split: sp,
                ..
            }
            | Recipe::Fp8 {
                shape: s,
                split: sp,
                ..
            }
            | Recipe::Nf4 {
                shape: s,
                split: sp,
                ..
            }
            | Recipe::Plain {
                shape: s,
                split: sp,
                ..
            } => {
                *s = shape;
                *sp = split;
            }
        }
        next
    }
}

/// Adapts paired quantized safetensors slices into Tessera storage forms.
pub(crate) struct Quant {
    shards: Shards,
    slices: Vec<Slice>,
    recipes: HashMap<String, Recipe>,
}

/// Explicit quantization configs, then the Ideogram marker or class.
pub(crate) fn scheme_of(config: Option<&str>, hf_quant: Option<&str>) -> Scheme {
    (config.and_then(Scheme::parse))
        .or_else(|| hf_quant.and_then(Scheme::parse_hf_quant))
        .or_else(|| config.is_some_and(is_ideogram).then_some(Scheme::Ideogram))
        .unwrap_or(Scheme::Mixed)
}

fn dir_scheme(dir: &Path) -> Scheme {
    let read = |name| std::fs::read_to_string(dir.join(name)).ok();
    scheme_of(
        read("config.json").as_deref(),
        read("hf_quant_config.json").as_deref(),
    )
}

/// Wraps `shards` in `Quant` when quantized or fused tensors exist.
pub(crate) fn wrap(dir: &Path, shards: Shards) -> Result<Box<dyn Offer>, Error> {
    let quant = Quant::new(shards, dir_scheme(dir));
    if quant.recipes.is_empty() {
        return Ok(Box::new(quant.shards));
    }
    Ok(Box::new(quant))
}

/// Wraps one safetensors `file` when quantized or fused tensors exist.
pub(crate) fn wrap_file(path: &Path, file: File) -> Result<Box<dyn Offer>, Error> {
    let scheme = path.parent().map_or(Scheme::Mixed, dir_scheme);
    let quant = Quant::new(Shards::from_files(vec![file]), scheme);
    if quant.recipes.is_empty() {
        return Ok(Box::new(quant.shards));
    }
    Ok(Box::new(quant))
}

/// Checks `(first, count)` rows against `dim0` and returns `(first, count)`.
fn row_range(
    name: &str,
    dim0: usize,
    rows: Option<(usize, usize)>,
) -> Result<(usize, usize), Error> {
    let (first, count) = rows.unwrap_or((0, dim0));
    if first.checked_add(count).is_none_or(|end| end > dim0) {
        return Err(Error::Format(format!(
            "{name}: rows {first}..{} past {dim0}",
            first.saturating_add(count)
        )));
    }
    Ok((first, count))
}

impl Quant {
    /// Builds a tensor-pairing adapter over `shards` for `scheme`.
    pub fn new(shards: Shards, scheme: Scheme) -> Self {
        let raw = shards.slices();
        let idx = RawIndex::new(&shards, &raw);
        let mut consumed = HashSet::new();
        let mut recipes = HashMap::new();
        let mut virtual_slices = Vec::new();
        for s in &raw {
            if consumed.contains(&s.name) {
                continue;
            }
            let Some((logical, recipe, used)) = match_pair(&idx, &s.name, &scheme) else {
                continue;
            };
            if recipes.contains_key(&logical) {
                continue;
            }
            for u in used {
                consumed.insert(u);
            }
            add_split(&idx, &s.name, &recipe, &mut recipes, &mut virtual_slices);
            virtual_slices.push(Slice {
                name: logical.clone(),
                shape: recipe.shape().to_vec(),
                stored: recipe.stored(),
            });
            recipes.insert(logical, recipe);
        }
        for s in &raw {
            if consumed.contains(&s.name) || s.stored == Stored::Other {
                continue;
            }
            let plain = Recipe::Plain {
                shape: s.shape.clone(),
                stored: s.stored,
                weight: s.name.clone(),
                split: Split::Whole,
            };
            add_split(&idx, &s.name, &plain, &mut recipes, &mut virtual_slices);
            if bare_expert(&s.name, s.shape.len()) {
                let logical = format!("{}.weight", s.name);
                if !idx.has(&logical) && !recipes.contains_key(&logical) {
                    consumed.insert(s.name.clone());
                    virtual_slices.push(Slice {
                        name: logical.clone(),
                        shape: s.shape.clone(),
                        stored: s.stored,
                    });
                    recipes.insert(logical, plain);
                }
            }
        }
        if !recipes.is_empty() {
            for s in &raw {
                if AUX_SUFFIXES.iter().any(|suf| s.name.ends_with(suf)) {
                    consumed.insert(s.name.clone());
                }
            }
        }
        let mut slices: Vec<Slice> = raw
            .into_iter()
            .filter(|s| !consumed.contains(&s.name))
            .collect();
        slices.extend(virtual_slices);
        Self {
            shards,
            slices,
            recipes,
        }
    }

    /// Reads scalar or per-outer heads for `first..first + count`.
    fn read_heads(
        &self,
        head: Option<&(String, bool)>,
        dim0: usize,
        first: usize,
        count: usize,
    ) -> Result<(f32, Option<Vec<f32>>), Error> {
        let Some((name, invert)) = head else {
            return Ok((1.0, None));
        };
        let mut vals = self.shards.floats(name)?;
        if vals.is_empty() {
            return Err(Error::Format(format!("{name}: empty scale")));
        }
        if *invert {
            for v in &mut vals {
                if *v == 0.0 {
                    return Err(Error::Format(format!("{name}: zero global scale")));
                }
                *v = 1.0 / *v;
            }
        }
        if vals.len() == 1 {
            return Ok((vals[0], None));
        }
        if vals.len() != dim0 {
            return Err(Error::Format(format!(
                "{name}: {} scales for {dim0} slices",
                vals.len()
            )));
        }
        let slice = &vals[first..first + count];
        let first_val = slice.first().copied().unwrap_or(1.0);
        if slice.iter().all(|v| v.to_bits() == first_val.to_bits()) {
            return Ok((first_val, None));
        }
        let top = slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let shared = if top > 0.0 { top } else { 1.0 };
        Ok((shared, Some(slice.to_vec())))
    }

    fn assemble_block(
        &self,
        recipe: &Recipe,
        rows: Option<(usize, usize)>,
    ) -> Result<Vec<u8>, Error> {
        let Recipe::Block {
            form,
            shape,
            codes,
            scales,
            head,
            scale_bytes,
            code_bytes,
            split,
        } = recipe
        else {
            unreachable!("checked block recipe");
        };
        let dim0 = *shape.first().unwrap_or(&0);
        let (first, count) = row_range(codes, dim0, rows)?;
        let head_bytes = form.bytes(0);
        let tail_elems: usize = shape[1..].iter().product();
        let row_groups = tail_elems / form.block();
        let stride = scale_bytes + code_bytes;
        let mut out = vec![0u8; head_bytes + count * row_groups * stride];
        let per_outer = if head_bytes == 4 {
            let (shared, per) = self.read_heads(head.as_ref(), dim0, first, count)?;
            out[..4].copy_from_slice(&shared.to_le_bytes());
            per.map(|vals| (shared, vals))
        } else {
            None
        };
        if count == 0 || row_groups == 0 {
            return Ok(out);
        }
        let scale_row = row_groups * scale_bytes;
        let code_row = row_groups * code_bytes;
        let (raw_base, raw_step) = match (shape.len(), *split) {
            (_, Split::Whole) => (0usize, row_groups),
            (2, Split::First) => (0, row_groups),
            (2, Split::Second) => (dim0 * row_groups, row_groups),
            (_, Split::First) => (0, row_groups * 2),
            (_, Split::Second) => (row_groups, row_groups * 2),
        };
        let contiguous = raw_step == row_groups;
        let body = &mut out[head_bytes..];
        let interleave = |dst: &mut [u8], s_raw: &[u8], c_raw: &[u8], ratio: Option<f32>| {
            for (g, slot) in dst.chunks_exact_mut(stride).enumerate() {
                let sb = g * scale_bytes;
                let cb = g * code_bytes;
                if let Some(r) = ratio {
                    slot[0] = E4M3::from(f32::from(E4M3(s_raw[sb])) * r).0;
                } else {
                    slot[..*scale_bytes].copy_from_slice(&s_raw[sb..sb + scale_bytes]);
                }
                slot[*scale_bytes..].copy_from_slice(&c_raw[cb..cb + code_bytes]);
            }
        };
        if contiguous && per_outer.is_none() {
            let g0 = raw_base + first * row_groups;
            let s_raw = self.shards.bytes_at(
                scales,
                (g0 * scale_bytes) as u64,
                Some((count * scale_row) as u64),
            )?;
            let c_raw = self.shards.bytes_at(
                codes,
                (g0 * code_bytes) as u64,
                Some((count * code_row) as u64),
            )?;
            interleave(body, &s_raw, &c_raw, None);
            return Ok(out);
        }
        let dst_row = row_groups * stride;
        for d in 0..count {
            let g0 = (first + d) * raw_step + raw_base;
            let s_raw =
                self.shards
                    .bytes_at(scales, (g0 * scale_bytes) as u64, Some(scale_row as u64))?;
            let c_raw =
                self.shards
                    .bytes_at(codes, (g0 * code_bytes) as u64, Some(code_row as u64))?;
            let ratio = per_outer.as_ref().and_then(|(shared, vals)| {
                let h = vals[d];
                (h.to_bits() != shared.to_bits()).then_some(h / shared)
            });
            interleave(
                &mut body[d * dst_row..(d + 1) * dst_row],
                &s_raw,
                &c_raw,
                ratio,
            );
        }
        Ok(out)
    }

    fn map_fp8_rows<T: Copy + Default + Send>(
        &self,
        recipe: &Recipe,
        rows: Option<(usize, usize)>,
        elem_stride: usize,
        row_fn: impl Fn(&[f32; 256], &[u8], &[f32], usize, &mut [T]) + Sync,
    ) -> Result<Vec<T>, Error> {
        let Recipe::Fp8 {
            shape,
            codes,
            scales,
            block: [bm, bk],
            per_outer,
            bf16_scale,
            split,
        } = recipe
        else {
            unreachable!("checked fp8 recipe");
        };
        let dim0 = *shape.first().unwrap_or(&0);
        let (first, count) = row_range(codes, dim0, rows)?;
        let (mat_rows, inp) = match *shape.as_slice() {
            [r, c] | [_, r, c] => (r, c),
            _ => return Err(Error::Format(format!("{codes}: unsupported FP8 rank"))),
        };
        if count == 0 || mat_rows == 0 || inp == 0 {
            return Ok(Vec::new());
        }
        let raw_rows = if *split == Split::Whole {
            mat_rows
        } else {
            mat_rows * 2
        };
        let row_base = if *split == Split::Second { mat_rows } else { 0 };
        let mut scale_vals = self.shards.floats(scales)?;
        if *bf16_scale {
            scale_vals.iter_mut().for_each(|s| *s = round_bf16(*s));
        }
        let scale_cols = inp.div_ceil(*bk);
        let scale_rows = raw_rows.div_ceil(*bm);
        let lut = &*E4M3_LUT;
        let row_len = inp * elem_stride;
        if shape.len() == 2 {
            let code_raw = self.shards.bytes_at(
                codes,
                ((row_base + first) * inp) as u64,
                Some((count * inp) as u64),
            )?;
            let mut out = vec![T::default(); count * row_len];
            for_row_strips(&mut out, row_len, count, |start, chunk| {
                for (dr, dst_row) in chunk.chunks_exact_mut(row_len).enumerate() {
                    let r = start + dr;
                    let sr = (row_base + first + r) / bm * scale_cols;
                    let row_codes = &code_raw[r * inp..(r + 1) * inp];
                    row_fn(
                        lut,
                        row_codes,
                        &scale_vals[sr..sr + scale_cols],
                        *bk,
                        dst_row,
                    );
                }
            });
            return Ok(out);
        }
        let mut out = vec![T::default(); count * mat_rows * row_len];
        for d in 0..count {
            let o = first + d;
            let raw_r0 = o * raw_rows + row_base;
            let code_raw = self.shards.bytes_at(
                codes,
                (raw_r0 * inp) as u64,
                Some((mat_rows * inp) as u64),
            )?;
            let o_scale = if *per_outer {
                o * scale_rows * scale_cols
            } else {
                0
            };
            let dst_slice = &mut out[d * mat_rows * row_len..(d + 1) * mat_rows * row_len];
            for (r, dst_row) in dst_slice.chunks_exact_mut(row_len).enumerate() {
                let sr = o_scale + (row_base + r) / bm * scale_cols;
                let row_codes = &code_raw[r * inp..(r + 1) * inp];
                row_fn(
                    lut,
                    row_codes,
                    &scale_vals[sr..sr + scale_cols],
                    *bk,
                    dst_row,
                );
            }
        }
        Ok(out)
    }

    fn read_plain(
        &self,
        recipe: &Recipe,
        rows: Option<(usize, usize)>,
    ) -> Result<(Stored, Vec<u8>), Error> {
        let Recipe::Plain {
            shape,
            stored,
            weight,
            split,
        } = recipe
        else {
            unreachable!("checked plain recipe");
        };
        let width = if *stored == Stored::F32 { 4 } else { 2 };
        let dim0 = *shape.first().unwrap_or(&0);
        let (first, count) = row_range(weight, dim0, rows)?;
        if count == 0 {
            return Ok((*stored, Vec::new()));
        }
        let tail: usize = shape[1..].iter().product();
        let row_bytes = tail * width;
        if *split == Split::Whole || shape.len() == 2 {
            let base = if *split == Split::Second { dim0 } else { 0 };
            let bytes = self.shards.bytes_at(
                weight,
                ((base + first) * row_bytes) as u64,
                Some((count * row_bytes) as u64),
            )?;
            return Ok((*stored, bytes));
        }
        let base = if *split == Split::Second {
            row_bytes
        } else {
            0
        };
        let step = row_bytes * 2;
        let mut out = Vec::with_capacity(count * row_bytes);
        for d in 0..count {
            let at = ((first + d) * step + base) as u64;
            out.extend(self.shards.bytes_at(weight, at, Some(row_bytes as u64))?);
        }
        Ok((*stored, out))
    }

    fn read_nf4_absmax(
        &self,
        absmax: &str,
        nested: Option<&NestedAbsmax>,
    ) -> Result<Vec<f32>, Error> {
        let Some(n) = nested else {
            return self.shards.floats(absmax);
        };
        let q_bytes = self.shards.bytes_at(absmax, 0, None)?;
        let n_abs = self.shards.floats(&n.absmax)?;
        let n_map = self.shards.floats(&n.quant_map)?;
        if n_map.len() < 256 {
            return Err(Error::Format(format!(
                "{}: nested_quant_map has {} entries, need 256",
                n.quant_map,
                n_map.len()
            )));
        }
        let mut out = Vec::with_capacity(q_bytes.len());
        for (i, &code) in q_bytes.iter().enumerate() {
            let blk = i / n.blocksize;
            let scale = *n_abs.get(blk).ok_or_else(|| {
                Error::Format(format!("{}: missing nested absmax block {blk}", n.absmax))
            })?;
            out.push(n_map[usize::from(code)] * scale + n.offset);
        }
        Ok(out)
    }

    fn map_nf4_rows<T: Copy + Default + Send>(
        &self,
        recipe: &Recipe,
        rows: Option<(usize, usize)>,
        elem_stride: usize,
        row_fn: impl Fn(&[f32; 16], &[u8], &[f32], usize, usize, usize, &mut [T]) + Sync,
    ) -> Result<Vec<T>, Error> {
        let Recipe::Nf4 {
            shape,
            codes,
            absmax,
            quant_map,
            is_fp4,
            blocksize,
            nested,
            split,
        } = recipe
        else {
            unreachable!("checked nf4 recipe");
        };
        let dim0 = *shape.first().unwrap_or(&0);
        let (first, count) = row_range(codes, dim0, rows)?;
        let [mat_rows, inp] = match *shape.as_slice() {
            [r, c] => [r, c],
            _ => return Err(Error::Format(format!("{codes}: unsupported NF4 rank"))),
        };
        if count == 0 || mat_rows == 0 || inp == 0 {
            return Ok(Vec::new());
        }
        let row_base = if *split == Split::Second { mat_rows } else { 0 };
        let map = match quant_map {
            Some(name) => {
                let vals = self.shards.floats(name)?;
                let arr: [f32; 16] = vals
                    .try_into()
                    .map_err(|_| Error::Format(format!("{name}: quant_map must have 16 floats")))?;
                arr
            }
            None => {
                if *is_fp4 {
                    FP4_MAP
                } else {
                    NF4_MAP
                }
            }
        };
        let absmax_vals = self.read_nf4_absmax(absmax, nested.as_ref())?;
        let need_abs = (row_base + first + count) * inp;
        if need_abs > 0 && absmax_vals.len() <= (need_abs - 1) / *blocksize {
            return Err(Error::Format(format!(
                "{absmax}: absmax shorter than tensor"
            )));
        }
        let elem_start = (row_base + first) * inp;
        let elem_end = elem_start + count * inp;
        let byte_start = elem_start / 2;
        let byte_end = elem_end.div_ceil(2);
        let code_raw = self.shards.bytes_at(
            codes,
            byte_start as u64,
            Some((byte_end - byte_start) as u64),
        )?;
        let base_nib = byte_start * 2;
        let bs = *blocksize;
        let row_len = inp * elem_stride;
        let mut out = vec![T::default(); count * row_len];
        for_row_strips(&mut out, row_len, count, |start, chunk| {
            for (dr, dst_row) in chunk.chunks_exact_mut(row_len).enumerate() {
                let r = start + dr;
                let e0 = elem_start + r * inp;
                row_fn(
                    &map,
                    &code_raw,
                    &absmax_vals,
                    e0 - base_nib,
                    e0,
                    bs,
                    dst_row,
                );
            }
        });
        Ok(out)
    }

    fn decode_fp8(&self, recipe: &Recipe, rows: Option<(usize, usize)>) -> Result<Vec<f32>, Error> {
        let mut vals = self.map_fp8_rows(recipe, rows, 1, decode_fp8_row)?;
        if let Recipe::Fp8 { bf16_scale, .. } = recipe
            && *bf16_scale
        {
            vals.iter_mut().for_each(|v| *v = round_bf16(*v));
        }
        Ok(vals)
    }

    fn decode_nf4(&self, recipe: &Recipe, rows: Option<(usize, usize)>) -> Result<Vec<f32>, Error> {
        self.map_nf4_rows(recipe, rows, 1, decode_nf4_row)
    }

    fn assemble(&self, recipe: &Recipe, rows: Option<(usize, usize)>) -> Result<Vec<u8>, Error> {
        match recipe {
            Recipe::Block { .. } => self.assemble_block(recipe, rows),
            Recipe::Fp8 { .. } => self.map_fp8_rows(recipe, rows, 2, encode_fp8_bf16_row),
            Recipe::Nf4 { .. } => self.map_nf4_rows(recipe, rows, 2, encode_nf4_bf16_row),
            Recipe::Plain { weight, .. } => {
                let (stored, bytes) = self.read_plain(recipe, rows)?;
                if stored == Stored::F32 {
                    return Err(Error::DType(format!("{weight} holds floats, not a form")));
                }
                Ok(bytes)
            }
        }
    }
}

impl Offer for Quant {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn is_decoded_float(&self, name: &str) -> bool {
        matches!(self.recipes.get(name), Some(Recipe::Fp8 { .. }))
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let Some(recipe) = self.recipes.get(name) else {
            return self.shards.floats(name);
        };
        match recipe {
            Recipe::Block { form, .. } => Ok(form.unpack_all(&self.assemble_block(recipe, None)?)),
            Recipe::Fp8 { .. } => self.decode_fp8(recipe, None),
            Recipe::Nf4 { .. } => self.decode_nf4(recipe, None),
            Recipe::Plain { .. } => {
                let (stored, raw) = self.read_plain(recipe, None)?;
                Ok(if stored == Stored::F32 {
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect()
                } else if stored == Stored::BF16 {
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| f32::from(Bf16(u16::from_le_bytes(*b))))
                        .collect()
                } else {
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| f32::from(F16(u16::from_le_bytes(*b))))
                        .collect()
                })
            }
        }
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<f32>, Error> {
        let Some(recipe) = self.recipes.get(name) else {
            return self.shards.float_rows(name, rows);
        };
        match recipe {
            Recipe::Fp8 { .. } => self.decode_fp8(recipe, Some(rows)),
            Recipe::Nf4 { .. } => self.decode_nf4(recipe, Some(rows)),
            _ => Err(Error::DType(format!("{name} cannot be read in float rows"))),
        }
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        match self.recipes.get(name) {
            Some(recipe) => self.assemble(recipe, None),
            None => self.shards.packed(name),
        }
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        match self.recipes.get(name) {
            Some(recipe) => self.assemble(recipe, Some(rows)),
            None => self.shards.packed_rows(name, rows),
        }
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        match self.recipes.get(name) {
            Some(recipe) => self.assemble(recipe, Some(rows)),
            None => self.shards.packed_share(name, rows),
        }
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Result<Vec<u8>, Error> {
        if axis == 0 {
            return self.packed_share(name, range);
        }
        let Some(recipe) = self.recipes.get(name) else {
            return self.shards.packed_axis(name, axis, range);
        };
        let shape = recipe.shape();
        let ax = axis as usize;
        if ax >= shape.len() {
            return self.assemble(recipe, None);
        }
        let all = self.assemble(recipe, None)?;
        let outer: usize = shape[..ax].iter().product();
        let whole = shape[ax];
        let inner: usize = shape[ax + 1..].iter().product();
        let Stored::Form(form) = recipe.stored() else {
            return Ok(all);
        };
        Ok(form
            .share(&all, [outer, whole, inner], [range.0, range.1])
            .unwrap_or(all))
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Result<Vec<u8>, Error> {
        let Some(recipe) = self.recipes.get(name) else {
            return self.shards.packed_axes(name, axis0, inner);
        };
        let shape = recipe.shape();
        let ax = inner.0 as usize;
        if ax == 0 || ax >= shape.len() {
            return self.assemble(recipe, None);
        }
        let whole = shape[ax];
        if inner.1.checked_add(inner.2).is_none_or(|end| end > whole) {
            return Err(Error::Format(format!(
                "{name}: axis {ax} {}..{} past {whole}",
                inner.1,
                inner.1.saturating_add(inner.2)
            )));
        }
        let Stored::Form(form) = recipe.stored() else {
            return self.assemble(recipe, None);
        };
        let rows = self.assemble(recipe, Some(axis0))?;
        let outer: usize = axis0.1 * shape[1..ax].iter().product::<usize>();
        let tail: usize = shape[ax + 1..].iter().product();
        match form.share(&rows, [outer, whole, tail], [inner.1, inner.2]) {
            Some(cut) => Ok(cut),
            None => self.assemble(recipe, None),
        }
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        self.shards.i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if self.recipes.contains_key(name) {
            return None;
        }
        self.shards.filed(name)
    }

    fn raw_span(&self, name: &str) -> Result<Option<crate::RawSpan>, Error> {
        if self.recipes.contains_key(name) {
            return Ok(None);
        }
        self.shards.raw_span(name)
    }

    fn origin(&self) -> Option<String> {
        self.shards.origin()
    }

    fn notes(&self) -> Vec<String> {
        self.shards.notes()
    }

    fn max_readers(&self) -> usize {
        self.shards.max_readers()
    }
}
