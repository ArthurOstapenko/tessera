//! Tensor-pairing and virtual split matching for `Quant`.

use super::{NestedAbsmax, Recipe, Scheme, Split};
use crate::file::Shards;
use crate::offer::Slice;
use std::collections::{HashMap, HashSet};
use tessera_engine::block;
use tessera_engine::storage::Form;

/// Metadata for raw shard tensors indexed by name.
pub(crate) struct RawIndex<'a> {
    shards: &'a Shards,
    names: HashSet<String>,
}

impl<'a> RawIndex<'a> {
    pub(crate) fn new(shards: &'a Shards, raw: &[Slice]) -> Self {
        let names = raw.iter().map(|s| s.name.clone()).collect();
        Self { shards, names }
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    fn shape(&self, name: &str) -> Option<&[usize]> {
        self.shards.shape(name)
    }

    fn dtype(&self, name: &str) -> Option<&str> {
        self.shards.dtype(name)
    }
}

fn is_float_dtype(dtype: &str) -> bool {
    matches!(dtype, "F32" | "BF16" | "F16")
}

fn is_e8m0(dtype: &str) -> bool {
    matches!(dtype, "U8" | "F8_E8M0")
}

fn is_fp8_u8(dtype: &str) -> bool {
    matches!(dtype, "F8_E4M3" | "U8")
}

/// Whether `name` is an un-suffixed 3D expert matrix name.
pub(crate) fn bare_expert(name: &str, rank: usize) -> bool {
    rank == 3 && !name.ends_with(".weight") && (name.ends_with("_proj") || name.ends_with(".down"))
}

/// Returns `(gate_name, up_name)` when `name` is fused `gate_up_proj`.
fn fused_names(name: &str) -> Option<(String, String)> {
    let base = name
        .strip_suffix(".gate_up_proj.weight")
        .or_else(|| name.strip_suffix(".gate_up_proj"))?;
    Some((
        format!("{base}.gate_proj.weight"),
        format!("{base}.up_proj.weight"),
    ))
}

/// Logical shape when `codes` packs `groups * code_bytes` behind `scales`.
fn block_shape(
    codes_shape: &[usize],
    scales_shape: &[usize],
    block: usize,
    code_bytes: usize,
) -> Option<Vec<usize>> {
    if scales_shape.len() < 2 || codes_shape.len() < scales_shape.len() {
        return None;
    }
    let lead = &scales_shape[..scales_shape.len() - 1];
    let groups = *scales_shape.last()?;
    if groups == 0 || !codes_shape.starts_with(lead) {
        return None;
    }
    let tail_bytes: usize = codes_shape[lead.len()..].iter().product();
    if tail_bytes != groups * code_bytes {
        return None;
    }
    let mut out = lead.to_vec();
    out.push(groups * block);
    Some(out)
}

/// Infers `[row_block, col_block]` for a 2D FP8 weight and scale.
fn fp8_block(
    [out, inp]: [usize; 2],
    scale_shape: &[usize],
    hint: Option<[usize; 2]>,
) -> Option<[usize; 2]> {
    if out == 0 || inp == 0 {
        return None;
    }
    match scale_shape {
        [] | [1] | [1, 1] => Some([out, inp]),
        [r] | [r, 1] if *r == out => Some([1, inp]),
        [sm, sk] if *sm > 0 && *sk > 0 => {
            if let Some([bm, bk]) = hint
                && out.div_ceil(bm) == *sm
                && inp.div_ceil(bk) == *sk
            {
                return Some([bm, bk]);
            }
            let bm = out.div_ceil(*sm);
            let bk = inp.div_ceil(*sk);
            (out.div_ceil(bm) == *sm && inp.div_ceil(bk) == *sk).then_some([bm, bk])
        }
        _ => None,
    }
}

/// Infers FP8 block size for 2D or 3D weights.
fn fp8_layout(
    codes_shape: &[usize],
    scale_shape: &[usize],
    hint: Option<[usize; 2]>,
) -> Option<([usize; 2], bool)> {
    match *codes_shape {
        [out, inp] => fp8_block([out, inp], scale_shape, hint).map(|b| (b, false)),
        [outer, out, inp] if outer > 0 && out > 0 && inp > 0 => match scale_shape {
            [] | [1] | [1, 1] | [1, 1, 1] => Some(([out, inp], false)),
            [o] | [o, 1] | [o, 1, 1] if *o == outer => Some(([out, inp], true)),
            [o, rest @ ..] if *o == outer => fp8_block([out, inp], rest, hint).map(|b| (b, true)),
            _ => None,
        },
        _ => None,
    }
}

/// Finds float scale name for FP8 weights.
fn find_fp8_scale(idx: &RawIndex<'_>, stem: &str, bare: bool) -> Option<String> {
    let candidates: Vec<String> = if bare {
        vec![
            format!("{stem}_scale_inv"),
            format!("{stem}_scale"),
            format!("{stem}_weight_scale"),
            format!("{stem}.weight_scale"),
        ]
    } else {
        vec![
            format!("{stem}.weight_scale_inv"),
            format!("{stem}.weight_scale"),
        ]
    };
    candidates
        .into_iter()
        .find(|n| idx.dtype(n).is_some_and(is_float_dtype))
}

/// Finds block scale name for MXFP8/NVFP4/MXFP4 weights.
fn find_block_scale(idx: &RawIndex<'_>, stem: &str, bare: bool) -> Option<String> {
    let candidates: Vec<String> = if bare {
        vec![
            format!("{stem}_scale"),
            format!("{stem}_weight_scale"),
            format!("{stem}.weight_scale"),
        ]
    } else {
        vec![format!("{stem}.weight_scale"), format!("{stem}.scales")]
    };
    candidates.into_iter().find(|n| idx.has(n))
}

/// Optional NVFP4 global scale tensor and whether it is inverted.
fn find_head(idx: &RawIndex<'_>, stem: &str, bare: bool, outer: usize) -> Option<(String, bool)> {
    let candidates: Vec<(String, bool)> = if bare {
        vec![
            (format!("{stem}_scale_2"), false),
            (format!("{stem}_weight_scale_2"), false),
            (format!("{stem}.weight_scale_2"), false),
            (format!("{stem}_global_scale"), true),
            (format!("{stem}.weight_global_scale"), true),
        ]
    } else {
        vec![
            (format!("{stem}.weight_scale_2"), false),
            (format!("{stem}.weight_global_scale"), true),
        ]
    };
    for (name, invert) in candidates {
        if idx.has(&name)
            && idx.dtype(&name).is_some_and(is_float_dtype)
            && idx.shape(&name).is_some_and(|s| {
                let n: usize = s.iter().product();
                n == 1 || (outer > 1 && n == outer)
            })
        {
            return Some((name, invert));
        }
    }
    None
}

fn block_pair(
    logical: String,
    form: &'static dyn Form,
    shape: Vec<usize>,
    codes: &str,
    scales: String,
    head: Option<(String, bool)>,
    code_bytes: usize,
) -> (String, Recipe, Vec<String>) {
    let mut used = vec![codes.to_string(), scales.clone()];
    if let Some((h, _)) = &head {
        used.push(h.clone());
    }
    let recipe = Recipe::Block {
        form,
        shape,
        codes: codes.to_string(),
        scales,
        head,
        scale_bytes: 1,
        code_bytes,
        split: Split::Whole,
    };
    (logical, recipe, used)
}

/// GGUF blocks split into `.qs`/`.q8` codes and `.sc` scales.
fn gguf_split_pair(
    idx: &RawIndex<'_>,
    raw_name: &str,
    scheme: &Scheme,
) -> Option<(String, Recipe, Vec<String>)> {
    if !matches!(scheme, Scheme::Mixed | Scheme::Ideogram) {
        return None;
    }
    let (stem, form, code_bytes): (_, &'static dyn Form, _) =
        if let Some(stem) = raw_name.strip_suffix(".qs") {
            (stem, &block::Q4_0, 16)
        } else {
            (raw_name.strip_suffix(".q8")?, &block::Q8_0, 32)
        };
    let scales = format!("{stem}.sc");
    if !matches!(idx.dtype(raw_name)?, "U8" | "I8") || idx.dtype(&scales)? != "F16" {
        return None;
    }
    let shape = block_shape(idx.shape(raw_name)?, idx.shape(&scales)?, 32, code_bytes)?;
    let used = vec![raw_name.to_string(), scales.clone()];
    let recipe = Recipe::Block {
        form,
        shape,
        codes: raw_name.to_string(),
        scales,
        head: None,
        scale_bytes: 2,
        code_bytes,
        split: Split::Whole,
    };
    Some((stem.to_string(), recipe, used))
}

/// Bitsandbytes 4-bit NF4/FP4 packed weight with `quant_state` sidecars.
fn nf4_pair(
    idx: &RawIndex<'_>,
    raw_name: &str,
    scheme: &Scheme,
) -> Option<(String, Recipe, Vec<String>)> {
    if !scheme.allows_nf4() || idx.dtype(raw_name) != Some("U8") {
        return None;
    }
    let qstate = [
        format!("{raw_name}.quant_state.bitsandbytes__nf4"),
        format!("{raw_name}.quant_state.bitsandbytes__fp4"),
    ]
    .into_iter()
    .find(|n| idx.has(n))?;
    let absmax = format!("{raw_name}.absmax");
    let abs_dt = idx.dtype(&absmax)?;
    let raw_bytes = idx.shards.bytes_at(&qstate, 0, None).ok()?;
    let state: serde_json::Value = serde_json::from_slice(&raw_bytes).ok()?;
    let blocksize = state.get("blocksize")?.as_u64()? as usize;
    let shape: Vec<usize> = state
        .get("shape")?
        .as_array()?
        .iter()
        .map(|v| v.as_u64().map(|n| n as usize))
        .collect::<Option<Vec<_>>>()?;
    let elems: usize = shape.iter().product();
    if blocksize == 0 || shape.len() != 2 || elems == 0 {
        return None;
    }
    let raw_len: usize = idx.shape(raw_name)?.iter().product();
    if raw_len != elems.div_ceil(2) {
        return None;
    }
    let is_fp4 = qstate.ends_with("__fp4");
    let mut used = vec![raw_name.to_string(), absmax.clone(), qstate];
    let qmap_name = format!("{raw_name}.quant_map");
    let quant_map = idx.has(&qmap_name).then(|| {
        used.push(qmap_name.clone());
        qmap_name
    });
    let nested = if is_float_dtype(abs_dt) {
        None
    } else if abs_dt == "U8" {
        let n_abs = format!("{raw_name}.nested_absmax");
        let n_map = format!("{raw_name}.nested_quant_map");
        if !idx.dtype(&n_abs).is_some_and(is_float_dtype)
            || !idx.dtype(&n_map).is_some_and(is_float_dtype)
        {
            return None;
        }
        let nested_bs = state.get("nested_blocksize")?.as_u64()? as usize;
        let offset = state
            .get("nested_offset")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        if nested_bs == 0 {
            return None;
        }
        used.push(n_abs.clone());
        used.push(n_map.clone());
        Some(NestedAbsmax {
            absmax: n_abs,
            quant_map: n_map,
            blocksize: nested_bs,
            offset,
        })
    } else {
        return None;
    };
    let recipe = Recipe::Nf4 {
        shape,
        codes: raw_name.to_string(),
        absmax,
        quant_map,
        is_fp4,
        blocksize,
        nested,
        split: Split::Whole,
    };
    Some((raw_name.to_string(), recipe, used))
}

/// Matches a raw tensor as the codes of a pair.
pub(crate) fn match_pair(
    idx: &RawIndex<'_>,
    raw_name: &str,
    scheme: &Scheme,
) -> Option<(String, Recipe, Vec<String>)> {
    if let Some(found) = gguf_split_pair(idx, raw_name, scheme) {
        return Some(found);
    }
    if let Some(found) = nf4_pair(idx, raw_name, scheme) {
        return Some(found);
    }
    // OpenAI gpt-oss MXFP4 naming: `<stem>_blocks` + `<stem>_scales`.
    if let Some(stem) = raw_name.strip_suffix("_blocks") {
        if !scheme.allows_mxfp4() || idx.dtype(raw_name) != Some("U8") {
            return None;
        }
        let scales = format!("{stem}_scales");
        if !idx.dtype(&scales).is_some_and(is_e8m0) {
            return None;
        }
        let shape = block_shape(idx.shape(raw_name)?, idx.shape(&scales)?, 32, 16)?;
        return Some(block_pair(
            format!("{stem}.weight"),
            &block::MXFP4,
            shape,
            raw_name,
            scales,
            None,
            16,
        ));
    }

    let codes_dtype = idx.dtype(raw_name)?;
    let codes_shape = idx.shape(raw_name)?;
    let (stem, bare) = if let Some(s) = raw_name
        .strip_suffix(".weight_packed")
        .or_else(|| raw_name.strip_suffix(".weight"))
    {
        (s, false)
    } else if bare_expert(raw_name, codes_shape.len()) {
        (raw_name, true)
    } else {
        return None;
    };
    let logical = format!("{stem}.weight");

    // FP8 with float `weight_scale_inv` or `weight_scale`.
    if scheme.allows_fp8()
        && codes_dtype == "F8_E4M3"
        && let Some(scales) = find_fp8_scale(idx, stem, bare)
        && let Some((block, per_outer)) =
            fp8_layout(codes_shape, idx.shape(&scales)?, scheme.fp8_block())
    {
        let used = vec![raw_name.to_string(), scales.clone()];
        // Ideogram weight-only FP8 keeps one F32 scale per row.
        let bf16_scale = *scheme == Scheme::Ideogram
            && !bare
            && scales.ends_with(".weight_scale")
            && idx.dtype(&scales) == Some("F32")
            && matches!((codes_shape, idx.shape(&scales)?), ([out, _], [rows]) if out == rows);
        let recipe = Recipe::Fp8 {
            shape: codes_shape.to_vec(),
            codes: raw_name.to_string(),
            scales,
            block,
            per_outer,
            bf16_scale,
            split: Split::Whole,
        };
        return Some((logical, recipe, used));
    }

    let scales = find_block_scale(idx, stem, bare)?;
    let scale_dtype = idx.dtype(&scales)?;
    let scale_shape = idx.shape(&scales)?;

    // MXFP8: 1-byte E8M0 scale + 32-byte E4M3 codes.
    let allow_mxfp8 =
        scheme.allows_mxfp8() || (*scheme == Scheme::NvFp4 && codes_dtype == "F8_E4M3");
    if allow_mxfp8
        && is_fp8_u8(codes_dtype)
        && is_e8m0(scale_dtype)
        && let Some(shape) = block_shape(codes_shape, scale_shape, 32, 32)
    {
        return Some(block_pair(
            logical,
            &block::MXFP8,
            shape,
            raw_name,
            scales,
            None,
            32,
        ));
    }

    // NVFP4: f32 head, E4M3 scale, and 8-byte E2M1 codes.
    if scheme.allows_nvfp4()
        && codes_dtype == "U8"
        && is_fp8_u8(scale_dtype)
        && let Some(shape) = block_shape(codes_shape, scale_shape, 16, 8)
    {
        let outer = if shape.len() == 3 { shape[0] } else { 1 };
        let head = find_head(idx, stem, bare, outer);
        // Mixed mode needs E4M3 scales or a global head.
        let confident = *scheme == Scheme::NvFp4 || scale_dtype == "F8_E4M3" || head.is_some();
        if confident {
            return Some(block_pair(
                logical,
                &block::NVFP4,
                shape,
                raw_name,
                scales,
                head,
                8,
            ));
        }
    }

    // MXFP4: 1-byte E8M0 scale + 16-byte E2M1 codes.
    if scheme.allows_mxfp4()
        && codes_dtype == "U8"
        && is_e8m0(scale_dtype)
        && let Some(shape) = block_shape(codes_shape, scale_shape, 32, 16)
    {
        return Some(block_pair(
            logical,
            &block::MXFP4,
            shape,
            raw_name,
            scales,
            None,
            16,
        ));
    }

    None
}

/// Registers virtual `gate_proj` and `up_proj` recipes for fused matrices.
pub(crate) fn add_split(
    idx: &RawIndex<'_>,
    raw_name: &str,
    recipe: &Recipe,
    recipes: &mut HashMap<String, Recipe>,
    virtual_slices: &mut Vec<Slice>,
) {
    let Some((gate, up)) = fused_names(raw_name) else {
        return;
    };
    let shape = recipe.shape();
    if shape.len() < 2
        || idx.has(&gate)
        || idx.has(&up)
        || recipes.contains_key(&gate)
        || recipes.contains_key(&up)
    {
        return;
    }
    let row_axis = shape.len() - 2;
    if !shape[row_axis].is_multiple_of(2) {
        return;
    }
    let mut half = shape.to_vec();
    half[row_axis] /= 2;
    for (name, split) in [(gate, Split::First), (up, Split::Second)] {
        let sub = recipe.with_split(half.clone(), split);
        virtual_slices.push(Slice {
            name: name.clone(),
            shape: half.clone(),
            stored: sub.stored(),
        });
        recipes.insert(name, sub);
    }
}

/// Standard bitsandbytes 4-bit NF4 quantization codebook.
pub(crate) const NF4_MAP: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_04,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

/// Standard bitsandbytes 4-bit FP4 quantization codebook.
pub(crate) const FP4_MAP: [f32; 16] = [
    0.0,
    0.005_208_333_5,
    0.666_666_7,
    1.0,
    0.333_333_34,
    0.5,
    0.166_666_67,
    0.25,
    0.0,
    -0.005_208_333_5,
    -0.666_666_7,
    -1.0,
    -0.333_333_34,
    -0.5,
    -0.166_666_67,
    -0.25,
];

/// Ideogram 4.6 text encoder FP8 marker or transformer class.
pub(crate) fn is_ideogram(config_json: &str) -> bool {
    let Ok(root) = serde_json::from_str::<serde_json::Value>(config_json) else {
        return false;
    };
    let flag = |v: Option<&serde_json::Value>| {
        v.and_then(|o| o.get("ideogram_fp8_weight_only"))
            .and_then(serde_json::Value::as_bool)
            == Some(true)
    };
    let class = root.get("_class_name").and_then(serde_json::Value::as_str);
    flag(Some(&root))
        || flag(root.get("quantization_config"))
        || class == Some("Ideogram46Transformer2DModel")
}

pub(crate) fn round_bf16(x: f32) -> f32 {
    f32::from(tessera_engine::Bf16::from(x))
}

/// Decodes one FP8 row into f32 using block scales.
pub(crate) fn decode_fp8_row(
    lut: &[f32; 256],
    codes: &[u8],
    scales: &[f32],
    bk: usize,
    dst: &mut [f32],
) {
    for ((out_blk, code_blk), &scale) in dst.chunks_mut(bk).zip(codes.chunks(bk)).zip(scales) {
        for (o, &c) in out_blk.iter_mut().zip(code_blk) {
            *o = lut[usize::from(c)] * scale;
        }
    }
}

/// Encodes one FP8 row to BF16 using block scales.
pub(crate) fn encode_fp8_bf16_row(
    lut: &[f32; 256],
    codes: &[u8],
    scales: &[f32],
    bk: usize,
    dst: &mut [u8],
) {
    for ((out_blk, code_blk), &scale) in dst.chunks_mut(bk * 2).zip(codes.chunks(bk)).zip(scales) {
        for (pair, &c) in out_blk.as_chunks_mut::<2>().0.iter_mut().zip(code_blk) {
            *pair = crate::offer::narrow(&(lut[usize::from(c)] * scale));
        }
    }
}

/// Decodes one packed NF4 row into f32 using blockwise absmax.
pub(crate) fn decode_nf4_row(
    map: &[f32; 16],
    codes: &[u8],
    absmax: &[f32],
    code_nib0: usize,
    abs_elem0: usize,
    bs: usize,
    dst: &mut [f32],
) {
    for (c, out) in dst.iter_mut().enumerate() {
        let ci = code_nib0 + c;
        let byte = codes[ci / 2];
        let nib = if ci & 1 == 0 { byte >> 4 } else { byte & 0xf };
        *out = map[usize::from(nib)] * absmax[(abs_elem0 + c) / bs];
    }
}

/// Encodes one packed NF4 row to BF16 using blockwise absmax.
pub(crate) fn encode_nf4_bf16_row(
    map: &[f32; 16],
    codes: &[u8],
    absmax: &[f32],
    code_nib0: usize,
    abs_elem0: usize,
    bs: usize,
    dst: &mut [u8],
) {
    for (c, pair) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let ci = code_nib0 + c;
        let byte = codes[ci / 2];
        let nib = if ci & 1 == 0 { byte >> 4 } else { byte & 0xf };
        *pair = crate::offer::narrow(&(map[usize::from(nib)] * absmax[(abs_elem0 + c) / bs]));
    }
}
