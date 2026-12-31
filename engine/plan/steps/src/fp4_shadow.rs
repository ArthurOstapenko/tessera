//! EXLR8 trellis to FP4 shadow metadata, CPU reference, and CUDA.

use crate::abi::{Arg, Fp4ShadowArg, ShadowFormat, SignSide};
use crate::plan::{Plan, Slot};
use std::collections::HashSet;
use tessera_graph::{Bf16, F16};
use tessera_mem::block::NVFP4;
use tessera_mem::form::Form;
use tessera_mem::mxfp4p::MXFP4P;
use tessera_mem::trellis::{Q7X_BOOK, parse_form_any, parse_mix_half, rotated};

pub const SHADOW_SRC: &str = include_str!("fp4_shadow.cu");
pub const SHADOW_MX4_ENTRY: &str = "tessera_fp4_shadow_mx4";
pub const SHADOW_NV4_MAX: &str = "tessera_fp4_shadow_nv4_max";
pub const SHADOW_NV4_PACK: &str = "tessera_fp4_shadow_nv4_pack";
pub const SHADOW_THREADS: u32 = 256;
pub const SHADOW_SMEM: u32 = 128 * 128 * 4;

/// Cache key identifying one unpacked FP4 shadow allocation.
pub type ShadowKey = (ShadowFormat, [u64; 4], usize, [u32; 6]);

fn slot_offset(slot: Slot, skip: usize) -> usize {
    slot.at(skip).saturating_sub(slot.start())
}

/// Whether any non-empty shadow source span overlaps `[base, base + len)`.
pub fn any_overlap(spans: &[(u64, usize); 4], base: u64, len: usize) -> bool {
    spans
        .iter()
        .any(|&(s, b)| b > 0 && crate::mx4_kn::spans_overlap(s, b, base, len))
}

/// Validated geometry and metadata for one FP4 shadow buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowReq {
    pub spec: Fp4ShadowArg,
    pub count: u32,
    pub n: u32,
    pub k: u32,
    pub k4: u32,
    pub book: u32,
    pub su_mode: u32,
    pub sv_mode: u32,
    pub sign_bf16: bool,
    pub out_bytes: usize,
}

impl ShadowReq {
    /// Packed CUDA flags bitfield for `fp4_shadow.cu`.
    pub fn flags(&self) -> u32 {
        let rot = u32::from(self.spec.su.is_some());
        let side = match self.spec.sign_side {
            SignSide::None => 0u32,
            SignSide::Input => 1u32,
            SignSide::Output => 2u32,
        };
        rot | (self.su_mode << 1)
            | (self.sv_mode << 3)
            | (side << 5)
            | (u32::from(self.sign_bf16) << 7)
    }

    /// Cache key for this shadow requirement given slot device pointers.
    pub fn key(&self, ptr: &impl Fn(Slot) -> u64) -> ShadowKey {
        let sc = |o: Option<Slot>, f, d| o.map_or(0, |s| ptr(s) + slot_offset(s, f * d) as u64);
        let ptrs = [
            ptr(self.spec.weight),
            sc(self.spec.su, self.spec.su_first, self.k as usize),
            sc(self.spec.sv, self.spec.sv_first, self.n as usize),
            self.spec.signs.map_or(0, ptr),
        ];
        let dims = [self.count, self.n, self.k, self.k4, self.book, self.flags()];
        (self.spec.format, ptrs, self.out_bytes, dims)
    }

    /// Device pointer and remaining byte span for each source slot.
    pub fn spans(
        &self,
        ptr: &impl Fn(Slot) -> u64,
        span: &impl Fn(Slot) -> usize,
    ) -> [(u64, usize); 4] {
        let one = |opt: Option<Slot>| opt.map_or((0, 0), |s| (ptr(s), span(s)));
        [
            one(Some(self.spec.weight)),
            one(self.spec.su),
            one(self.spec.sv),
            one(self.spec.signs),
        ]
    }

    /// Validates that each referenced source slot has sufficient bytes.
    pub fn check_spans(&self, span_of: &impl Fn(Slot) -> usize) -> Result<(), &'static str> {
        if span_of(self.spec.weight) < 16 {
            return Err("fp4 shadow weight buffer too small");
        }
        let sc = [
            (
                self.spec.su,
                self.spec.su_first,
                self.k,
                "fp4 shadow su buffer too small",
            ),
            (
                self.spec.sv,
                self.spec.sv_first,
                self.n,
                "fp4 shadow sv buffer too small",
            ),
        ];
        for (slot, first, dim, msg) in sc {
            if let Some(s) = slot
                && span_of(s).saturating_sub(slot_offset(s, first * dim as usize))
                    < s.form.bytes(self.count as usize * dim as usize)
            {
                return Err(msg);
            }
        }
        if self.spec.signs.is_some_and(|sg| span_of(sg) < sg.bytes()) {
            return Err("fp4 shadow signs buffer too small");
        }
        Ok(())
    }

    /// Global NVFP4 tensor scale head from raw `max_abs`.
    pub fn nvfp4_head(max_abs: f32) -> f32 {
        let widest = max_abs / 6.0;
        if widest > 0.0 { widest / 448.0 } else { 1.0 }
    }
}

/// Parses trellis form name into `(k4, book)` (`0` mixed).
pub fn parse_trellis(name: &str) -> Option<(u32, u32)> {
    if let Some(book) = parse_mix_half(name) {
        return Some((0, book));
    }
    let (w, book) = parse_form_any(name)?;
    let k4 = if book == Q7X_BOOK { w } else { w * 2 };
    Some((k4, book))
}

/// Scale storage mode: `0` f32, `1` f16, `2` b128_f16.
pub fn scale_mode(name: &str) -> Option<u32> {
    match name {
        "f32" => Some(0),
        "f16" => Some(1),
        "b128_f16" => Some(2),
        _ => None,
    }
}

/// True when `name` can feed an FP4 shadow entry.
pub fn source_form(name: &str) -> bool {
    matches!(name, "f32" | "f16" | "bf16" | "b128_f16") || name.starts_with("trellis")
}

/// Exact output byte size for an FP4 shadow tensor.
pub fn out_bytes(format: ShadowFormat, count: usize, n: usize, k: usize) -> Option<usize> {
    match format {
        ShadowFormat::Mxfp4p => {
            if count == 0 || n == 0 || k == 0 || !k.is_multiple_of(32) {
                return None;
            }
            count.checked_mul(n)?.checked_mul(k / 32)?.checked_mul(17)
        }
        ShadowFormat::Nvfp4 => {
            if count != 1 || n == 0 || k == 0 || !k.is_multiple_of(16) {
                return None;
            }
            4usize.checked_add(n.checked_mul(k / 16)?.checked_mul(9)?)
        }
    }
}

fn check_scale(slot: Slot, count: usize, dim: usize, first: usize) -> Option<u32> {
    let mode = scale_mode(slot.form.name())?;
    let (axes, dims) = slot.axes();
    let end = first.checked_add(count)?;
    let ok = match dims {
        1 => count == 1 && first == 0 && axes[0] == dim,
        2 => axes[1] == dim && axes[0] >= end,
        _ => false,
    };
    let need = end.checked_mul(dim)?;
    (ok && slot.len >= need).then_some(mode)
}

/// Validates and extracts shadow build geometry from `spec`.
pub fn shadow_req(spec: Fp4ShadowArg) -> Option<ShadowReq> {
    let (k4, book) = parse_trellis(spec.weight.form.name())?;
    let (axes, dims) = spec.weight.axes();
    let (count, n, k) = match (spec.format, dims) {
        (ShadowFormat::Mxfp4p, 3) => (axes[0], axes[1], axes[2]),
        (ShadowFormat::Nvfp4, 2) => (1, axes[0], axes[1]),
        _ => return None,
    };
    if count == 0 || n == 0 || k == 0 || !n.is_multiple_of(128) || !k.is_multiple_of(128) {
        return None;
    }
    let elems = count.checked_mul(n)?.checked_mul(k)?;
    if spec.weight.len != elems {
        return None;
    }
    let (su_mode, sv_mode) = match (spec.su, spec.sv) {
        (Some(su), Some(sv)) => (
            check_scale(su, count, k, spec.su_first)?,
            check_scale(sv, count, n, spec.sv_first)?,
        ),
        (None, None) if spec.su_first == 0 && spec.sv_first == 0 => (0, 0),
        _ => return None,
    };
    let sign_bf16 = match (spec.sign_side, spec.signs) {
        (SignSide::None, None) => false,
        (SignSide::Input, Some(sg)) if sg.len == k => match sg.form.name() {
            "bf16" => true,
            "f32" => false,
            _ => return None,
        },
        (SignSide::Output, Some(sg)) if sg.len == n => match sg.form.name() {
            "bf16" => true,
            "f32" => false,
            _ => return None,
        },
        _ => return None,
    };
    let bytes = out_bytes(spec.format, count, n, k)?;
    Some(ShadowReq {
        spec,
        count: u32::try_from(count).ok()?,
        n: u32::try_from(n).ok()?,
        k: u32::try_from(k).ok()?,
        k4,
        book,
        su_mode,
        sv_mode,
        sign_bf16,
        out_bytes: bytes,
    })
}

type SlotId = (u32, usize, usize, u8, [u32; 4]);

fn slot_id(s: Slot) -> SlotId {
    (s.buffer, s.offset, s.len, s.dims, s.shape)
}

/// Deduplicated `Arg::Fp4Shadow` requests referenced by `plan`.
pub fn plan_reqs(plan: &Plan) -> Vec<ShadowReq> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for step in &plan.steps {
        if !step.kernel.name().contains("fp4_shadow")
            || !step
                .reads
                .iter()
                .any(|r| matches!(r.dims, 2 | 3) && parse_trellis(r.form.name()).is_some())
        {
            continue;
        }
        for launch in step.launches() {
            for arg in &launch.args {
                let Arg::Fp4Shadow(spec) = arg else {
                    continue;
                };
                let key = (
                    spec.format,
                    slot_id(spec.weight),
                    spec.su.map(slot_id),
                    spec.sv.map(slot_id),
                    spec.signs.map(slot_id),
                    spec.su_first,
                    spec.sv_first,
                    spec.sign_side,
                );
                if seen.insert(key)
                    && let Some(req) = shadow_req(**spec)
                {
                    out.push(req);
                }
            }
        }
    }
    out
}

/// Total deduplicated FP4 shadow bytes referenced by `plan`.
pub fn plan_bytes(plan: &Plan) -> u64 {
    plan_reqs(plan)
        .iter()
        .fold(0u64, |acc, r| acc.saturating_add(r.out_bytes as u64))
}

/// Pre-lowering estimate of FP4 shadow bytes from `plan.weights`.
pub fn estimate_bytes(plan: &Plan, include_dense: bool) -> u64 {
    let mut seen = HashSet::new();
    let mut total = 0u64;
    for l in &plan.weights {
        let s = l.slot;
        if !seen.insert((s.buffer, s.offset)) || parse_trellis(s.form.name()).is_none() {
            continue;
        }
        let (axes, dims) = s.axes();
        let bytes = match dims {
            3 if axes[1].is_multiple_of(128) && axes[2].is_multiple_of(128) => {
                out_bytes(ShadowFormat::Mxfp4p, axes[0], axes[1], axes[2])
            }
            2 if include_dense && axes[0].is_multiple_of(128) && axes[1].is_multiple_of(128) => {
                out_bytes(ShadowFormat::Nvfp4, 1, axes[0], axes[1])
            }
            _ => None,
        };
        if let Some(b) = bytes {
            total = total.saturating_add(b as u64);
        }
    }
    total
}

fn decode_scales(
    bytes: &[u8],
    mode: u32,
    count: usize,
    dim: usize,
    first: usize,
) -> Option<Vec<f32>> {
    let elems = count.checked_mul(dim)?;
    let skip = first.checked_mul(dim)?;
    match mode {
        0 => {
            let start = skip.checked_mul(4)?;
            let end = start.checked_add(elems.checked_mul(4)?)?;
            let slice = bytes.get(start..end)?;
            Some(
                slice
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            )
        }
        1 => {
            let start = skip.checked_mul(2)?;
            let end = start.checked_add(elems.checked_mul(2)?)?;
            Some(F16::floats(bytes.get(start..end)?))
        }
        2 => {
            let start = (skip / 128).checked_mul(2)?;
            let end = start.checked_add((elems / 128).checked_mul(2)?)?;
            let slice = bytes.get(start..end)?;
            let mut out = Vec::with_capacity(elems);
            for h in slice.as_chunks::<2>().0 {
                let v = f32::from(F16(u16::from_le_bytes(*h)));
                out.extend([v; 128]);
            }
            Some(out)
        }
        _ => None,
    }
}

fn decode_signs(bytes: &[u8], bf16: bool, len: usize) -> Option<Vec<f32>> {
    if bf16 {
        let slice = bytes.get(..len.checked_mul(2)?)?;
        Some(
            slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(Bf16(u16::from_le_bytes(*c))))
                .collect(),
        )
    } else {
        let slice = bytes.get(..len.checked_mul(4)?)?;
        Some(
            slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        )
    }
}

/// CPU reference EXLR8 trellis unrotation and sign folding.
pub fn decode_weights(
    req: &ShadowReq,
    weight: &[u8],
    su: Option<&[u8]>,
    sv: Option<&[u8]>,
    signs: Option<&[u8]>,
) -> Option<Vec<f32>> {
    let (count, n, k) = (req.count as usize, req.n as usize, req.k as usize);
    let raw = req.spec.weight.form.unpack_all(weight);
    if raw.len() != count * n * k {
        return None;
    }
    let su_f = match (req.spec.su, su) {
        (Some(_), Some(b)) => Some(decode_scales(b, req.su_mode, count, k, req.spec.su_first)?),
        (None, None) => None,
        _ => return None,
    };
    let sv_f = match (req.spec.sv, sv) {
        (Some(_), Some(b)) => Some(decode_scales(b, req.sv_mode, count, n, req.spec.sv_first)?),
        (None, None) => None,
        _ => return None,
    };
    let sg_f = match (req.spec.sign_side, signs) {
        (SignSide::None, None) => None,
        (SignSide::Input, Some(b)) => Some(decode_signs(b, req.sign_bf16, k)?),
        (SignSide::Output, Some(b)) => Some(decode_signs(b, req.sign_bf16, n)?),
        _ => return None,
    };
    let mut out = Vec::with_capacity(count * n * k);
    for e in 0..count {
        let te = &raw[e * n * k..(e + 1) * n * k];
        let mut we = match (&su_f, &sv_f) {
            (Some(u), Some(v)) => rotated(te, k, n, &u[e * k..(e + 1) * k], &v[e * n..(e + 1) * n]),
            _ => te.to_vec(),
        };
        if let Some(sg) = &sg_f {
            match req.spec.sign_side {
                SignSide::Input => {
                    for row in we.chunks_exact_mut(k) {
                        for (w, &s) in row.iter_mut().zip(sg) {
                            *w *= s;
                        }
                    }
                }
                SignSide::Output => {
                    for (row, &s) in we.chunks_exact_mut(k).zip(sg) {
                        for w in row {
                            *w *= s;
                        }
                    }
                }
                SignSide::None => {}
            }
        }
        out.extend_from_slice(&we);
    }
    Some(out)
}

/// CPU reference EXLR8 trellis to `mxfp4p` or `nvfp4` packer.
pub fn pack_cpu(
    req: &ShadowReq,
    weight: &[u8],
    su: Option<&[u8]>,
    sv: Option<&[u8]>,
    signs: Option<&[u8]>,
) -> Option<Vec<u8>> {
    let w = decode_weights(req, weight, su, sv, signs)?;
    let (count, n, k) = (req.count as usize, req.n as usize, req.k as usize);
    let packed = match req.spec.format {
        ShadowFormat::Mxfp4p => MXFP4P.pack_shape(&[count, n, k], &w),
        ShadowFormat::Nvfp4 => NVFP4.pack(&w),
    };
    (packed.len() == req.out_bytes).then_some(packed)
}
