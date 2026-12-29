//! Packed 4-bit KV scatter kernels and MSE scale helpers.

use crate::form::Load as Stored;
use crate::ir::Body;
use crate::prelude::*;

/// Decodes an E2M1 nibble magnitude to f32.
#[kernel]
pub fn dequant_e2m1_mag(q: u32) -> f32 {
    let e = (q & 7u32) >> 1u32;
    let f = q & 1u32;
    if e == 0u32 {
        f as f32 * 0.5f32
    } else {
        f32::from_bits(((e + 126u32) << 23u32) | (f << 22u32))
    }
}

#[kernel]
fn q4_code(v: f32, inv: f32) -> u32 {
    clamp(v * inv + 8.5f32, 0.0f32, 15.0f32) as u32
}

/// Squared INT4 quantization error at candidate scale `csc`.
#[kernel]
pub fn q4_sq(v: f32, cinv: f32, csc: f32) -> f32 {
    let rq = ((clamp(v * cinv + 8.5f32, 0.0f32, 15.0f32) as u32) as f32 - 8.0f32) * csc;
    let d = v - rq;
    d * d
}

#[kernel]
fn e2m1_sq(av: f32, cinv: f32, csc: f32) -> f32 {
    let d = av - dequant_e2m1_mag(to_e2m1(av * cinv)) * csc;
    d * d
}

#[kernel]
fn inv_or_zero(s: f32) -> f32 {
    if s == 0.0f32 { 0.0f32 } else { 1.0f32 / s }
}

#[kernel]
fn nvfp4_cand(s0: u32, top: u32, step: u32) -> u32 {
    let raw_c = if s0 + top > step {
        s0 + top - step
    } else {
        1u32
    };
    if raw_c > 126u32 { 126u32 } else { raw_c }
}

#[kernel]
fn bfly_max16(mut x: f32) -> f32 {
    x = max(x, shfl_xor(x, 1u32));
    x = max(x, shfl_xor(x, 2u32));
    x = max(x, shfl_xor(x, 4u32));
    max(x, shfl_xor(x, 8u32))
}

#[kernel]
fn bfly_sum16(mut x: f32) -> f32 {
    x = x + shfl_xor(x, 1u32);
    x = x + shfl_xor(x, 2u32);
    x = x + shfl_xor(x, 4u32);
    x + shfl_xor(x, 8u32)
}

/// Quantizes rows into MLA INT4 or group-32 INT4 kept rows.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn scatter_int4(
    #[form(in_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U8>,
    rows: u32,
    groups: u32,
    #[build] in_form: &'static dyn Stored,
    #[build] rope: bool,
    #[build] interleaved: bool,
    #[build] mse_scale: u32,
    #[build] warp: bool,
) {
    if warp {
        let tg = gid() / 32u32;
        let l32 = gid() & 31u32;
        let in_b = tg < rows * groups;
        let r = if in_b { tg / groups } else { 0u32 };
        let g = if in_b { tg % groups } else { 0u32 };
        let dup = in_b
            && r + 1u32 < rows
            && slots[(r + 1u32) as u64] == slots[r as u64]
            && positions[(r + 1u32) as u64] == positions[r as u64];
        let active = in_b && !dup;
        let src_row = r as u64 * (groups as u64 * 32u64 + if rope { 64u64 } else { 0u64 });
        let v = if active {
            x[src_row + g as u64 * 32u64 + l32 as u64]
        } else {
            0.0f32
        };
        let n16 = bfly_max16(max(-v, 0.0f32));
        let h16 = bfly_max16(max(v, 0.0f32));
        let neg_lo = max(n16, shfl_xor(n16, 16u32));
        let hi = max(h16, shfl_xor(h16, 16u32));
        let raw = if neg_lo >= hi {
            max(neg_lo / 8.0f32, hi / 7.0f32)
        } else {
            -max(hi / 8.0f32, neg_lo / 7.0f32)
        };
        let mut s_bits = to_f16(raw);
        if mse_scale != 0u32 {
            let has_r = raw != 0.0f32;
            let r_safe = if has_r { raw } else { 1.0f32 };
            let n_cand = if mse_scale == 1u32 { 4u32 } else { 6u32 };
            let step_m = if mse_scale == 1u32 { 0.075f32 } else { 0.06f32 };
            let mut best_s = s_bits;
            let mut best_err = 1e30f32;
            for step in 0..n_cand {
                let cs_bits = to_f16(r_safe * (1.0f32 - step_m * step as f32));
                let csc = cs_bits.f16(0u32);
                let ok = csc != 0.0f32;
                let e16 = bfly_sum16(q4_sq(v, inv_or_zero(csc), csc));
                let err = e16 + shfl_xor(e16, 16u32);
                if ok && err < best_err {
                    best_err = err;
                    best_s = cs_bits;
                }
            }
            s_bits = if has_r { best_s } else { s_bits };
        }
        let inv = inv_or_zero(s_bits.f16(0u32));
        let q = q4_code(v, inv);
        let q_hi = shfl_xor(q as f32, 1u32) as u32;
        if active {
            let dst_row = kept_row(slots[r as u64], positions[r as u64]) as u64
                * (groups as u64 * 18u64 + if rope { 128u64 } else { 0u64 });
            let base = dst_row + g as u64 * if interleaved { 18u64 } else { 16u64 };
            let s_at = if interleaved {
                base
            } else {
                dst_row + groups as u64 * 16u64 + g as u64 * 2u64
            };
            let c_at = base + if interleaved { 2u64 } else { 0u64 };
            if l32 == 0u32 {
                out[s_at] = s_bits & 0xffu32;
                out[s_at + 1u64] = (s_bits >> 8u32) & 0xffu32;
            }
            if (l32 & 1u32) == 0u32 {
                out[c_at + (l32 >> 1u32) as u64] = (q & 0xfu32) | ((q_hi & 0xfu32) << 4u32);
            }
            if rope && l32 < 2u32 {
                let r_src = src_row + 512u64 + g as u64 * 4u64 + l32 as u64 * 2u64;
                let r_dst = dst_row + 288u64 + g as u64 * 8u64 + l32 as u64 * 4u64;
                let p = bf16_pair(x[r_src + 1u64], x[r_src]);
                for b in 0..4u32 {
                    out[r_dst + b as u64] = (p >> (b * 8u32)) & 0xffu32;
                }
            }
        }
        return;
    }
    if gid() >= rows * groups {
        return;
    }
    let r = gid() / groups;
    let g = gid() % groups;
    if r + 1u32 < rows
        && slots[(r + 1u32) as u64] == slots[r as u64]
        && positions[(r + 1u32) as u64] == positions[r as u64]
    {
        return;
    }
    let src_row = r as u64 * (groups as u64 * 32u64 + if rope { 64u64 } else { 0u64 });
    let dst_row = kept_row(slots[r as u64], positions[r as u64]) as u64
        * (groups as u64 * 18u64 + if rope { 128u64 } else { 0u64 });
    let lat_at = src_row + g as u64 * 32u64;
    let mut vals = [0.0f32; 32];
    let mut neg_lo = 0.0f32;
    let mut hi = 0.0f32;
    for j in 0..32u32 {
        let v = x[lat_at + j as u64];
        vals[j as usize] = v;
        neg_lo = max(neg_lo, -v);
        hi = max(hi, v);
    }
    let raw = if neg_lo >= hi {
        max(neg_lo / 8.0f32, hi / 7.0f32)
    } else {
        -max(hi / 8.0f32, neg_lo / 7.0f32)
    };
    let mut s_bits = to_f16(raw);
    if mse_scale != 0u32 && raw != 0.0f32 {
        let n_cand = if mse_scale == 1u32 { 4u32 } else { 6u32 };
        let step_m = if mse_scale == 1u32 { 0.075f32 } else { 0.06f32 };
        let mut best_s = s_bits;
        let mut best_err = 1e30f32;
        for step in 0..n_cand {
            let cs_bits = to_f16(raw * (1.0f32 - step_m * step as f32));
            let csc = cs_bits.f16(0u32);
            if csc != 0.0f32 {
                let cinv = 1.0f32 / csc;
                let mut err = 0.0f32;
                for j in 0..32u32 {
                    err = err + q4_sq(vals[j as usize], cinv, csc);
                }
                if err < best_err {
                    best_err = err;
                    best_s = cs_bits;
                }
            }
        }
        s_bits = best_s;
    }
    let inv = inv_or_zero(s_bits.f16(0u32));
    let base = dst_row + g as u64 * if interleaved { 18u64 } else { 16u64 };
    let s_at = if interleaved {
        base
    } else {
        dst_row + groups as u64 * 16u64 + g as u64 * 2u64
    };
    let c_at = base + if interleaved { 2u64 } else { 0u64 };
    out[s_at] = s_bits & 0xffu32;
    out[s_at + 1u64] = (s_bits >> 8u32) & 0xffu32;
    for j in 0..16u32 {
        let q0 = q4_code(vals[(j * 2u32) as usize], inv);
        let q1 = q4_code(vals[(j * 2u32 + 1u32) as usize], inv);
        out[c_at + j as u64] = (q0 & 0xfu32) | ((q1 & 0xfu32) << 4u32);
    }
    if rope {
        let r_src = src_row + 512u64 + g as u64 * 4u64;
        let r_dst = dst_row + 288u64 + g as u64 * 8u64;
        for w in 0..2u32 {
            let s = r_src + w as u64 * 2u64;
            let p = bf16_pair(x[s + 1u64], x[s]);
            for b in 0..4u32 {
                out[r_dst + w as u64 * 4u64 + b as u64] = (p >> (b * 8u32)) & 0xffu32;
            }
        }
    }
}

/// Quantizes rows into headless group-16 NVFP4 kept rows.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn scatter_nvfp4(
    #[form(in_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U8>,
    rows: u32,
    groups: u32,
    #[build] in_form: &'static dyn Stored,
    #[build] mse_scale: u32,
    #[build] warp: bool,
) {
    if warp {
        let tg = gid() / 16u32;
        let l16 = gid() & 15u32;
        let in_b = tg < rows * groups;
        let r = if in_b { tg / groups } else { 0u32 };
        let g = if in_b { tg % groups } else { 0u32 };
        let dup = in_b
            && r + 1u32 < rows
            && slots[(r + 1u32) as u64] == slots[r as u64]
            && positions[(r + 1u32) as u64] == positions[r as u64];
        let active = in_b && !dup;
        let v = if active {
            x[(r as u64 * groups as u64 + g as u64) * 16u64 + l16 as u64]
        } else {
            0.0f32
        };
        let av = max(v, -v);
        let mut s_bits = to_e4m3(bfly_max16(av) / 6.0f32);
        if mse_scale != 0u32 {
            let has_s = s_bits > 0u32;
            let s0 = if has_s { s_bits } else { 1u32 };
            let n_cand = if mse_scale == 1u32 { 5u32 } else { 7u32 };
            let top = if mse_scale == 1u32 { 1u32 } else { 2u32 };
            let mut best_s = s0;
            let mut best_err = 1e30f32;
            for step in 0..n_cand {
                let cand = nvfp4_cand(s0, top, step);
                let csc = cand.e4m3(0u32);
                let err = bfly_sum16(e2m1_sq(av, 1.0f32 / csc, csc));
                if err < best_err {
                    best_err = err;
                    best_s = cand;
                }
            }
            s_bits = if has_s { best_s } else { s_bits };
        }
        let inv = inv_or_zero(s_bits.e4m3(0u32));
        let q = to_e2m1(v * inv) & 0xfu32;
        let q_hi = shfl_xor(q as f32, 1u32) as u32;
        if active {
            let dst = kept_row(slots[r as u64], positions[r as u64]) as u64 * groups as u64 * 9u64
                + g as u64 * 9u64;
            if l16 == 0u32 {
                out[dst] = s_bits & 0xffu32;
            }
            if (l16 & 1u32) == 0u32 {
                out[dst + 1u64 + (l16 >> 1u32) as u64] = q | ((q_hi & 0xfu32) << 4u32);
            }
        }
        return;
    }
    if gid() >= rows * groups {
        return;
    }
    let r = gid() / groups;
    let g = gid() % groups;
    if r + 1u32 < rows
        && slots[(r + 1u32) as u64] == slots[r as u64]
        && positions[(r + 1u32) as u64] == positions[r as u64]
    {
        return;
    }
    let src = (r as u64 * groups as u64 + g as u64) * 16u64;
    let dst = kept_row(slots[r as u64], positions[r as u64]) as u64 * groups as u64 * 9u64
        + g as u64 * 9u64;
    let mut vals = [0.0f32; 16];
    let mut amax = 0.0f32;
    for j in 0..16u32 {
        let v = x[src + j as u64];
        vals[j as usize] = v;
        amax = max(amax, max(v, -v));
    }
    let mut s_bits = to_e4m3(amax / 6.0f32);
    if mse_scale != 0u32 && s_bits > 0u32 {
        let n_cand = if mse_scale == 1u32 { 5u32 } else { 7u32 };
        let top = if mse_scale == 1u32 { 1u32 } else { 2u32 };
        let mut best_s = s_bits;
        let mut best_err = 1e30f32;
        for step in 0..n_cand {
            let cand = nvfp4_cand(s_bits, top, step);
            let csc = cand.e4m3(0u32);
            let cinv = 1.0f32 / csc;
            let mut err = 0.0f32;
            for j in 0..16u32 {
                err = err + e2m1_sq(max(vals[j as usize], -vals[j as usize]), cinv, csc);
            }
            if err < best_err {
                best_err = err;
                best_s = cand;
            }
        }
        s_bits = best_s;
    }
    let inv = inv_or_zero(s_bits.e4m3(0u32));
    out[dst] = s_bits & 0xffu32;
    for j in 0..8u32 {
        let q0 = to_e2m1(vals[(j * 2u32) as usize] * inv);
        let q1 = to_e2m1(vals[(j * 2u32 + 1u32) as usize] * inv);
        out[dst + 1u64 + j as u64] = (q0 & 0xfu32) | ((q1 & 0xfu32) << 4u32);
    }
}

/// Kernel IR for INT4 quantized KV scatter.
pub fn scatter_int4_kernel(
    in_form: &'static dyn Stored,
    rope: bool,
    interleaved: bool,
    mse_scale: u32,
    warp: bool,
) -> Body {
    scatter_int4_ir(in_form, rope, interleaved, mse_scale, warp)
}

/// Kernel IR for NVFP4 group-16 quantized KV scatter.
pub fn scatter_nvfp4_kernel(in_form: &'static dyn Stored, mse_scale: u32, warp: bool) -> Body {
    scatter_nvfp4_ir(in_form, mse_scale, warp)
}
