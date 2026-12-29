//! IR kernel for norm, RoPE, and KV scatter.

use tessera_codegen::prelude::*;
use tessera_kernels::{bent_flip, bent_flip_inline, spin, spin_inline};
use tessera_lower::form::Load as Stored;
use tessera_lower::{dequant_e2m1_mag, dequant_e2m1_mag_inline, q4_sq, q4_sq_inline};

pub(super) const WIDE: u32 = 4;
pub(super) const ROPE_NONE: u32 = 0;
pub(super) const ROPE_ADJ: u32 = 1;
pub(super) const ROPE_HALF: u32 = 2;
const MAX_CHUNKS: u32 = 4;
const MAX_VALS: usize = 16;

#[kernel]
fn quant_code(x: f32, #[build] out_quant: u32) -> u32 {
    if out_quant == 1u32 {
        clamp(x + 8.5f32, 0.0f32, 15.0f32) as u32
    } else {
        to_e2m1(x)
    }
}

/// Normalizes each head row, applies optional RoPE, writes cache.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub(super) fn kv_norm_scatter<const WIDE: u32, const CHUNKS: u32>(
    #[form(x_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mrope: Buf<U32>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(x_form)] q_in: Buf<Dyn>,
    #[form(x_form)] v_in: Buf<Dyn>,
    #[form(w_form)] q_w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    mut out_b: BufMut<U8>,
    #[form(out_form)] mut k_out: BufMut<Dyn>,
    mut k_out_b: BufMut<U8>,
    #[form(q_form)] mut q_out: BufMut<Dyn>,
    head_rows: u32,
    heads: u32,
    q_heads: u32,
    q_stride: u32,
    q_row_stride: u32,
    v_row_stride: u32,
    v_offset: u32,
    head_width: u32,
    total_width: u32,
    turned: u32,
    mrope_s1: u32,
    mrope_s2: u32,
    threshold: f32,
    eps: f32,
    step_ln: f32,
    q_scale: f32,
    #[build] lanes: u32,
    #[build] is_clip: bool,
    #[build] weighted: bool,
    #[build] zero_centered: bool,
    #[build] has_mrope: bool,
    #[build] qkv: bool,
    #[build] k_plain: bool,
    #[build] rope_mode: u32,
    #[build] rope_xor: u32,
    #[build] out_quant: u32,
    #[build] hadamard: bool,
    #[build] v_hadamard: bool,
    #[build] wht_block: u32,
    #[build] wht_rad: bool,
    #[build] mse_scale: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] q_form: &'static dyn Stored,
) {
    let hr = gid() / lanes;
    if hr >= head_rows {
        return;
    }
    let mut total_heads = heads;
    if qkv {
        total_heads = if k_plain {
            q_heads + heads
        } else {
            q_heads + heads * 2
        };
    }
    let tok = hr / total_heads;
    let slot_h = hr % total_heads;
    let pos_u = positions[tok as u64];
    // Only the last of repeated rows writes cache.
    let dup = tok + 1u32 < head_rows / total_heads
        && slots[(tok + 1u32) as u64] == slots[tok as u64]
        && positions[(tok + 1u32) as u64] == pos_u;
    let l = lane();
    let col = l * WIDE;
    let stride = lanes * WIDE;
    let mut is_v = false;
    let mut o = [0.0f32; MAX_VALS];
    let mut y = [0.0f32; MAX_VALS];
    let mut is_q = false;
    let mut h = slot_h;
    if qkv {
        let plain_start = if k_plain { q_heads } else { q_heads + heads };
        if slot_h >= plain_start {
            let vh = slot_h - plain_start;
            let v_in_at = if k_plain {
                tok as u64 * v_row_stride as u64 + v_offset as u64 + vh as u64 * head_width as u64
            } else {
                (tok * heads + vh) as u64 * head_width as u64
            };
            if out_quant != 0u32 || v_hadamard {
                is_v = true;
                h = vh;
                for c in (0u32..CHUNKS).unroll(MAX_CHUNKS) {
                    let cc = col + c * stride;
                    if cc < head_width {
                        let vv = v_in.load4(v_in_at + cc as u64);
                        let b = (c * 4u32) as usize;
                        o[b] = vv.x;
                        o[b + 1] = vv.y;
                        o[b + 2] = vv.z;
                        o[b + 3] = vv.w;
                    }
                }
            } else {
                let v_out_at = kept_row(slots[tok as u64], pos_u) as u64 * total_width as u64
                    + vh as u64 * head_width as u64;
                for c in (0u32..CHUNKS).unroll(MAX_CHUNKS) {
                    let cc = col + c * stride;
                    if cc < head_width && !dup {
                        let vv = v_in.load4(v_in_at + cc as u64);
                        out.store4(v_out_at + cc as u64, vv);
                    }
                }
                return;
            }
        }
    }
    let mut in_at = hr as u64 * head_width as u64;
    let mut q_out_at = in_at;
    if qkv {
        if !is_v {
            if k_plain {
                is_q = true;
                h = slot_h;
                in_at = tok as u64 * q_row_stride as u64 + h as u64 * q_stride as u64;
                q_out_at = (tok * q_heads + h) as u64 * head_width as u64;
            } else {
                if slot_h < q_heads {
                    is_q = true;
                    h = slot_h;
                    in_at = (tok * q_heads + h) as u64 * q_stride as u64;
                    q_out_at = (tok * q_heads + h) as u64 * head_width as u64;
                } else {
                    h = slot_h - q_heads;
                    in_at = (tok * heads + h) as u64 * head_width as u64;
                }
            }
        }
    }
    let mut out_at = 0u64;
    if out_quant == 0u32 && !is_q {
        out_at = kept_row(slots[tok as u64], pos_u) as u64 * total_width as u64
            + h as u64 * head_width as u64;
    }

    let mut acc = 0.0f32;
    if WIDE == 1 {
        for i in (col..head_width).by(lanes) {
            let item = x[in_at + i as u64];
            acc += item * item;
        }
    }
    if CHUNKS > 0 && !is_v {
        for c in (0u32..CHUNKS).unroll(MAX_CHUNKS) {
            let cc = col + c * stride;
            let mut t = F32x4::new(0.0, 0.0, 0.0, 0.0);
            if cc < head_width {
                if qkv {
                    if k_plain {
                        t = q_in.load4(in_at + cc as u64);
                    } else {
                        if is_q {
                            t = q_in.load4(in_at + cc as u64);
                        } else {
                            t = x.load4(in_at + cc as u64);
                        }
                    }
                } else {
                    t = x.load4(in_at + cc as u64);
                }
            }
            acc += (t.x * t.x + t.y * t.y) + (t.z * t.z + t.w * t.w);
            let b = (c * 4u32) as usize;
            y[b] = t.x;
            y[b + 1] = t.y;
            y[b + 2] = t.z;
            y[b + 3] = t.w;
        }
    }
    if CHUNKS == 0 && WIDE != 1 {
        for i in (col..head_width).by(stride) {
            let s = x.load4(in_at + i as u64);
            acc += (s.x * s.x + s.y * s.y) + (s.z * s.z + s.w * s.w);
        }
    }
    if !is_v {
        acc = sum32(acc);
    }
    let mut by = 1.0f32;
    if !is_v {
        if is_clip {
            if acc > 0.0 {
                let clipped = threshold / (1.0 / rsqrt(acc) + eps);
                if clipped < 1.0 {
                    by = clipped;
                }
            }
        } else {
            by = rsqrt(acc / head_width as f32 + eps);
        }
    }
    if WIDE == 1 {
        for i in (col..head_width).by(lanes) {
            let mut val = x[in_at + i as u64] * by;
            if weighted {
                let wt_i = w[i as u64];
                val = if zero_centered {
                    val + val * wt_i
                } else {
                    val * wt_i
                };
            }
            if !dup {
                out[out_at + i as u64] = val;
            }
        }
    }
    if CHUNKS > 0 {
        if !is_v {
            let zc = if zero_centered { 1.0f32 } else { 0.0f32 };
            for c in (0u32..CHUNKS).unroll(MAX_CHUNKS) {
                let b = (c * 4u32) as usize;
                let mut t0 = y[b] * by;
                let mut t1 = y[b + 1] * by;
                let mut t2 = y[b + 2] * by;
                let mut t3 = y[b + 3] * by;
                if weighted {
                    let cc = col + c * stride;
                    let mut wt = F32x4::new(0.0, 0.0, 0.0, 0.0);
                    if cc < head_width {
                        if qkv {
                            if k_plain {
                                wt = q_w.load4(cc as u64);
                            } else {
                                if is_q {
                                    wt = q_w.load4(cc as u64);
                                } else {
                                    wt = w.load4(cc as u64);
                                }
                            }
                        } else {
                            wt = w.load4(cc as u64);
                        }
                    }
                    t0 = t0 * (wt.x + zc);
                    t1 = t1 * (wt.y + zc);
                    t2 = t2 * (wt.z + zc);
                    t3 = t3 * (wt.w + zc);
                }
                if qkv {
                    if is_q {
                        t0 = t0 * q_scale;
                        t1 = t1 * q_scale;
                        t2 = t2 * q_scale;
                        t3 = t3 * q_scale;
                    }
                }
                y[b] = t0;
                y[b + 1] = t1;
                y[b + 2] = t2;
                y[b + 3] = t3;
                o[b] = t0;
                o[b + 1] = t1;
                o[b + 2] = t2;
                o[b + 3] = t3;
            }
            if rope_mode == ROPE_ADJ {
                let pos = pos_u as f32;
                for c in (0u32..CHUNKS).unroll(MAX_CHUNKS) {
                    let cc = col + c * stride;
                    if cc < head_width {
                        let p0 = (c * lanes + l) * 2;
                        let a0 = if p0 < turned {
                            pos * exp(step_ln * p0 as f32)
                        } else {
                            0.0f32
                        };
                        let a1 = if p0 + 1 < turned {
                            pos * exp(step_ln * (p0 + 1) as f32)
                        } else {
                            0.0f32
                        };
                        let c0 = cos(a0);
                        let s0 = sin(a0);
                        let c1 = cos(a1);
                        let s1 = sin(a1);
                        let b = (c * 4u32) as usize;
                        o[b] = y[b] * c0 - y[b + 1] * s0;
                        o[b + 1] = y[b] * s0 + y[b + 1] * c0;
                        o[b + 2] = y[b + 2] * c1 - y[b + 3] * s1;
                        o[b + 3] = y[b + 2] * s1 + y[b + 3] * c1;
                    }
                }
            } else {
                if rope_mode == ROPE_HALF {
                    let mut pt = pos_u as f32;
                    let mut ph = pt;
                    let mut pw = pt;
                    if has_mrope {
                        pt = mrope[(tok * 3) as u64] as f32;
                        ph = mrope[(tok * 3 + 1) as u64] as f32;
                        pw = mrope[(tok * 3 + 2) as u64] as f32;
                    }
                    if rope_xor > 0 && rope_xor < 32 {
                        let p0 = shfl_xor(y[0], rope_xor);
                        let p1 = shfl_xor(y[1], rope_xor);
                        let p2 = shfl_xor(y[2], rope_xor);
                        let p3 = shfl_xor(y[3], rope_xor);
                        if l < rope_xor * 2 {
                            let base_p = (l % rope_xor) * 4;
                            let sgn = if l < rope_xor { -1.0f32 } else { 1.0f32 };
                            let mut a = [0.0f32; 4];
                            for k in (0u32..4u32).unroll(4) {
                                let bk = base_p + k;
                                let mut ck = pt;
                                if has_mrope {
                                    if bk % 3 == 1 && bk < mrope_s1 * 3 {
                                        ck = ph;
                                    } else {
                                        if bk % 3 == 2 && bk < mrope_s2 * 3 {
                                            ck = pw;
                                        }
                                    }
                                }
                                if bk < turned {
                                    a[k as usize] = ck * exp(step_ln * bk as f32);
                                }
                            }
                            o[0] = y[0] * cos(a[0]) + sgn * p0 * sin(a[0]);
                            o[1] = y[1] * cos(a[1]) + sgn * p1 * sin(a[1]);
                            o[2] = y[2] * cos(a[2]) + sgn * p2 * sin(a[2]);
                            o[3] = y[3] * cos(a[3]) + sgn * p3 * sin(a[3]);
                        }
                    } else {
                        if (CHUNKS == 2 && rope_xor == 0) || (CHUNKS == 4 && rope_xor == 32) {
                            let base_p = l * 4;
                            for k in (0u32..4u32).unroll(4) {
                                let bk = base_p + k;
                                let idx = k as usize;
                                if bk < turned {
                                    let ang = pt * exp(step_ln * bk as f32);
                                    let cs = cos(ang);
                                    let sn = sin(ang);
                                    o[idx] = y[idx] * cs - y[4 + idx] * sn;
                                    o[4 + idx] = y[idx] * sn + y[4 + idx] * cs;
                                }
                            }
                        } else {
                            if CHUNKS == 4 && rope_xor == 0 {
                                for hc in (0u32..2u32).unroll(2) {
                                    let base_p = (hc * lanes + l) * 4u32;
                                    let lo = (hc * 4u32) as usize;
                                    let hi = ((hc + 2u32) * 4u32) as usize;
                                    for k in (0u32..4u32).unroll(4) {
                                        let bk = base_p + k;
                                        let idx = k as usize;
                                        if bk < turned {
                                            let ang = pt * exp(step_ln * bk as f32);
                                            let cs = cos(ang);
                                            let sn = sin(ang);
                                            o[lo + idx] = y[lo + idx] * cs - y[hi + idx] * sn;
                                            o[hi + idx] = y[lo + idx] * sn + y[hi + idx] * cs;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if hadamard {
            if !is_v || v_hadamard {
                if wht_block == 256u32 && CHUNKS == 2u32 {
                    if wht_rad {
                        let idx0 = l * 4u32;
                        let idx1 = idx0 + 128u32;
                        o[0] = bent_flip(o[0], idx0, 256u32);
                        o[1] = bent_flip(o[1], idx0 + 1u32, 256u32);
                        o[2] = bent_flip(o[2], idx0 + 2u32, 256u32);
                        o[3] = bent_flip(o[3], idx0 + 3u32, 256u32);
                        o[4] = bent_flip(o[4], idx1, 256u32);
                        o[5] = bent_flip(o[5], idx1 + 1u32, 256u32);
                        o[6] = bent_flip(o[6], idx1 + 2u32, 256u32);
                        o[7] = bent_flip(o[7], idx1 + 3u32, 256u32);
                    }
                    let h0 = spin(o[0], o[1], o[2], o[3]);
                    let h1 = spin(o[4], o[5], o[6], o[7]);
                    let r2 = rsqrt(2.0f32);
                    o[0] = (h0.a + h1.a) * r2;
                    o[1] = (h0.b + h1.b) * r2;
                    o[2] = (h0.c + h1.c) * r2;
                    o[3] = (h0.d + h1.d) * r2;
                    o[4] = (h0.a - h1.a) * r2;
                    o[5] = (h0.b - h1.b) * r2;
                    o[6] = (h0.c - h1.c) * r2;
                    o[7] = (h0.d - h1.d) * r2;
                    if wht_rad {
                        let idx0 = l * 4u32;
                        let idx1 = idx0 + 128u32;
                        o[0] = bent_flip(o[0], idx0, 256u32);
                        o[1] = bent_flip(o[1], idx0 + 1u32, 256u32);
                        o[2] = bent_flip(o[2], idx0 + 2u32, 256u32);
                        o[3] = bent_flip(o[3], idx0 + 3u32, 256u32);
                        o[4] = bent_flip(o[4], idx1, 256u32);
                        o[5] = bent_flip(o[5], idx1 + 1u32, 256u32);
                        o[6] = bent_flip(o[6], idx1 + 2u32, 256u32);
                        o[7] = bent_flip(o[7], idx1 + 3u32, 256u32);
                    }
                } else {
                    for c in (0u32..CHUNKS).unroll(MAX_CHUNKS) {
                        let b = (c * 4u32) as usize;
                        if wht_rad {
                            let idx = l * 4u32;
                            o[b] = bent_flip(o[b], idx, 128u32);
                            o[b + 1] = bent_flip(o[b + 1], idx + 1u32, 128u32);
                            o[b + 2] = bent_flip(o[b + 2], idx + 2u32, 128u32);
                            o[b + 3] = bent_flip(o[b + 3], idx + 3u32, 128u32);
                        }
                        let hs = spin(o[b], o[b + 1], o[b + 2], o[b + 3]);
                        let mut oa = hs.a;
                        let mut ob = hs.b;
                        let mut oc = hs.c;
                        let mut od = hs.d;
                        if wht_rad {
                            let idx = l * 4u32;
                            oa = bent_flip(oa, idx, 128u32);
                            ob = bent_flip(ob, idx + 1u32, 128u32);
                            oc = bent_flip(oc, idx + 2u32, 128u32);
                            od = bent_flip(od, idx + 3u32, 128u32);
                        }
                        o[b] = oa;
                        o[b + 1] = ob;
                        o[b + 2] = oc;
                        o[b + 3] = od;
                    }
                }
            }
        }
        if out_quant != 0u32 {
            if qkv {
                if is_q {
                    for c in (0u32..CHUNKS).unroll(MAX_CHUNKS) {
                        let cc = col + c * stride;
                        if cc < head_width {
                            let b = (c * 4u32) as usize;
                            q_out.store4(
                                q_out_at + cc as u64,
                                F32x4::new(o[b], o[b + 1], o[b + 2], o[b + 3]),
                            );
                        }
                    }
                }
            }
            if !is_q {
                let row_id = kept_row(slots[tok as u64], pos_u) as u64;
                let g_elems = if out_quant == 1u32 { 32u32 } else { 16u32 };
                let g_bytes = if out_quant == 1u32 { 18u32 } else { 9u32 };
                let s_bytes = if out_quant == 1u32 { 2u64 } else { 1u64 };
                let sub = if out_quant == 1u32 {
                    l & 7u32
                } else {
                    l & 3u32
                };
                let row_b = row_id * ((total_width / g_elems) * g_bytes) as u64
                    + h as u64 * ((head_width / g_elems) * g_bytes) as u64;
                for c in (0u32..CHUNKS).unroll(MAX_CHUNKS) {
                    let b = (c * 4u32) as usize;
                    let a0 = o[b];
                    let a1 = o[b + 1];
                    let a2 = o[b + 2];
                    let a3 = o[b + 3];
                    let col_c = col + c * stride;
                    let mut neg_lo = max(0.0f32, max(max(-a0, -a1), max(-a2, -a3)));
                    let mut hi = max(0.0f32, max(max(a0, a1), max(a2, a3)));
                    neg_lo = max(neg_lo, shfl_xor(neg_lo, 1u32));
                    neg_lo = max(neg_lo, shfl_xor(neg_lo, 2u32));
                    hi = max(hi, shfl_xor(hi, 1u32));
                    hi = max(hi, shfl_xor(hi, 2u32));
                    let mut s_bits = 0u32;
                    let mut sc = 0.0f32;
                    if out_quant == 1u32 {
                        neg_lo = max(neg_lo, shfl_xor(neg_lo, 4u32));
                        hi = max(hi, shfl_xor(hi, 4u32));
                        let raw = if neg_lo >= hi {
                            max(neg_lo / 8.0f32, hi / 7.0f32)
                        } else {
                            -max(hi / 8.0f32, neg_lo / 7.0f32)
                        };
                        s_bits = to_f16(raw);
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
                                let cinv = if ok { 1.0f32 / csc } else { 0.0f32 };
                                let mut err = (q4_sq(a0, cinv, csc) + q4_sq(a1, cinv, csc))
                                    + (q4_sq(a2, cinv, csc) + q4_sq(a3, cinv, csc));
                                err = err + shfl_xor(err, 1u32);
                                err = err + shfl_xor(err, 2u32);
                                err = err + shfl_xor(err, 4u32);
                                if ok && err < best_err {
                                    best_err = err;
                                    best_s = cs_bits;
                                }
                            }
                            if has_r {
                                s_bits = best_s;
                            }
                        }
                        sc = s_bits.f16(0u32);
                    } else {
                        s_bits = to_e4m3(max(neg_lo, hi) / 6.0f32);
                        if mse_scale != 0u32 {
                            let has_s = s_bits > 0u32;
                            let s0 = if has_s { s_bits } else { 1u32 };
                            let n_cand = if mse_scale == 1u32 { 5u32 } else { 7u32 };
                            let top = if mse_scale == 1u32 { 1u32 } else { 2u32 };
                            let aa0 = max(a0, -a0);
                            let aa1 = max(a1, -a1);
                            let aa2 = max(a2, -a2);
                            let aa3 = max(a3, -a3);
                            let mut best_s = s0;
                            let mut best_err = 1e30f32;
                            for step in 0..n_cand {
                                let raw_c = if s0 + top > step {
                                    s0 + top - step
                                } else {
                                    1u32
                                };
                                let cand = if raw_c > 126u32 { 126u32 } else { raw_c };
                                let csc = cand.e4m3(0u32);
                                let cinv = 1.0f32 / csc;
                                let d0 = aa0 - dequant_e2m1_mag(to_e2m1(aa0 * cinv)) * csc;
                                let d1 = aa1 - dequant_e2m1_mag(to_e2m1(aa1 * cinv)) * csc;
                                let d2 = aa2 - dequant_e2m1_mag(to_e2m1(aa2 * cinv)) * csc;
                                let d3 = aa3 - dequant_e2m1_mag(to_e2m1(aa3 * cinv)) * csc;
                                let mut err = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
                                err = err + shfl_xor(err, 1u32);
                                err = err + shfl_xor(err, 2u32);
                                if err < best_err {
                                    best_err = err;
                                    best_s = cand;
                                }
                            }
                            if has_s {
                                s_bits = best_s;
                            }
                        }
                        sc = s_bits.e4m3(0u32);
                    }
                    let inv = if sc == 0.0f32 { 0.0f32 } else { 1.0f32 / sc };
                    if col_c < head_width && !dup {
                        let dst_g = row_b + (col_c / g_elems) as u64 * g_bytes as u64;
                        let b0 = (quant_code(a0 * inv, out_quant) & 0xfu32)
                            | ((quant_code(a1 * inv, out_quant) & 0xfu32) << 4u32);
                        let b1 = (quant_code(a2 * inv, out_quant) & 0xfu32)
                            | ((quant_code(a3 * inv, out_quant) & 0xfu32) << 4u32);
                        let nib = dst_g + s_bytes + (sub * 2u32) as u64;
                        let mut to_k = false;
                        if qkv {
                            if !k_plain {
                                if !is_v {
                                    to_k = true;
                                    if sub == 0u32 {
                                        k_out_b[dst_g] = s_bits & 0xffu32;
                                        if out_quant == 1u32 {
                                            k_out_b[dst_g + 1u64] = (s_bits >> 8u32) & 0xffu32;
                                        }
                                    }
                                    k_out_b[nib] = b0;
                                    k_out_b[nib + 1u64] = b1;
                                }
                            }
                        }
                        if !to_k {
                            if sub == 0u32 {
                                out_b[dst_g] = s_bits & 0xffu32;
                                if out_quant == 1u32 {
                                    out_b[dst_g + 1u64] = (s_bits >> 8u32) & 0xffu32;
                                }
                            }
                            out_b[nib] = b0;
                            out_b[nib + 1u64] = b1;
                        }
                    }
                }
            }
        } else {
            for c in (0u32..CHUNKS).unroll(MAX_CHUNKS) {
                let col_c = col + c * stride;
                if col_c < head_width {
                    let b = (c * 4u32) as usize;
                    let res = F32x4::new(o[b], o[b + 1], o[b + 2], o[b + 3]);
                    if qkv {
                        if k_plain {
                            q_out.store4(q_out_at + col_c as u64, res);
                        } else {
                            if is_q {
                                q_out.store4(q_out_at + col_c as u64, res);
                            } else {
                                if is_v {
                                    if !dup {
                                        out.store4(out_at + col_c as u64, res);
                                    }
                                } else {
                                    if !dup {
                                        k_out.store4(out_at + col_c as u64, res);
                                    }
                                }
                            }
                        }
                    } else {
                        if !dup {
                            out.store4(out_at + col_c as u64, res);
                        }
                    }
                }
            }
        }
    }
    if CHUNKS == 0 && WIDE != 1 {
        for i in (col..head_width).by(stride) {
            let s = x.load4(in_at + i as u64);
            let mut v_out = F32x4::new(s.x * by, s.y * by, s.z * by, s.w * by);
            if weighted {
                let wt = w.load4(i as u64);
                if zero_centered {
                    v_out.x += v_out.x * wt.x;
                    v_out.y += v_out.y * wt.y;
                    v_out.z += v_out.z * wt.z;
                    v_out.w += v_out.w * wt.w;
                } else {
                    v_out.x *= wt.x;
                    v_out.y *= wt.y;
                    v_out.z *= wt.z;
                    v_out.w *= wt.w;
                }
            }
            if !dup {
                out.store4(out_at + i as u64, v_out);
            }
        }
    }
}
