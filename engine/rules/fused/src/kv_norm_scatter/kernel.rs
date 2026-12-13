//! IR kernel for norm, RoPE, and KV scatter.

use tessera_codegen::prelude::*;
use tessera_kernels::{spin, spin_inline};
use tessera_lower::form::Load as Stored;

pub(super) const WIDE: u32 = 4;
pub(super) const ROPE_NONE: u32 = 0;
pub(super) const ROPE_ADJ: u32 = 1;
pub(super) const ROPE_HALF: u32 = 2;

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
    let col2 = col + lanes * WIDE;
    let mut is_v = false;
    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    let mut o2 = 0.0f32;
    let mut o3 = 0.0f32;
    let mut r0 = 0.0f32;
    let mut r1 = 0.0f32;
    let mut r2 = 0.0f32;
    let mut r3 = 0.0f32;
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
            if out_quant != 0u32 {
                is_v = true;
                h = vh;
                if col < head_width {
                    let vv = v_in.load4(v_in_at + col as u64);
                    o0 = vv.x;
                    o1 = vv.y;
                    o2 = vv.z;
                    o3 = vv.w;
                }
                if CHUNKS == 2 && col2 < head_width {
                    let vv2 = v_in.load4(v_in_at + col2 as u64);
                    r0 = vv2.x;
                    r1 = vv2.y;
                    r2 = vv2.z;
                    r3 = vv2.w;
                }
            } else {
                let v_out_at = kept_row(slots[tok as u64], pos_u) as u64 * total_width as u64
                    + vh as u64 * head_width as u64;
                for c in 0u32..CHUNKS {
                    let cc = if c == 0u32 { col } else { col2 };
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
    if out_quant == 0u32 {
        if !is_q {
            out_at = kept_row(slots[tok as u64], pos_u) as u64 * total_width as u64
                + h as u64 * head_width as u64;
        }
    }

    let mut v = F32x4::new(0.0, 0.0, 0.0, 0.0);
    let mut v2 = F32x4::new(0.0, 0.0, 0.0, 0.0);
    let mut acc = 0.0f32;
    if WIDE == 1 {
        for i in (col..head_width).by(lanes) {
            let item = x[in_at + i as u64];
            acc += item * item;
        }
    }
    if CHUNKS > 0 {
        if !is_v {
            for c in 0u32..CHUNKS {
                let cc = if c == 0u32 { col } else { col2 };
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
                if c == 0u32 {
                    v = t;
                } else {
                    v2 = t;
                }
            }
        }
    }
    if CHUNKS == 0 && WIDE != 1 {
        for i in (col..head_width).by(lanes * WIDE) {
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
            let mut y0 = v.x * by;
            let mut y1 = v.y * by;
            let mut y2 = v.z * by;
            let mut y3 = v.w * by;
            let mut z0 = v2.x * by;
            let mut z1 = v2.y * by;
            let mut z2 = v2.z * by;
            let mut z3 = v2.w * by;
            if weighted {
                let zc = if zero_centered { 1.0f32 } else { 0.0f32 };
                for c in 0u32..CHUNKS {
                    let cc = if c == 0u32 { col } else { col2 };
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
                    if c == 0u32 {
                        y0 = y0 * (wt.x + zc);
                        y1 = y1 * (wt.y + zc);
                        y2 = y2 * (wt.z + zc);
                        y3 = y3 * (wt.w + zc);
                    } else {
                        z0 = z0 * (wt.x + zc);
                        z1 = z1 * (wt.y + zc);
                        z2 = z2 * (wt.z + zc);
                        z3 = z3 * (wt.w + zc);
                    }
                }
            }
            o0 = y0;
            o1 = y1;
            o2 = y2;
            o3 = y3;
            r0 = z0;
            r1 = z1;
            r2 = z2;
            r3 = z3;
            if rope_mode == ROPE_ADJ {
                let pos = pos_u as f32;
                for c in 0u32..CHUNKS {
                    let cc = if c == 0u32 { col } else { col2 };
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
                        if c == 0u32 {
                            o0 = y0 * c0 - y1 * s0;
                            o1 = y0 * s0 + y1 * c0;
                            o2 = y2 * c1 - y3 * s1;
                            o3 = y2 * s1 + y3 * c1;
                        } else {
                            r0 = z0 * c0 - z1 * s0;
                            r1 = z0 * s0 + z1 * c0;
                            r2 = z2 * c1 - z3 * s1;
                            r3 = z2 * s1 + z3 * c1;
                        }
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
                    if rope_xor > 0 {
                        let p0 = shfl_xor(y0, rope_xor);
                        let p1 = shfl_xor(y1, rope_xor);
                        let p2 = shfl_xor(y2, rope_xor);
                        let p3 = shfl_xor(y3, rope_xor);
                        if l < rope_xor * 2 {
                            let base_p = (l % rope_xor) * 4;
                            let sgn = if l < rope_xor { -1.0f32 } else { 1.0f32 };
                            let mut a = [0.0f32; 4];
                            for k in 0u32..4u32 {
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
                            o0 = y0 * cos(a[0]) + sgn * p0 * sin(a[0]);
                            o1 = y1 * cos(a[1]) + sgn * p1 * sin(a[1]);
                            o2 = y2 * cos(a[2]) + sgn * p2 * sin(a[2]);
                            o3 = y3 * cos(a[3]) + sgn * p3 * sin(a[3]);
                        }
                    } else {
                        if CHUNKS == 2 {
                            let base_p = l * 4;
                            let mut a = [0.0f32; 4];
                            for k in 0u32..4u32 {
                                let bk = base_p + k;
                                if bk < turned {
                                    a[k as usize] = pt * exp(step_ln * bk as f32);
                                }
                            }
                            o0 = y0 * cos(a[0]) - z0 * sin(a[0]);
                            o1 = y1 * cos(a[1]) - z1 * sin(a[1]);
                            o2 = y2 * cos(a[2]) - z2 * sin(a[2]);
                            o3 = y3 * cos(a[3]) - z3 * sin(a[3]);
                            r0 = y0 * sin(a[0]) + z0 * cos(a[0]);
                            r1 = y1 * sin(a[1]) + z1 * cos(a[1]);
                            r2 = y2 * sin(a[2]) + z2 * cos(a[2]);
                            r3 = y3 * sin(a[3]) + z3 * cos(a[3]);
                        }
                    }
                }
            }
        }
        if hadamard {
            let h0 = spin(o0, o1, o2, o3);
            o0 = h0.a;
            o1 = h0.b;
            o2 = h0.c;
            o3 = h0.d;
            if CHUNKS == 2 {
                let h1 = spin(r0, r1, r2, r3);
                r0 = h1.a;
                r1 = h1.b;
                r2 = h1.c;
                r3 = h1.d;
            }
        }
        if out_quant != 0u32 {
            if qkv {
                if is_q {
                    if col < head_width {
                        q_out.store4(q_out_at + col as u64, F32x4::new(o0, o1, o2, o3));
                    }
                    if CHUNKS == 2 && col2 < head_width {
                        q_out.store4(q_out_at + col2 as u64, F32x4::new(r0, r1, r2, r3));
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
                for c in 0u32..CHUNKS {
                    let a0 = if c == 0u32 { o0 } else { r0 };
                    let a1 = if c == 0u32 { o1 } else { r1 };
                    let a2 = if c == 0u32 { o2 } else { r2 };
                    let a3 = if c == 0u32 { o3 } else { r3 };
                    let col_c = if c == 0u32 { col } else { col2 };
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
                        sc = s_bits.f16(0u32);
                    } else {
                        s_bits = to_e4m3(max(neg_lo, hi) / 6.0f32);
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
            for c in 0u32..CHUNKS {
                let col_c = if c == 0u32 { col } else { col2 };
                if col_c < head_width {
                    let res = if c == 0u32 {
                        F32x4::new(o0, o1, o2, o3)
                    } else {
                        F32x4::new(r0, r1, r2, r3)
                    };
                    if qkv {
                        if k_plain {
                            q_out.store4(q_out_at + col_c as u64, res);
                        } else {
                            if is_q {
                                q_out.store4(q_out_at + col_c as u64, res);
                            } else {
                                if !dup {
                                    k_out.store4(out_at + col_c as u64, res);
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
        for i in (col..head_width).by(lanes * WIDE) {
            let s = x.load4(in_at + i as u64);
            let mut o = F32x4::new(s.x * by, s.y * by, s.z * by, s.w * by);
            if weighted {
                let wt = w.load4(i as u64);
                if zero_centered {
                    o.x += o.x * wt.x;
                    o.y += o.y * wt.y;
                    o.z += o.z * wt.z;
                    o.w += o.w * wt.w;
                } else {
                    o.x *= wt.x;
                    o.y *= wt.y;
                    o.z *= wt.z;
                    o.w *= wt.w;
                }
            }
            if !dup {
                out.store4(out_at + i as u64, o);
            }
        }
    }
}
