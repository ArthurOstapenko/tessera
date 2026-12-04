//! IR kernel for norm, RoPE, and KV scatter.

use tessera_codegen::prelude::*;
use tessera_lower::form::Load as Stored;

pub(super) const WIDE: u32 = 4;
pub(super) const ROPE_NONE: u32 = 0;
pub(super) const ROPE_ADJ: u32 = 1;
pub(super) const ROPE_HALF: u32 = 2;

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
    #[form(out_form)] mut k_out: BufMut<Dyn>,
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
    let l = lane();
    let col = l * WIDE;
    let col2 = col + lanes * WIDE;
    if qkv {
        let plain_start = if k_plain { q_heads } else { q_heads + heads };
        if slot_h >= plain_start {
            let vh = slot_h - plain_start;
            let v_in_at = if k_plain {
                tok as u64 * v_row_stride as u64 + v_offset as u64 + vh as u64 * head_width as u64
            } else {
                (tok * heads + vh) as u64 * head_width as u64
            };
            let v_out_at = kept_row(slots[tok as u64], pos_u) as u64 * total_width as u64
                + vh as u64 * head_width as u64;
            if col < head_width {
                let vv = v_in.load4(v_in_at + col as u64);
                out.store4(v_out_at + col as u64, vv);
            }
            if CHUNKS == 2 {
                if col2 < head_width {
                    let vv2 = v_in.load4(v_in_at + col2 as u64);
                    out.store4(v_out_at + col2 as u64, vv2);
                }
            }
            return;
        }
    }
    let mut is_q = false;
    let mut h = slot_h;
    let mut in_at = hr as u64 * head_width as u64;
    let mut q_out_at = in_at;
    if qkv {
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
    let mut out_at = 0u64;
    if !is_q {
        out_at = kept_row(slots[tok as u64], pos_u) as u64 * total_width as u64
            + h as u64 * head_width as u64;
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
        if col < head_width {
            if qkv {
                if k_plain {
                    v = q_in.load4(in_at + col as u64);
                } else {
                    if is_q {
                        v = q_in.load4(in_at + col as u64);
                    } else {
                        v = x.load4(in_at + col as u64);
                    }
                }
            } else {
                v = x.load4(in_at + col as u64);
            }
        }
        acc = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        if CHUNKS == 2 {
            if col2 < head_width {
                if qkv {
                    if k_plain {
                        v2 = q_in.load4(in_at + col2 as u64);
                    } else {
                        if is_q {
                            v2 = q_in.load4(in_at + col2 as u64);
                        } else {
                            v2 = x.load4(in_at + col2 as u64);
                        }
                    }
                } else {
                    v2 = x.load4(in_at + col2 as u64);
                }
            }
            acc += (v2.x * v2.x + v2.y * v2.y) + (v2.z * v2.z + v2.w * v2.w);
        }
    }
    if CHUNKS == 0 && WIDE != 1 {
        for i in (col..head_width).by(lanes * WIDE) {
            let s = x.load4(in_at + i as u64);
            acc += (s.x * s.x + s.y * s.y) + (s.z * s.z + s.w * s.w);
        }
    }
    acc = sum32(acc);
    let mut by = 1.0f32;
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
            out[out_at + i as u64] = val;
        }
    }
    if CHUNKS > 0 {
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
            let mut wt = F32x4::new(0.0, 0.0, 0.0, 0.0);
            let mut wt2 = F32x4::new(0.0, 0.0, 0.0, 0.0);
            if col < head_width {
                if qkv {
                    if k_plain {
                        wt = q_w.load4(col as u64);
                    } else {
                        if is_q {
                            wt = q_w.load4(col as u64);
                        } else {
                            wt = w.load4(col as u64);
                        }
                    }
                } else {
                    wt = w.load4(col as u64);
                }
            }
            if CHUNKS == 2 && col2 < head_width {
                if qkv {
                    if k_plain {
                        wt2 = q_w.load4(col2 as u64);
                    } else {
                        if is_q {
                            wt2 = q_w.load4(col2 as u64);
                        } else {
                            wt2 = w.load4(col2 as u64);
                        }
                    }
                } else {
                    wt2 = w.load4(col2 as u64);
                }
            }
            y0 = y0 * (wt.x + zc);
            y1 = y1 * (wt.y + zc);
            y2 = y2 * (wt.z + zc);
            y3 = y3 * (wt.w + zc);
            if CHUNKS == 2 {
                z0 = z0 * (wt2.x + zc);
                z1 = z1 * (wt2.y + zc);
                z2 = z2 * (wt2.z + zc);
                z3 = z3 * (wt2.w + zc);
            }
        }
        let mut o0 = y0;
        let mut o1 = y1;
        let mut o2 = y2;
        let mut o3 = y3;
        let mut r0 = z0;
        let mut r1 = z1;
        let mut r2 = z2;
        let mut r3 = z3;
        if rope_mode == ROPE_ADJ {
            let pos = pos_u as f32;
            if col < head_width {
                let p0 = l * 2;
                let a0 = if p0 < turned {
                    pos * exp(step_ln * p0 as f32)
                } else {
                    0.0f32
                };
                let p1 = p0 + 1;
                let a1 = if p1 < turned {
                    pos * exp(step_ln * p1 as f32)
                } else {
                    0.0f32
                };
                o0 = y0 * cos(a0) - y1 * sin(a0);
                o1 = y0 * sin(a0) + y1 * cos(a0);
                o2 = y2 * cos(a1) - y3 * sin(a1);
                o3 = y2 * sin(a1) + y3 * cos(a1);
            }
            if CHUNKS == 2 {
                if col2 < head_width {
                    let q0 = (lanes + l) * 2;
                    let b0 = if q0 < turned {
                        pos * exp(step_ln * q0 as f32)
                    } else {
                        0.0f32
                    };
                    let q1 = q0 + 1;
                    let b1 = if q1 < turned {
                        pos * exp(step_ln * q1 as f32)
                    } else {
                        0.0f32
                    };
                    r0 = z0 * cos(b0) - z1 * sin(b0);
                    r1 = z0 * sin(b0) + z1 * cos(b0);
                    r2 = z2 * cos(b1) - z3 * sin(b1);
                    r3 = z2 * sin(b1) + z3 * cos(b1);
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
                        let mut c0 = pt;
                        let mut c1 = pt;
                        let mut c2 = pt;
                        let mut c3 = pt;
                        if has_mrope {
                            let b0 = base_p;
                            if b0 % 3 == 1 && b0 < mrope_s1 * 3 {
                                c0 = ph;
                            } else {
                                if b0 % 3 == 2 && b0 < mrope_s2 * 3 {
                                    c0 = pw;
                                }
                            }
                            let b1 = base_p + 1;
                            if b1 % 3 == 1 && b1 < mrope_s1 * 3 {
                                c1 = ph;
                            } else {
                                if b1 % 3 == 2 && b1 < mrope_s2 * 3 {
                                    c1 = pw;
                                }
                            }
                            let b2 = base_p + 2;
                            if b2 % 3 == 1 && b2 < mrope_s1 * 3 {
                                c2 = ph;
                            } else {
                                if b2 % 3 == 2 && b2 < mrope_s2 * 3 {
                                    c2 = pw;
                                }
                            }
                            let b3 = base_p + 3;
                            if b3 % 3 == 1 && b3 < mrope_s1 * 3 {
                                c3 = ph;
                            } else {
                                if b3 % 3 == 2 && b3 < mrope_s2 * 3 {
                                    c3 = pw;
                                }
                            }
                        }
                        let a0 = if base_p < turned {
                            c0 * exp(step_ln * base_p as f32)
                        } else {
                            0.0f32
                        };
                        let a1 = if base_p + 1 < turned {
                            c1 * exp(step_ln * (base_p + 1) as f32)
                        } else {
                            0.0f32
                        };
                        let a2 = if base_p + 2 < turned {
                            c2 * exp(step_ln * (base_p + 2) as f32)
                        } else {
                            0.0f32
                        };
                        let a3 = if base_p + 3 < turned {
                            c3 * exp(step_ln * (base_p + 3) as f32)
                        } else {
                            0.0f32
                        };
                        o0 = y0 * cos(a0) + sgn * p0 * sin(a0);
                        o1 = y1 * cos(a1) + sgn * p1 * sin(a1);
                        o2 = y2 * cos(a2) + sgn * p2 * sin(a2);
                        o3 = y3 * cos(a3) + sgn * p3 * sin(a3);
                    }
                } else {
                    if CHUNKS == 2 {
                        let base_p = l * 4;
                        let a0 = if base_p < turned {
                            pt * exp(step_ln * base_p as f32)
                        } else {
                            0.0f32
                        };
                        let a1 = if base_p + 1 < turned {
                            pt * exp(step_ln * (base_p + 1) as f32)
                        } else {
                            0.0f32
                        };
                        let a2 = if base_p + 2 < turned {
                            pt * exp(step_ln * (base_p + 2) as f32)
                        } else {
                            0.0f32
                        };
                        let a3 = if base_p + 3 < turned {
                            pt * exp(step_ln * (base_p + 3) as f32)
                        } else {
                            0.0f32
                        };
                        o0 = y0 * cos(a0) - z0 * sin(a0);
                        o1 = y1 * cos(a1) - z1 * sin(a1);
                        o2 = y2 * cos(a2) - z2 * sin(a2);
                        o3 = y3 * cos(a3) - z3 * sin(a3);
                        r0 = y0 * sin(a0) + z0 * cos(a0);
                        r1 = y1 * sin(a1) + z1 * cos(a1);
                        r2 = y2 * sin(a2) + z2 * cos(a2);
                        r3 = y3 * sin(a3) + z3 * cos(a3);
                    }
                }
            }
        }
        if col < head_width {
            let res = F32x4::new(o0, o1, o2, o3);
            if qkv {
                if k_plain {
                    q_out.store4(q_out_at + col as u64, res);
                } else {
                    if is_q {
                        q_out.store4(q_out_at + col as u64, res);
                    } else {
                        k_out.store4(out_at + col as u64, res);
                    }
                }
            } else {
                out.store4(out_at + col as u64, res);
            }
        }
        if CHUNKS == 2 {
            if col2 < head_width {
                let res2 = F32x4::new(r0, r1, r2, r3);
                if qkv {
                    if k_plain {
                        q_out.store4(q_out_at + col2 as u64, res2);
                    } else {
                        if is_q {
                            q_out.store4(q_out_at + col2 as u64, res2);
                        } else {
                            k_out.store4(out_at + col2 as u64, res2);
                        }
                    }
                } else {
                    out.store4(out_at + col2 as u64, res2);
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
            out.store4(out_at + i as u64, o);
        }
    }
}
