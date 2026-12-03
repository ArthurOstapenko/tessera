//! Fast MXFP8 block packers from bf16, f16 and f32 rows.

/// Branchless IEEE binary16 to f32 widening, matching `F16::to_f32`.
#[inline(always)]
pub fn widen_f16(raw: u16) -> f32 {
    let sign = u32::from(raw & 0x8000) << 16;
    let mag = u32::from(raw & 0x7FFF);
    let inf = if mag >= 0x7C00 { 0x7F80_0000u32 } else { 0 };
    f32::from_bits(sign | (mag << 13) | inf) * f32::from_bits(0x7780_0000)
}

/// Branchless OCP E4M3 encoding, bit-exact with `E4M3::from`.
#[inline(always)]
fn encode_e4m3(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let mag = bits & 0x7FFF_FFFF;
    let odd = (mag >> 20) & 1;
    let norm = mag.wrapping_add(0xC407_FFFF).wrapping_add(odd) >> 20;
    let sub = f32::from_bits(mag).mul_add(512.0, 8_388_608.0).to_bits() - 0x4B00_0000;
    let code = if mag < 0x3C80_0000 {
        sub
    } else if mag < 0x43E0_0000 {
        norm
    } else if mag <= 0x7F80_0000 {
        0x7E
    } else {
        0x7F
    };
    sign | (code as u8)
}

/// Rounding-up OCP E8M0 exponent, bit-exact with `E8M0::from`.
#[inline(always)]
fn encode_e8m0(x: f32) -> u8 {
    if x.is_nan() {
        return 0xFF;
    }
    let bits = x.abs().to_bits();
    let exp = (bits >> 23) as i32;
    let man = bits & 0x7F_FFFF;
    (exp + i32::from(man != 0)).clamp(0, 254) as u8
}

/// Packs one 32-element MXFP8 block directly into `dst`.
#[inline(always)]
pub fn pack_mxfp8_scalar(vals: &[f32; 32], dst: &mut [u8; 33]) {
    let mut top = 0.0f32;
    for &v in vals {
        top = top.max(v.abs());
    }
    let e8m0 = encode_e8m0(top / 448.0);
    dst[0] = e8m0;
    if (1..=253).contains(&e8m0) {
        let inv = f32::from_bits((254 - u32::from(e8m0)) << 23);
        for (o, &v) in dst[1..].iter_mut().zip(vals) {
            *o = encode_e4m3(v * inv);
        }
    } else {
        let stored = f32::from_bits(u32::from(e8m0) << 23);
        for (o, &v) in dst[1..].iter_mut().zip(vals) {
            let scaled = if stored == 0.0 { 0.0 } else { v / stored };
            *o = encode_e4m3(scaled);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::encode_e8m0;
    use std::arch::aarch64::*;

    /// Widens four IEEE binary16 values in `h` into f32 lanes.
    #[inline(always)]
    unsafe fn widen_f16_x4(h: uint16x4_t) -> float32x4_t {
        // SAFETY: aarch64 always supports NEON vector instructions.
        unsafe {
            let u = vmovl_u16(h);
            let sign = vandq_u32(vshlq_n_u32::<16>(u), vdupq_n_u32(0x8000_0000));
            let mag = vandq_u32(u, vdupq_n_u32(0x7FFF));
            let inf = vandq_u32(
                vcgeq_u32(mag, vdupq_n_u32(0x7C00)),
                vdupq_n_u32(0x7F80_0000),
            );
            let bits = vorrq_u32(vorrq_u32(sign, vshlq_n_u32::<13>(mag)), inf);
            vmulq_f32(
                vreinterpretq_f32_u32(bits),
                vdupq_n_f32(f32::from_bits(0x7780_0000)),
            )
        }
    }

    /// Encodes four f32 lanes to OCP E4M3 codes.
    #[inline(always)]
    unsafe fn encode_e4m3_x4(v: float32x4_t) -> uint32x4_t {
        // SAFETY: aarch64 always supports NEON vector instructions.
        unsafe {
            let bits = vreinterpretq_u32_f32(v);
            let sign = vandq_u32(vshrq_n_u32::<24>(bits), vdupq_n_u32(0x80));
            let mag = vandq_u32(bits, vdupq_n_u32(0x7FFF_FFFF));
            let odd = vandq_u32(vshrq_n_u32::<20>(mag), vdupq_n_u32(1));
            let norm = vshrq_n_u32::<20>(vaddq_u32(vaddq_u32(mag, vdupq_n_u32(0xC407_FFFF)), odd));
            let sub_f = vfmaq_f32(
                vdupq_n_f32(8_388_608.0),
                vreinterpretq_f32_u32(mag),
                vdupq_n_f32(512.0),
            );
            let sub = vsubq_u32(vreinterpretq_u32_f32(sub_f), vdupq_n_u32(0x4B00_0000));
            let is_sub = vcltq_u32(mag, vdupq_n_u32(0x3C80_0000));
            let code = vbslq_u32(is_sub, sub, norm);
            let is_sat = vcgeq_u32(mag, vdupq_n_u32(0x43E0_0000));
            let is_nan = vcgtq_u32(mag, vdupq_n_u32(0x7F80_0000));
            let over = vsubq_u32(vdupq_n_u32(0x7E), is_nan);
            vorrq_u32(sign, vbslq_u32(is_sat, over, code))
        }
    }

    /// Packs four u32-lane E4M3 vectors into 16 contiguous bytes.
    #[inline(always)]
    unsafe fn store_16(vecs: [uint32x4_t; 4], out: *mut u8) {
        // SAFETY: caller provides 16 writable bytes at `out`.
        unsafe {
            let a = vuzp1q_u16(
                vreinterpretq_u16_u32(vecs[0]),
                vreinterpretq_u16_u32(vecs[1]),
            );
            let b = vuzp1q_u16(
                vreinterpretq_u16_u32(vecs[2]),
                vreinterpretq_u16_u32(vecs[3]),
            );
            let bytes = vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
            vst1q_u8(out, bytes);
        }
    }

    /// Packs eight f32x4 vectors directly into one 33-byte MXFP8 block.
    #[inline(always)]
    unsafe fn pack_vecs(v: [float32x4_t; 8], dst: &mut [u8; 33]) {
        // SAFETY: `dst` has 32 bytes after the scale.
        unsafe {
            let m0 = vmaxnmq_f32(vabsq_f32(v[0]), vabsq_f32(v[1]));
            let m1 = vmaxnmq_f32(vabsq_f32(v[2]), vabsq_f32(v[3]));
            let m2 = vmaxnmq_f32(vabsq_f32(v[4]), vabsq_f32(v[5]));
            let m3 = vmaxnmq_f32(vabsq_f32(v[6]), vabsq_f32(v[7]));
            let m01 = vmaxnmq_f32(m0, m1);
            let m23 = vmaxnmq_f32(m2, m3);
            let top = vmaxnmvq_f32(vmaxnmq_f32(m01, m23)).max(0.0);
            let e8m0 = encode_e8m0(top / 448.0);
            dst[0] = e8m0;
            let s = if (1..=253).contains(&e8m0) {
                let inv = vdupq_n_f32(f32::from_bits((254 - u32::from(e8m0)) << 23));
                v.map(|x| vmulq_f32(x, inv))
            } else if e8m0 == 0 {
                [vdupq_n_f32(0.0); 8]
            } else {
                let st = vdupq_n_f32(f32::from_bits(u32::from(e8m0) << 23));
                v.map(|x| vdivq_f32(x, st))
            };
            let p = dst.as_mut_ptr().add(1);
            store_16(std::array::from_fn(|i| encode_e4m3_x4(s[i])), p);
            store_16(std::array::from_fn(|i| encode_e4m3_x4(s[i + 4])), p.add(16));
        }
    }

    pub(super) fn pack_bf16_block(raw: &[u8; 64], dst: &mut [u8; 33]) {
        // SAFETY: `raw` holds 32 little-endian u16 values.
        unsafe {
            let p = raw.as_ptr().cast::<u16>();
            let h: [uint16x8_t; 4] = std::array::from_fn(|i| vld1q_u16(p.add(i * 8)));
            let v = std::array::from_fn(|i| {
                if i % 2 == 0 {
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h[i / 2])))
                } else {
                    vreinterpretq_f32_u32(vshll_high_n_u16::<16>(h[i / 2]))
                }
            });
            pack_vecs(v, dst);
        }
    }

    pub(super) fn pack_f16_block(raw: &[u8; 64], dst: &mut [u8; 33]) {
        // SAFETY: `raw` holds 32 little-endian u16 values.
        unsafe {
            let p = raw.as_ptr().cast::<u16>();
            let h: [uint16x8_t; 4] = std::array::from_fn(|i| vld1q_u16(p.add(i * 8)));
            let v = std::array::from_fn(|i| {
                let half = if i % 2 == 0 {
                    vget_low_u16(h[i / 2])
                } else {
                    vget_high_u16(h[i / 2])
                };
                widen_f16_x4(half)
            });
            pack_vecs(v, dst);
        }
    }

    pub(super) fn pack_f32_block(vals: &[f32; 32], dst: &mut [u8; 33]) {
        // SAFETY: `vals` holds 32 contiguous f32 values.
        unsafe {
            let p = vals.as_ptr();
            let v = std::array::from_fn(|i| vld1q_f32(p.add(i * 4)));
            pack_vecs(v, dst);
        }
    }
}

/// Packs bf16 `raw` bytes into 33-byte MXFP8 blocks of `out`.
pub fn pack_mxfp8_bf16(raw: &[u8], out: &mut [u8]) {
    let (blocks, _) = out.as_chunks_mut::<33>();
    for (dst, chunk) in blocks.iter_mut().zip(raw.as_chunks::<64>().0) {
        #[cfg(target_arch = "aarch64")]
        neon::pack_bf16_block(chunk, dst);
        #[cfg(not(target_arch = "aarch64"))]
        pack_mxfp8_scalar(&std::array::from_fn(|i| bf16_at(chunk, i)), dst);
    }
}

/// Packs f16 `raw` bytes into 33-byte MXFP8 blocks of `out`.
pub fn pack_mxfp8_f16(raw: &[u8], out: &mut [u8]) {
    let (blocks, _) = out.as_chunks_mut::<33>();
    for (dst, chunk) in blocks.iter_mut().zip(raw.as_chunks::<64>().0) {
        #[cfg(target_arch = "aarch64")]
        neon::pack_f16_block(chunk, dst);
        #[cfg(not(target_arch = "aarch64"))]
        pack_mxfp8_scalar(&std::array::from_fn(|i| widen_f16(half_at(chunk, i))), dst);
    }
}

/// Packs f32 `vals` into 33-byte MXFP8 blocks of `out`.
pub fn pack_mxfp8_f32(vals: &[f32], out: &mut [u8]) {
    let (blocks, _) = out.as_chunks_mut::<33>();
    for (dst, chunk) in blocks.iter_mut().zip(vals.as_chunks::<32>().0) {
        #[cfg(target_arch = "aarch64")]
        neon::pack_f32_block(chunk, dst);
        #[cfg(not(target_arch = "aarch64"))]
        pack_mxfp8_scalar(chunk, dst);
    }
}

/// Little-endian half `i` of `chunk`.
#[cfg(not(target_arch = "aarch64"))]
fn half_at(chunk: &[u8; 64], i: usize) -> u16 {
    u16::from_le_bytes([chunk[2 * i], chunk[2 * i + 1]])
}

/// bf16 `i` of `chunk`, widened.
#[cfg(not(target_arch = "aarch64"))]
fn bf16_at(chunk: &[u8; 64], i: usize) -> f32 {
    f32::from_bits(u32::from(half_at(chunk, i)) << 16)
}
