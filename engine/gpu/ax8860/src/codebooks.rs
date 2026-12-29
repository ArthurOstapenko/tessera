//! Verified AX8860P codebook layouts and FP8 E4M3 LUT packing.

/// Descriptor for a hardware LUT quantization format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LutFormat {
    pub name: &'static str,
    pub bits_num: u16,
    pub bits_den: u16,
    pub lut_entries: u16,
    pub group_size: u16,
    pub elem_bytes: u8,
}

/// 4-bit NF4 codebook in `CONV weight_lut0..7` (FP8 E4M3).
pub(crate) const NF4_DESC: LutFormat = LutFormat {
    name: "nf4_fp8",
    bits_num: 4,
    bits_den: 1,
    lut_entries: 16,
    group_size: 128,
    elem_bytes: 1,
};

/// 4-bit Lloyd-Max Gaussian codebook in `CONV weight_lut0..7`.
pub(crate) const LM16_DESC: LutFormat = LutFormat {
    name: "lm16_fp8",
    bits_num: 4,
    bits_den: 1,
    lut_entries: 16,
    group_size: 128,
    elem_bytes: 1,
};

/// OptB 2.0 bpw layout (W4A8 + 256-entry U16 LUT).
pub(crate) const OPTB_2BPW_DESC: LutFormat = LutFormat {
    name: "optb_2bpw",
    bits_num: 2,
    bits_den: 1,
    lut_entries: 256,
    group_size: 128,
    elem_bytes: 2,
};

/// VQ3 2.67 bpw layout (256-entry U16 LUT).
pub(crate) const VQ3_267BPW_DESC: LutFormat = LutFormat {
    name: "vq3_267bpw",
    bits_num: 8,
    bits_den: 3,
    lut_entries: 256,
    group_size: 128,
    elem_bytes: 2,
};

/// 16-level Lloyd-Max Gaussian centroids scaled to unit peak.
pub(crate) const LM16_LEVELS: [f32; 16] = [
    -1.0000, -0.7523, -0.5944, -0.4682, -0.3596, -0.2610, -0.1684, -0.0802, 0.0802, 0.1684, 0.2610,
    0.3596, 0.4682, 0.5944, 0.7523, 1.0000,
];

/// Encode f32 to finite FP8 E4M3 (bias 7).
pub(crate) fn encode_fp8_e4m3(x: f32) -> u8 {
    let sign = u8::from(x.is_sign_negative()) << 7;
    let mag = x.abs();
    if mag == 0.0 || mag.is_nan() {
        return 0;
    }
    if mag >= 448.0 {
        return sign | 0x7e;
    }
    let exp_unbiased = mag.log2().floor() as i32;
    let mut exp = exp_unbiased + 7;
    if exp <= 0 {
        let mant = (mag * 512.0).round() as u32;
        return sign | (mant.min(7) as u8);
    }
    let scaled = mag * 2.0f32.powi(-exp_unbiased);
    let mut mant = ((scaled - 1.0) * 8.0).round() as i32;
    if mant >= 8 {
        mant = 0;
        exp += 1;
    }
    if exp >= 15 && mant >= 7 {
        return sign | 0x7e;
    }
    sign | ((exp as u8) << 3) | (mant as u8)
}

/// Pack 16 f32 entries as low-byte FP8 E4M3 words.
pub(crate) fn pack_lut_fp8(vals: &[f32; 16]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for (i, slot) in out.iter_mut().enumerate() {
        let lo = encode_fp8_e4m3(vals[2 * i]) as u32;
        let hi = encode_fp8_e4m3(vals[2 * i + 1]) as u32;
        *slot = lo | (hi << 16);
    }
    out
}

/// Effective weight bits per parameter.
pub(crate) fn bpw(fmt: LutFormat) -> f32 {
    fmt.bits_num as f32 / fmt.bits_den as f32
}
