//! AX8860P weight LUT and SDMA hfm_dec descriptor helpers.

pub(crate) const CONV_CFG_SIZE: usize = 460;
pub(crate) const CONV_WEIGHT_LUT0_OFF: usize = 0x154;

pub(crate) const SDMA_CFG_SIZE: usize = 376;
pub(crate) const SDMA_HFM_DEC_EN_OFF: usize = 0x0bf;
pub(crate) const SDMA_HFM_FETCH_EN_OFF: usize = 0x0c0;
pub(crate) const SDMA_HFM_FP8_FLAG_OFF: usize = 0x0d8;
pub(crate) const SDMA_HFM_NUM_TOTAL_OFF: usize = 0x0dc;

/// Default signed 4-bit BF16 LUT words from axnn.
pub(crate) const DEFAULT_S4_LUT_BF16: [u32; 8] = [
    0xc0e0_c100,
    0xc0a0_c0c0,
    0xc040_c080,
    0xbf80_c000,
    0x3f80_0000,
    0x4040_4000,
    0x40a0_4080,
    0x40e0_40c0,
];

/// Default signed 4-bit FP8 E4M3 LUT words from axnn.
pub(crate) const DEFAULT_S4_LUT_FP8_E4M3: [u32; 8] = [
    0x00ce_00d0,
    0x00ca_00cc,
    0x00c4_00c8,
    0x00b8_00c0,
    0x0038_0000,
    0x0044_0040,
    0x004a_0048,
    0x004e_004c,
];

/// NF4 x8 codebook packed as FP8 E4M3.
pub(crate) const NF4_LUT_FP8_E4M3: [u32; 8] = [
    0x00cb_00d0,
    0x00c5_00c8,
    0x00bc_00c1,
    0x0000_00b4,
    0x003a_0032,
    0x0043_0040,
    0x0049_0046,
    0x0050_004c,
];

/// Lloyd-Max 16-level codebook packed as FP8 E4M3.
pub(crate) const LM16_LUT_FP8_E4M3: [u32; 8] = [
    0x00cc_00d0,
    0x00c5_00c9,
    0x00bd_00c2,
    0x00ab_00b8,
    0x0037_0029,
    0x0042_003d,
    0x0049_0045,
    0x0050_004c,
];

fn pack_bf16_pair(lo_f: f32, hi_f: f32) -> u32 {
    let encode = |x: f32| -> u32 {
        let bits = x.to_bits();
        let lsb = (bits >> 16) & 1;
        bits.wrapping_add(0x7fff + lsb) >> 16
    };
    encode(lo_f) | (encode(hi_f) << 16)
}

/// Pack 16 f32 entries into 8 BF16 LUT words.
pub(crate) fn pack_lut_bf16(vals: &[f32; 16]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = pack_bf16_pair(vals[2 * i], vals[2 * i + 1]);
    }
    out
}

/// Replace every 32-byte `needle` LUT sequence inside `blob`.
pub(crate) fn patch_conv_lut(blob: &mut [u8], needle: &[u32; 8], replacement: &[u32; 8]) -> usize {
    let mut pat = [0u8; 32];
    let mut rep = [0u8; 32];
    for i in 0..8 {
        pat[4 * i..4 * i + 4].copy_from_slice(&needle[i].to_le_bytes());
        rep[4 * i..4 * i + 4].copy_from_slice(&replacement[i].to_le_bytes());
    }
    let mut count = 0usize;
    let mut pos = 0usize;
    while pos + 32 <= blob.len() {
        if blob[pos..pos + 32] == pat {
            blob[pos..pos + 32].copy_from_slice(&rep);
            count += 1;
            pos += 32;
        } else {
            pos += 4;
        }
    }
    count
}

/// Patch `hfm_dec` fields inside a 376-byte `npu_sdma_cfg_t`.
pub(crate) fn patch_sdma_hfm(
    desc: &mut [u8],
    fetch_en: bool,
    dec_en: bool,
    fp8_flag: bool,
    num_total: u32,
) {
    assert_eq!(
        desc.len(),
        SDMA_CFG_SIZE,
        "expected 376-byte npu_sdma_cfg_t"
    );
    desc[SDMA_HFM_DEC_EN_OFF] = u8::from(dec_en);
    desc[SDMA_HFM_FETCH_EN_OFF] = u8::from(fetch_en);
    desc[SDMA_HFM_FP8_FLAG_OFF] = u8::from(fp8_flag);
    desc[SDMA_HFM_NUM_TOTAL_OFF..SDMA_HFM_NUM_TOTAL_OFF + 4]
        .copy_from_slice(&num_total.to_le_bytes());
}
