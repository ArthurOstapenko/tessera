use super::lut::*;

#[test]
fn s4_bf16_matches() {
    let s4: [f32; 16] = [
        -8., -7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.,
    ];
    assert_eq!(pack_lut_bf16(&s4), DEFAULT_S4_LUT_BF16);
}

#[test]
fn patch_helpers() {
    let mut buf = vec![0u8; CONV_CFG_SIZE];
    for (i, word) in DEFAULT_S4_LUT_FP8_E4M3.iter().enumerate() {
        let off = CONV_WEIGHT_LUT0_OFF + 4 * i;
        buf[off..off + 4].copy_from_slice(&word.to_le_bytes());
    }
    assert_eq!(
        patch_conv_lut(&mut buf, &DEFAULT_S4_LUT_FP8_E4M3, &NF4_LUT_FP8_E4M3),
        1
    );
    assert_eq!(
        patch_conv_lut(&mut buf, &DEFAULT_S4_LUT_FP8_E4M3, &NF4_LUT_FP8_E4M3),
        0
    );
    assert_eq!(
        patch_conv_lut(&mut buf, &NF4_LUT_FP8_E4M3, &LM16_LUT_FP8_E4M3),
        1
    );
    let mut desc = vec![0u8; SDMA_CFG_SIZE];
    patch_sdma_hfm(&mut desc, true, true, false, 65536);
    assert_eq!(desc[SDMA_HFM_DEC_EN_OFF], 1);
    assert_eq!(desc[SDMA_HFM_FETCH_EN_OFF], 1);
    assert_eq!(
        u32::from_le_bytes(
            desc[SDMA_HFM_NUM_TOTAL_OFF..SDMA_HFM_NUM_TOTAL_OFF + 4]
                .try_into()
                .unwrap()
        ),
        65536
    );
}
