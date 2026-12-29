use super::codebooks::*;
use super::lut::DEFAULT_S4_LUT_FP8_E4M3;

#[test]
fn s4_fp8_matches() {
    let s4: [f32; 16] = [
        -8., -7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.,
    ];
    assert_eq!(pack_lut_fp8(&s4), DEFAULT_S4_LUT_FP8_E4M3);
}

#[test]
fn lm16_and_bpw() {
    let words = pack_lut_fp8(&LM16_LEVELS);
    assert_eq!(words[0] & 0xff, 0xb8);
    assert_eq!((words[7] >> 16) & 0xff, 0x38);
    assert!((bpw(NF4_DESC) - 4.0).abs() < 1e-6);
    assert!((bpw(LM16_DESC) - 4.0).abs() < 1e-6);
    assert!((bpw(OPTB_2BPW_DESC) - 2.0).abs() < 1e-6);
    assert!((bpw(VQ3_267BPW_DESC) - 8.0 / 3.0).abs() < 1e-5);
}
