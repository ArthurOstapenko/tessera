use super::codebooks::LM16_LEVELS;
use super::transcode::*;

#[test]
fn lut4_roundtrip() {
    let mut w = vec![0.0f32; 256];
    for (i, slot) in w.iter_mut().enumerate() {
        *slot = ((i as f32) - 128.0) / 100.0;
    }
    let (p_nf4, s_nf4) = quant_lut4(&w, &NF4_LEVELS, 128);
    let r_nf4 = dequant_lut4(&p_nf4, &s_nf4, &NF4_LEVELS, w.len(), 128);
    assert!(sqnr_db(&w, &r_nf4) > 20.0);

    let (p_lm, s_lm) = quant_lut4(&w, &LM16_LEVELS, 128);
    let r_lm = dequant_lut4(&p_lm, &s_lm, &LM16_LEVELS, w.len(), 128);
    assert!(sqnr_db(&w, &r_lm) > 20.0);
}
