use crate::form::Form;
use crate::ple::{
    FP8_ROW4_BF16, FP8_ROW64_BF16, FP8_ROW96_BF16, FP8_ROW128_BF16, PleRowFormat, fp8_row_dim,
    fp8_row_form,
};
use tessera_graph::Bf16;

#[test]
fn fp8_row_bf16_exact() {
    assert_eq!(FP8_ROW96_BF16.bytes(4096 * 6144), 25_690_112);
    assert_eq!(
        (FP8_ROW96_BF16.offset(6144), FP8_ROW96_BF16.elements(6272)),
        (6272, 6144)
    );
    assert_eq!(fp8_row_form(96).and_then(fp8_row_dim), Some(96));
    assert_eq!(
        (
            FP8_ROW4_BF16.bytes(4),
            FP8_ROW64_BF16.bytes(64),
            FP8_ROW128_BF16.bytes(128)
        ),
        (6, 66, 130)
    );
    let fmt = PleRowFormat::Fp8RowScale { stride: 128 };
    let mut want = vec![0.0f32; 96];
    for sc in [-1.5f32, -0.001_953_125, -0.0, 0.0, 1e-20, 0.075, 1.0, 42.0] {
        let sb = Bf16::from(sc).0.to_le_bytes();
        for base in [0u8, 96, 160] {
            let mut raw = [0u8; 98];
            for (i, dst) in raw[..96].iter_mut().enumerate() {
                *dst = base.wrapping_add(i as u8);
            }
            raw[96..98].copy_from_slice(&sb);
            fmt.decode(96, &raw, 1.0, &mut want);
            let got = FP8_ROW96_BF16.unpack_all(&raw);
            for i in 0..96 {
                let (a, b, c) = (want[i], got[i], FP8_ROW96_BF16.unpack(&raw, i));
                assert!(if a.is_nan() {
                    b.is_nan() && c.is_nan()
                } else {
                    a.to_bits() == b.to_bits() && a.to_bits() == c.to_bits()
                });
            }
        }
    }
    let zeros = FP8_ROW96_BF16.unpack_all(&FP8_ROW96_BF16.pack(&[0.0; 96]));
    assert!(zeros.iter().all(|&x| x == 0.0));
    let tiny = FP8_ROW4_BF16.unpack_all(&FP8_ROW4_BF16.pack(&[1e-45; 4]));
    assert!(tiny.iter().all(|x| x.is_finite()));
}
