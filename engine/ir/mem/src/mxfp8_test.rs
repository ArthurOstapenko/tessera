use crate::block::MXFP8;
use crate::form::{Bf16, F16, Form};
use crate::mxfp8::{pack_mxfp8_bf16, pack_mxfp8_f16, pack_mxfp8_f32, pack_mxfp8_scalar, widen_f16};

/// Every binary16 widens to the f16 form's value.
#[test]
fn widens_every_half() {
    for bits in 0u16..=u16::MAX {
        let (got, want) = (widen_f16(bits), F16.unpack(&bits.to_le_bytes(), 0));
        if want.is_nan() {
            assert!(got.is_nan(), "f16 {bits:#06x} expected NaN, got {got}");
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "f16 {bits:#06x}");
        }
    }
}

/// Zeros, subnormals, ties, overflow, Inf, NaN: same bytes as MXFP8.
#[test]
fn packs_like_mxfp8() {
    let mut mixed = std::array::from_fn(|i| ((i as f32) - 16.0) * 1.375);
    let special = [
        448.0,
        -448.0,
        0.5 / 512.0,
        1.5 / 512.0,
        7.5 / 512.0,
        1.0 / 64.0,
        f32::NAN,
        -0.0,
    ];
    mixed[..8].copy_from_slice(&special);
    let mut huge = [1.0e38f32; 32];
    huge[..3].copy_from_slice(&[-3.0e38, 0.0, f32::NAN]);
    let blocks = [
        [0.0; 32],
        [-0.0; 32],
        [f32::MAX; 32],
        [f32::INFINITY; 32],
        [f32::NAN; 32],
        mixed,
        huge,
    ];
    let flat: Vec<f32> = blocks.iter().flatten().copied().collect();
    let want = MXFP8.pack(&flat);
    let mut got = vec![0u8; want.len()];
    for (blk, dst) in blocks.iter().zip(got.as_chunks_mut::<33>().0) {
        pack_mxfp8_scalar(blk, dst);
    }
    assert_eq!(got, want);
    pack_mxfp8_f32(&flat, &mut got);
    assert_eq!(got, want);
    for half in [&Bf16 as &dyn Form, &F16] {
        let raw = half.pack(&flat);
        match half.name() {
            "bf16" => pack_mxfp8_bf16(&raw, &mut got),
            _ => pack_mxfp8_f16(&raw, &mut got),
        }
        assert_eq!(got, MXFP8.pack(&half.unpack_all(&raw)), "{}", half.name());
    }
}
