use super::{CodebookOrder, Selector, f16_to_f32};

fn pack_tables(pred: &[u16], succ: &[u16], order: CodebookOrder) -> Vec<u8> {
    let (a, b) = match order {
        CodebookOrder::PredFirst => (pred, succ),
        CodebookOrder::SuccFirst => (succ, pred),
    };
    let mut out = Vec::with_capacity((a.len() + b.len()) * 2);
    for &v in a.iter().chain(b.iter()) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn f16_edge_cases() {
    assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc100), -2.5);
    assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
    assert_eq!(f16_to_f32(0x8001), -(2.0f32.powi(-24)));
    assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2.0f32.powi(-24));
    assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
    assert!(f16_to_f32(0x7e00).is_nan());
    assert!(f16_to_f32(0x7c01).is_nan());
}

#[test]
fn chain_overrides_argmax() {
    const H1: u16 = 0x3c00;
    const HN1: u16 = 0xbc00;
    let mut pred = vec![0u16; 6 * 4];
    let mut succ = vec![0u16; 6 * 4];
    // Align anchor 0 with 1, and 1 with 4.
    pred[0] = H1;
    succ[4] = H1;
    pred[4 + 1] = H1;
    succ[4 * 4 + 1] = H1;
    pred[2 * 4 + 2] = H1;
    succ[3 * 4 + 2] = H1;
    succ[2 * 4] = HN1;

    // Row 0 is the anchor slot and is skipped.
    let proj = vec![
        99.0, 99.0, 99.0, 99.0, 4.0, 0.0, 0.0, 0.0, 0.0, 4.0, 4.0, 0.0,
    ];
    let cands = [2, 1, 3, 4];
    let scores = [10.0, 9.0, 10.0, 9.0];

    for order in [CodebookOrder::PredFirst, CodebookOrder::SuccFirst] {
        let bytes = pack_tables(&pred, &succ, order);
        let sel = Selector::from_bytes(&bytes, 4, order).unwrap();
        assert_eq!((sel.vocab(), sel.rank()), (6, 4));
        let chosen = sel
            .select_chain(0, &proj, &cands, &scores, (2, 2), 0)
            .unwrap();
        assert_eq!(chosen, vec![1, 4]);
    }
}

#[test]
fn oob_candidate_fallback() {
    let pred = vec![0x3c00u16; 4 * 2];
    let succ = vec![0x3c00u16; 4 * 2];
    let sel = Selector::from_bytes(
        &pack_tables(&pred, &succ, CodebookOrder::PredFirst),
        2,
        CodebookOrder::PredFirst,
    )
    .unwrap();
    let proj = [1.0f32; 4];

    // Slot 0 skips OOB candidates and slot 1 falls back.
    let chosen = sel
        .select_chain(
            0,
            &proj,
            &[-1, 99, 2, 4, -5, 100],
            &[9.0, 8.0, 1.0, 5.0, 4.0, 3.0],
            (2, 3),
            7,
        )
        .unwrap();
    assert_eq!(chosen, vec![2, 7]);

    // Out-of-range anchor falls back to base scores.
    let deg = sel
        .select_chain(999, &proj, &[1, 3, 0, 2], &[2.0, 5.0, 4.0, 1.0], (2, 2), 7)
        .unwrap();
    assert_eq!(deg, vec![3, 0]);
}

#[test]
fn mismatch_fails_loudly() {
    assert!(Selector::from_bytes(&[0u8; 16], 0, CodebookOrder::PredFirst).is_err());
    assert!(Selector::from_bytes(&[], 4, CodebookOrder::PredFirst).is_err());
    assert!(Selector::from_bytes(&[0u8; 18], 4, CodebookOrder::PredFirst).is_err());

    let sel = Selector::from_bytes(&[0u8; 32], 4, CodebookOrder::PredFirst).unwrap();
    let proj = [0.0f32; 8];
    assert!(
        sel.select_chain(0, &[0.0; 16], &[0, 1], &[1.0, 0.5], (1, 2), 0)
            .is_err()
    );
    assert!(
        sel.select_chain(0, &[0.0; 6], &[0, 1], &[1.0, 0.5], (1, 2), 0)
            .is_err()
    );
    assert!(
        sel.select_chain(0, &proj, &[0], &[1.0, 0.5], (1, 2), 0)
            .is_err()
    );
    assert!(
        sel.select_chain(0, &proj, &[0, 1], &[1.0], (1, 2), 0)
            .is_err()
    );
}
