//! Ideogram 4.6 tap permutation tests.
use super::ideogram46::{permute_bytes, permute_cols};

#[test]
fn permutes_taps() {
    // Two rows of `(h_dim=2, taps=3)` become `(taps, h_dim)`.
    let src: Vec<u32> = (0..12).collect();
    let want = [0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11];
    assert_eq!(permute_cols(&src, 6, 3).unwrap(), want);
    assert!(permute_cols(&src, 6, 4).is_err());
    assert!(permute_cols(&src[..10], 6, 3).is_err());
    assert!(permute_bytes(&[0u8; 12], 6, 3, 3).is_err());
}
