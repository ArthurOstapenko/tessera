use super::*;

#[test]
fn lanczos_and_row_breaks() {
    // Uniform image remains uniform under Lanczos resampling.
    let out = resize_lanczos(&vec![123u8; 64 * 48 * 3], 64, 48, 32, 32);
    assert!(out.len() == 32 * 32 * 3 && out.iter().all(|&b| b == 123));

    // Row-break interleaving.
    let (mut emb, mut spans) = (Vec::new(), Vec::new());
    let raw = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    append_chunk_embeds(&[(2, 2)], &raw, 2, Some(&[9.0, 9.0]), &mut emb, &mut spans);
    assert_eq!(
        emb,
        [1.0, 2.0, 3.0, 4.0, 9.0, 9.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.0]
    );
    assert_eq!(spans, [(6, 0, 2, 2, 3)]);
}
