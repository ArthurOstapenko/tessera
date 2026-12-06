//! Shared batch drafting helpers for `SpecLen`.

/// Pads `v` to `filled` by repeating its last item.
pub fn pad_tail<T: Copy>(v: &mut Vec<T>, filled: usize) {
    if let Some(&last) = v.last() {
        v.resize(filled, last);
    }
}

/// Extracts `width` floats at `col_off` from each strided row.
pub fn take_cols(
    src: &[f32],
    rows: usize,
    stride: usize,
    col_off: usize,
    width: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        let lo = r * stride + col_off;
        out.extend_from_slice(&src[lo..lo + width]);
    }
    out
}

/// Top-1 softmax log-probability over `k` descending logits for `row`.
pub fn row_lp(vals: &[f32], row: usize, k: usize) -> f32 {
    let slice = &vals[row * k..(row + 1) * k];
    let best = slice[0];
    if !best.is_finite() {
        return f32::NAN;
    }
    let mut sum = 0.0f32;
    for &v in slice {
        sum += (v - best).exp();
    }
    if sum > 0.0 { -sum.ln() } else { f32::NAN }
}
