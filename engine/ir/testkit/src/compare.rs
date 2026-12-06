/// Largest absolute element-wise difference. Panics on NaN.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut most = 0.0f32;
    let mut nan = false;
    for (x, y) in a.iter().zip(b) {
        // Equal infinities subtract to NaN.
        let d = if x == y { 0.0 } else { (x - y).abs() };
        nan |= d.is_nan();
        most = most.max(d);
    }
    if nan {
        let at = a
            .iter()
            .zip(b)
            .position(|(x, y)| x != y && (x - y).is_nan());
        let i = at.expect("a NaN difference");
        panic!("element {i}: {} against {}", a[i], b[i]);
    }
    most
}

/// Cosine similarity, or 1.0 when both vectors are zero.
pub fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = [0.0f32; 8];
    let mut na = [0.0f32; 8];
    let mut nb = [0.0f32; 8];
    let (a8, a_rem) = a.as_chunks::<8>();
    let (b8, b_rem) = b.as_chunks::<8>();
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            dot[i] += x[i] * y[i];
            na[i] += x[i] * x[i];
            nb[i] += y[i] * y[i];
        }
    }
    let mut d: f32 = dot.into_iter().sum();
    let mut sa: f32 = na.into_iter().sum();
    let mut sb: f32 = nb.into_iter().sum();
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        d += x * y;
        sa += x * x;
        sb += y * y;
    }
    if sa == 0.0 && sb == 0.0 {
        return 1.0;
    }
    // Rounding can push an exact match just past 1.0.
    (d / (sa.sqrt() * sb.sqrt())).clamp(-1.0, 1.0)
}

/// The index of a row's largest entry.
pub fn argmax(row: &[f32]) -> usize {
    let mut best_val = *row.first().expect("argmax of empty row");
    let mut best_idx = 0usize;
    let (chunks, rem) = row.as_chunks::<16>();
    for (ci, c) in chunks.iter().enumerate() {
        let mut all_lt = true;
        for &v in c {
            all_lt &= v < best_val;
        }
        if !all_lt {
            let base = ci * 16;
            for (j, &v) in c.iter().enumerate() {
                if v.total_cmp(&best_val).is_ge() {
                    best_val = v;
                    best_idx = base + j;
                }
            }
        }
    }
    let base = chunks.len() * 16;
    for (j, &v) in rem.iter().enumerate() {
        if v.total_cmp(&best_val).is_ge() {
            best_val = v;
            best_idx = base + j;
        }
    }
    best_idx
}
