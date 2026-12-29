//! Quantization transcoding and SQNR evaluation for AX8860P LUT formats.

/// Canonical 16-level NF4 centroids on `[-1, 1]`.
pub(crate) const NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.09105004,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

/// Signal-to-quantization-noise ratio in decibels.
pub(crate) fn sqnr_db(reference: &[f32], approx: &[f32]) -> f32 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (r, a) in reference.iter().zip(approx.iter()) {
        let rf = f64::from(*r);
        let df = rf - f64::from(*a);
        sig += rf * rf;
        err += df * df;
    }
    if err == 0.0 {
        return f32::INFINITY;
    }
    (10.0 * (sig / err).log10()) as f32
}

fn nearest_index(val: f32, levels: &[f32; 16]) -> u8 {
    let mut best_i = 0u8;
    let mut best_d = f32::INFINITY;
    for (i, &lv) in levels.iter().enumerate() {
        let d = (val - lv).abs();
        if d < best_d {
            best_d = d;
            best_i = i as u8;
        }
    }
    best_i
}

/// Quantize `weights` into packed 4-bit LUT codes and group scales.
pub(crate) fn quant_lut4(
    weights: &[f32],
    levels: &[f32; 16],
    group_size: usize,
) -> (Vec<u8>, Vec<f32>) {
    let n_groups = weights.len().div_ceil(group_size);
    let mut scales = Vec::with_capacity(n_groups);
    let mut packed = vec![0u8; weights.len().div_ceil(2)];
    for g in 0..n_groups {
        let start = g * group_size;
        let end = (start + group_size).min(weights.len());
        let mut amax = 0.0f32;
        for &w in &weights[start..end] {
            amax = amax.max(w.abs());
        }
        scales.push(amax);
        let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        for (off, &w) in weights[start..end].iter().enumerate() {
            let idx = start + off;
            let code = nearest_index(w * inv, levels);
            let byte = &mut packed[idx / 2];
            if idx.is_multiple_of(2) {
                *byte |= code;
            } else {
                *byte |= code << 4;
            }
        }
    }
    (packed, scales)
}

/// Dequantize packed 4-bit LUT codes back into `f32`.
pub(crate) fn dequant_lut4(
    packed: &[u8],
    scales: &[f32],
    levels: &[f32; 16],
    count: usize,
    group_size: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let byte = packed[idx / 2];
        let code = if idx.is_multiple_of(2) {
            byte & 0x0f
        } else {
            byte >> 4
        };
        let scale = scales[idx / group_size];
        out.push(levels[code as usize] * scale);
    }
    out
}
