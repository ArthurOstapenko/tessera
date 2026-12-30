//! Pruning thresholds, scratch sizing, and launch counts for NVFP4 indexing.

pub(crate) fn auto_cols(chip: &str, ctopk: usize) -> usize {
    let sm120 = chip.starts_with("sm_120");
    let base = if sm120 { 262_144 } else { 65_536 };
    if ctopk > 0 {
        (ctopk * if sm120 { 640 } else { 320 }).max(base)
    } else {
        base
    }
}

pub(crate) fn min_cols(ctopk: usize) -> usize {
    if ctopk > 0 { ctopk * 8 + 8192 } else { 4096 }
}

pub(crate) fn cert_u64(seqs: usize, max_cols: usize, wp_u64: usize, fused_ctas: usize) -> usize {
    let np = max_cols / 64;
    let nsp = np / 4;
    let hdr = (seqs + 1).div_ceil(2);
    let pad = (wp_u64 + hdr).next_multiple_of(2) - wp_u64;
    let sp_stride = nsp.next_multiple_of(64);
    pad + seqs * (np + nsp) * 20 + fused_ctas * 8 * sp_stride
}

pub(crate) fn build_ctas(seqs: usize, max_cols: usize, fused_ctas: usize) -> usize {
    (seqs * (max_cols / 64).div_ceil(16))
        .min(fused_ctas * 4)
        .max(1)
}
