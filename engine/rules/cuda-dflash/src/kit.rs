//! Shared helpers and tensor-core gates for DFlash CUDA rules.

use tessera_composites::dflash_bridge::{Kind, is_w_fp8, is_w_int4};
pub(crate) use tessera_composites::dflash_bridge::{flag_bf16, flag_bytes, form_bf16};
pub(crate) use tessera_lower::plan_target;

/// Checks grid-thread u32 bounds and per-dimension upper limits.
pub(crate) fn grid_bounds_ok(
    grid_x: usize,
    threads: usize,
    counts: &[usize],
    max_count: usize,
) -> bool {
    grid_x > 0
        && grid_x
            .checked_mul(threads)
            .and_then(|t| u32::try_from(t).ok())
            .is_some()
        && counts.iter().all(|&v| v <= max_count)
}

pub const ENTRIES: [&str; 9] = [
    "cuda_dflash_codes",
    "cuda_dflash_rms",
    "cuda_dflash_gate",
    "cuda_dflash_refine_gate",
    "cuda_dflash_out",
    "cuda_dflash_gather_pred",
    "cuda_dflash_refine_norm",
    "cuda_dflash_dot",
    "cuda_dflash_gather_dot",
];

pub(crate) fn tc_entry(kind: Kind, flags: u8) -> &'static str {
    match kind {
        Kind::Dot => "cuda_dflash_dot_tc",
        Kind::GatherDot if is_w_fp8(flags) => "cuda_dflash_gdot_f8tc",
        Kind::GatherDot => "cuda_dflash_gdot_tc",
        _ => ENTRIES[kind as usize],
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TcLimits {
    pub dot_tc: bool,
    pub min_m: usize,
    pub min_n: usize,
    pub min_out: usize,
    pub i4_min_m: usize,
    pub i4_min_ctas: usize,
}

pub(crate) fn tc_eligible(kind: Kind, flags: u8, dims: [usize; 5], lim: TcLimits) -> bool {
    let [b, m, n, k, _] = dims;
    if !lim.dot_tc
        || !matches!(kind, Kind::Dot | Kind::GatherDot)
        || !flag_bf16(flags, 0)
        || k < 128
    {
        return false;
    }
    if flag_bf16(flags, 1) {
        m >= lim.min_m
            && n >= lim.min_n
            && b.saturating_mul(m).saturating_mul(n) >= lim.min_out
            && k.is_multiple_of(8)
    } else if kind == Kind::GatherDot && (is_w_int4(flags) || is_w_fp8(flags)) {
        let ctas = b
            .saturating_mul(m.div_ceil(16))
            .saturating_mul(n.div_ceil(8));
        let k_align = if is_w_fp8(flags) { 128 } else { 32 };
        m >= lim.i4_min_m && ctas >= lim.i4_min_ctas && k.is_multiple_of(k_align)
    } else {
        false
    }
}
