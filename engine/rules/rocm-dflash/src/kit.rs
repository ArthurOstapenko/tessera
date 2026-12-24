//! Launch geometry and WMMA gating for ROCm DFlash bridge kernels.

use tessera_composites::dflash_bridge::{
    BridgeCore, Kind, Matched, check_bridge_bounds, flag_bf16, is_w_int4,
};
use tessera_lower::{Launch, Load, Shape, Step};

macro_rules! bridge_names {
    ($($s:literal),+ $(,)?) => { [$(concat!("rocm_dflash_", $s)),+] };
}

/// LDS bytes for double-buffered 16x16x128 RDNA WMMA.
pub(crate) const TC_SMEM: usize = 16_384;

/// Kernel names exposed by the ROCm DFlash bridge lowering rule.
pub const ENTRIES: [&str; 9] = bridge_names!(
    "codes",
    "rms",
    "gate",
    "refine_gate",
    "out",
    "gather_pred",
    "refine_norm",
    "dot",
    "gather_dot",
);

pub(crate) fn is_rdna_wmma(chip: &str) -> bool {
    chip.starts_with("gfx11") || chip.starts_with("gfx12")
}

pub(crate) fn eff_waves(
    core: &BridgeCore,
    lanes: usize,
    warps: usize,
    rn_warps: Option<usize>,
) -> usize {
    if core.tc {
        return 4;
    }
    let cap = 1024 / lanes;
    let raw = if core.kind == Kind::RefineNorm {
        rn_warps.filter(|&w| w > 0).unwrap_or(warps)
    } else {
        warps
    };
    raw.min(cap)
}

pub(crate) fn eff_threads(
    core: &BridgeCore,
    lanes: usize,
    warps: usize,
    rn_warps: Option<usize>,
) -> usize {
    eff_waves(core, lanes, warps, rn_warps) * lanes
}

pub(crate) fn eff_smem(
    core: &BridgeCore,
    lanes: usize,
    warps: usize,
    rn_warps: Option<usize>,
) -> usize {
    if core.tc {
        TC_SMEM
    } else {
        core.kind
            .smem_bytes(eff_waves(core, lanes, warps, rn_warps))
    }
}

pub(crate) fn eff_grid(
    core: &BridgeCore,
    lanes: usize,
    warps: usize,
    rn_warps: Option<usize>,
) -> usize {
    let [d0, d1, d2, d3, _] = core.dims;
    let waves = eff_waves(core, lanes, warps, rn_warps);
    let threads = waves * lanes;
    match core.kind {
        Kind::Codes => d0 * d1,
        Kind::Rms => d0,
        Kind::Gate => (d0 * (d1 - 1) * (d2 / 4)).div_ceil(threads),
        Kind::RefineGate | Kind::GatherPred => (d0 * (d1 - 1) * d2 * (d3 / 4)).div_ceil(threads),
        Kind::Out => (d0 * d1 * (d2 / 4)).div_ceil(threads),
        Kind::RefineNorm => d0 * (d1 - 1) * d2,
        Kind::Dot | Kind::GatherDot if core.tc => d0 * d1.div_ceil(16) * d2.div_ceil(16),
        Kind::Dot | Kind::GatherDot => (d0 * d1 * d2).div_ceil(waves),
    }
}

pub(crate) fn check_bounds(
    core: &BridgeCore,
    matched: &Matched,
    lanes: usize,
    warps: usize,
    rn_warps: Option<usize>,
) -> bool {
    if (lanes != 32 && lanes != 64) || (core.tc && lanes != 32) {
        return false;
    }
    let [d0, d1, d2, d3, d4] = core.dims;
    let counts = [
        d0,
        d1,
        d2,
        d3,
        d4,
        core.vocab,
        core.first,
        matched.out_len,
        matched.rows_hint,
        matched.aux_bound,
    ];
    let grid_x = eff_grid(core, lanes, warps, rn_warps);
    let threads = eff_threads(core, lanes, warps, rn_warps);
    check_bridge_bounds(grid_x, matched.width, threads, &counts) && threads.is_multiple_of(lanes)
}

pub(crate) fn rocm_launches(
    core: &BridgeCore,
    step: &Step,
    lanes: usize,
    warps: usize,
    rn_warps: Option<usize>,
) -> Vec<Launch> {
    let mut launches = core.launches(step, warps, rn_warps);
    let gx = eff_grid(core, lanes, warps, rn_warps);
    let th = eff_threads(core, lanes, warps, rn_warps);
    launches[0].shape = Shape::grid((gx, 1), th);
    launches
}

pub(crate) fn rocm_load(
    core: &BridgeCore,
    lanes: usize,
    warps: usize,
    rn_warps: Option<usize>,
) -> Option<Load> {
    let mut load = core.load(warps, rn_warps)?;
    let gx = eff_grid(core, lanes, warps, rn_warps);
    let th = eff_threads(core, lanes, warps, rn_warps);
    load.threads = gx * th;
    load.group = th;
    load.group_bytes = eff_smem(core, lanes, warps, rn_warps) as f64;
    load.flight = if core.tc { 512.0 } else { th as f64 };
    if core.tc {
        load.trip.fresh = 1.0;
    }
    load.trips = match core.kind {
        Kind::Codes => core.dims[2].div_ceil(th * 4) as f64,
        Kind::Rms => core.dims[1].div_ceil(th * 4) as f64,
        Kind::RefineNorm => 2.0 * (core.dims[3].div_ceil(th * 4) as f64),
        Kind::Dot | Kind::GatherDot => {
            let stride = if core.tc { 128 } else { lanes * 4 };
            core.dims[3].div_ceil(stride) as f64
        }
        _ => 1.0,
    };
    Some(load)
}

pub(crate) fn wmma_eligible(core: &BridgeCore, chip: &str, lanes: usize, cfg: [usize; 6]) -> bool {
    let [dot_tc, min_m, min_n, min_out, i4_min_m, i4_min_ctas] = cfg;
    let [b, m, n, k, _] = core.dims;
    if dot_tc == 0
        || lanes != 32
        || !is_rdna_wmma(chip)
        || !matches!(core.kind, Kind::Dot | Kind::GatherDot)
        || !flag_bf16(core.flags, 0)
        || k < 128
    {
        return false;
    }
    if flag_bf16(core.flags, 1) {
        m >= min_m
            && n >= min_n
            && b.saturating_mul(m).saturating_mul(n) >= min_out
            && k.is_multiple_of(8)
    } else if core.kind == Kind::GatherDot && is_w_int4(core.flags) {
        let ctas = b
            .saturating_mul(m.div_ceil(16))
            .saturating_mul(n.div_ceil(16));
        m >= i4_min_m && ctas >= i4_min_ctas && k.is_multiple_of(32)
    } else {
        false
    }
}

pub(crate) fn tc_entry(kind: Kind) -> &'static str {
    if kind == Kind::Dot {
        "rocm_dflash_dot_tc"
    } else if kind == Kind::GatherDot {
        "rocm_dflash_gdot_tc"
    } else {
        ENTRIES[kind as usize]
    }
}
