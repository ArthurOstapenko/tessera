//! Blackwell W4A4 MXFP4 activation quantization and dispatch helpers.

use crate::grouped_mx4::{GroupedMx4, Mx4Tune, base_gemm, dmix_draft, eff_dmix_res};
use crate::grouped_mx4_prep::{
    BK, BM_SMALL, BN_GU96, BN_WIDE, MixMatch, PickSite, QuantX, SortPass, SortStep, TILE,
    mx4_source, planar_dmix_cfg, planar_dmix_ok, use_dmix_res_raw, use_dmr_bm64, use_dmw,
};
use tessera_device::{Backend, needs};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Needs, Read, Source, T, Tree};

const SMEM_GU4_128_96: usize = 66_048;
const SMEM_GU4_64_96: usize = 35_328;
const SMEM_GU4_128_128: usize = 79_104;
const SMEM_GU4_64_128: usize = 44_032;
const SMEM_GU4_128_64: usize = 35_584;
const SMEM_GU4_64_64: usize = 26_624;
const SMEM_DM4_128_256: usize = 79_872;
const SMEM_DM4_64_256: usize = 44_544;
const SMEM_DM4_128_128: usize = 36_352;
const SMEM_DM4_64_128: usize = 40_192;

/// Builds MXFP4 quantization and sort drafts for W4A4 prefill.
pub(crate) fn prep_w4a4(
    (x, ids): (T, T),
    (rows, in_rows, k, count, first, x_f32): (usize, usize, usize, usize, usize, bool),
    (sort_blocks, tile_m, need_cap): (usize, usize, bool),
) -> (Vec<Draft>, usize) {
    let max_tiles = count + rows.div_ceil(tile_m);
    let max_tiles_cap = if need_cap {
        count + rows.div_ceil(crate::grouped_mx4_prep::DMR_MAX_M)
    } else {
        0
    };
    let extra = if need_cap { 1 + 2 * max_tiles_cap } else { 0 };
    let q4_words = in_rows * (k / 8) + (in_rows * (k / BK)).div_ceil(4);
    let prefix_len = sort_blocks * count + count + 3 + 2 * max_tiles + extra;
    let sort = |pass| SortStep {
        count,
        sort_blocks,
        pass,
    };
    let drafts = vec![
        Draft::new(
            QuantX {
                x_rows: in_rows,
                k,
                x_f32,
                w4a4: true,
            },
            [Read::Node(x)],
            q4_words,
        ),
        Draft::new(
            sort(SortPass::Hist { rows, first }),
            [Read::Node(ids)],
            sort_blocks * count,
        ),
        Draft::new(
            sort(SortPass::Prefix {
                max_tiles,
                max_tiles_cap,
                tile_m,
            }),
            [Read::Draft(1)],
            prefix_len,
        ),
        Draft::new(
            sort(SortPass::Scatter { rows, first }),
            [Read::Node(ids), Read::Draft(2)],
            rows,
        ),
    ];
    (drafts, max_tiles)
}

/// Whether gate+up site supports W4A4 prefill.
pub(crate) fn w4a4_gu_ok(site: &PickSite, is_swiglu: bool) -> bool {
    is_swiglu
        && site.k().is_multiple_of(64)
        && (site.n().is_multiple_of(BN_GU96)
            || site.n().is_multiple_of(TILE)
            || site.n().is_multiple_of(BM_SMALL))
}

/// Whether down-mix site supports W4A4 prefill.
pub(crate) fn w4a4_dm_ok(site: &PickSite) -> bool {
    site.k().is_multiple_of(64) && site.n().is_multiple_of(TILE)
}

/// Picks gate+up N-tile code: 1=BN96, 3=BN128, 0=BN64.
pub(crate) fn w4a4_gu_tile(n: usize) -> u8 {
    if n.is_multiple_of(BN_GU96) {
        1
    } else if n.is_multiple_of(TILE) {
        3
    } else {
        0
    }
}

pub(crate) fn w4a4_n_tile(k: &GroupedMx4) -> usize {
    if k.gu_q {
        match k.gu_bn96 {
            1 => BN_GU96,
            3 => TILE,
            _ => BM_SMALL,
        }
    } else if k.dmix_bn256 {
        BN_WIDE
    } else {
        TILE
    }
}

pub(crate) fn w4a4_threads(k: &GroupedMx4) -> usize {
    if k.gu_q {
        (k.tile_m / 32) * (w4a4_n_tile(k) / 32) * 32
    } else if k.dmix_bn256 {
        512
    } else {
        256
    }
}

pub(crate) fn w4a4_smem(k: &GroupedMx4) -> usize {
    if k.gu_q {
        match (k.tile_m, w4a4_n_tile(k)) {
            (BM_SMALL, BN_GU96) => SMEM_GU4_64_96,
            (_, BN_GU96) => SMEM_GU4_128_96,
            (BM_SMALL, TILE) => SMEM_GU4_64_128,
            (_, TILE) => SMEM_GU4_128_128,
            (BM_SMALL, _) => SMEM_GU4_64_64,
            _ => SMEM_GU4_128_64,
        }
    } else {
        match (k.tile_m, k.dmix_bn256) {
            (BM_SMALL, true) => SMEM_DM4_64_256,
            (_, true) => SMEM_DM4_128_256,
            (BM_SMALL, false) => SMEM_DM4_64_128,
            (_, false) => SMEM_DM4_128_128,
        }
    }
}

pub(crate) fn w4a4_needs(k: &GroupedMx4) -> Needs {
    Needs {
        mxfp8_tile: true,
        dynamic_shared: w4a4_smem(k),
        ..needs(Backend::Cuda, 0, w4a4_threads(k))
    }
}

/// Builds standalone W4A4 down-mix drafts when `w4a4 == 1`.
pub(crate) fn build_w4a4_dmix(
    tree: &Tree,
    site: &PickSite,
    out_form: &'static dyn Stored,
    (gates, g_bf16, top_k, bias): (T, bool, usize, Option<(T, u8)>),
    tune: &Mx4Tune,
) -> Vec<Draft> {
    let x_rows = site.rows / top_k;
    let small = use_dmr_bm64(tune.bm(), tune.bm128_rpe(), site.rows, site.count());
    let tile_m = [TILE, BM_SMALL][usize::from(small)];
    let (mut drafts, max_tiles) = prep_w4a4(
        (site.x, site.ids),
        (
            site.rows,
            site.rows / site.repeat,
            site.k(),
            site.count(),
            site.first(),
            site.x_f32,
        ),
        (tune.sort_blocks(), tile_m, false),
    );
    let mut gemm = base_gemm(site, out_form, tune, (tile_m, max_tiles, tree.units, 0, 1));
    gemm.dmix_bn256 = site.n().is_multiple_of(BN_WIDE);
    gemm.dmix_topk = top_k;
    gemm.g_bf16 = g_bf16;
    gemm.bias_mode = bias.map_or(0, |(_, m)| m);
    gemm.dmix_gn = tune.dmix_gn().unwrap_or(0) as u32;
    let reads = vec![
        Read::Draft(0),
        Read::Node(site.w),
        Read::Node(gates),
        Read::Draft(2),
        Read::Draft(3),
    ];
    drafts.push(dmix_draft(tree, gemm, reads, x_rows * site.n(), bias, tune));
    drafts
}

/// Builds routed SwiGLU + down-mix drafts for `w4a4 == 1` or `2`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_w4a4_routed(
    tree: &Tree,
    (gs, w_up, lim): (&PickSite, T, f32),
    (ds, m): (&PickSite, &MixMatch),
    out_form: &'static dyn Stored,
    bias: Option<(T, u8)>,
    tune: &Mx4Tune,
    (sm121, target_rows): (bool, u64),
) -> Option<Vec<Draft>> {
    let mode = tune.w4a4() as u8;
    if mode == 0 || !w4a4_gu_ok(gs, true) {
        return None;
    }
    let req_res = eff_dmix_res(tune, out_form);
    if mode == 1 {
        if !w4a4_dm_ok(ds) {
            return None;
        }
    } else if ds.planar
        && !planar_dmix_ok(ds, out_form, req_res, tune.dmix_hq(), tune.dmhq_max_rpe())
    {
        return None;
    }
    let dm_bm64 = use_dmr_bm64(tune.bm(), tune.bm128_rpe(), gs.rows, gs.count());
    let tile_m = [TILE, BM_SMALL][usize::from(dm_bm64)];
    let (dmix_res, dmix_stripe) = if mode == 1 {
        (0, BN_WIDE)
    } else if ds.planar {
        planar_dmix_cfg(
            ds,
            out_form.name() == "bf16",
            req_res,
            tune.dmix_hq(),
            tune.dmhq_max_rpe(),
        )
    } else {
        (
            use_dmix_res_raw(req_res, out_form, ds.n(), ds.k(), tile_m),
            BN_WIDE,
        )
    };
    let cap_ok = mode == 2 && matches!(dmix_res, 2 | 3) && gs.rows > tile_m;
    let (mut drafts, max_tiles) = prep_w4a4(
        (gs.x, gs.ids),
        (gs.rows, m.x_rows, gs.k(), gs.count(), gs.first(), gs.x_f32),
        (tune.sort_blocks(), tile_m, cap_ok),
    );
    let mut gu = base_gemm(gs, out_form, tune, (tile_m, max_tiles, tree.units, 0, mode));
    gu.fused = true;
    gu.gu_q = true;
    gu.gu_bn96 = w4a4_gu_tile(gs.n());
    gu.swiglu_lim = lim.to_bits();
    let mid_div = if mode == 1 { 8 } else { 4 };
    let mid_words = gs.rows * (gs.n() / mid_div) + (gs.rows * (gs.n() / BK)).div_ceil(4);
    let mut dmix = GroupedMx4 {
        fused: false,
        gu_q: false,
        gu_bn96: 0,
        planar: ds.planar,
        sorted_x: true,
        w4a4: u8::from(mode == 1),
        swiglu_lim: 0,
        n: ds.n(),
        k: ds.k(),
        stride: ds.n(),
        repeat: 1,
        ..gu
    };
    if mode == 1 {
        dmix.dmix_bn256 = ds.n().is_multiple_of(BN_WIDE);
        dmix.dmix_topk = m.top_k;
        dmix.g_bf16 = m.g_bf16;
        dmix.bias_mode = bias.map_or(0, |(_, b)| b);
        dmix.dmix_gn = tune.dmix_gn().unwrap_or(0) as u32;
    } else {
        let dmw = use_dmw(dmix_res == 0, tune.w4a8_wide(), m.x_rows, ds, tile_m);
        dmix.apply_dmix(
            tune,
            ds,
            sm121,
            (dmix_res, dm_bm64, dmix_stripe, dmw),
            (
                m.x_rows,
                target_rows,
                m.top_k,
                m.g_bf16,
                bias.map_or(0, |(_, b)| b),
            ),
        );
    }
    let gu_reads = vec![
        Read::Draft(0),
        Read::Node(gs.w),
        Read::Node(w_up),
        Read::Draft(2),
        Read::Draft(3),
    ];
    drafts.push(Draft::new(gu, gu_reads, mid_words));
    let dmix_reads = vec![
        Read::Draft(4),
        Read::Node(ds.w),
        Read::Node(m.gates),
        Read::Draft(2),
        Read::Draft(3),
    ];
    drafts.push(dmix_draft(
        tree,
        dmix,
        dmix_reads,
        m.x_rows * ds.n(),
        bias,
        tune,
    ));
    Some(drafts)
}

pub(crate) fn w4a4_source(k: &GroupedMx4) -> Source {
    let out_f32 = k.out_form.name() == "f32";
    let entry = if k.gu_q {
        match (w4a4_n_tile(k), k.planar, k.w4a4 == 1) {
            (BN_GU96, true, true) => "ds41_mx4_gu4_bn96p_q4",
            (BN_GU96, false, true) => "ds41_mx4_gu4_bn96_q4",
            (BN_GU96, true, false) => "ds41_mx4_gu4_bn96p_q8",
            (BN_GU96, false, false) => "ds41_mx4_gu4_bn96_q8",
            (TILE, true, true) => "ds41_mx4_gu4_bn128p_q4",
            (TILE, false, true) => "ds41_mx4_gu4_bn128_q4",
            (TILE, true, false) => "ds41_mx4_gu4_bn128p_q8",
            (TILE, false, false) => "ds41_mx4_gu4_bn128_q8",
            (_, true, true) => "ds41_mx4_gu4_bn64p_q4",
            (_, false, true) => "ds41_mx4_gu4_bn64_q4",
            (_, true, false) => "ds41_mx4_gu4_bn64p_q8",
            (_, false, false) => "ds41_mx4_gu4_bn64_q8",
        }
    } else {
        match (k.dmix_bn256, k.planar, k.sorted_x, out_f32) {
            (true, true, true, true) => "ds41_mx4_dm4_256p_sq_f32",
            (true, true, false, true) => "ds41_mx4_dm4_256p_f32",
            (true, false, true, true) => "ds41_mx4_dm4_256_sq_f32",
            (true, false, false, true) => "ds41_mx4_dm4_256_f32",
            (true, true, true, false) => "ds41_mx4_dm4_256p_sq_bf16",
            (true, true, false, false) => "ds41_mx4_dm4_256p_bf16",
            (true, false, true, false) => "ds41_mx4_dm4_256_sq_bf16",
            (true, false, false, false) => "ds41_mx4_dm4_256_bf16",
            (false, true, true, true) => "ds41_mx4_dm4_128p_sq_f32",
            (false, true, false, true) => "ds41_mx4_dm4_128p_f32",
            (false, false, true, true) => "ds41_mx4_dm4_128_sq_f32",
            (false, false, false, true) => "ds41_mx4_dm4_128_f32",
            (false, true, true, false) => "ds41_mx4_dm4_128p_sq_bf16",
            (false, true, false, false) => "ds41_mx4_dm4_128p_bf16",
            (false, false, true, false) => "ds41_mx4_dm4_128_sq_bf16",
            (false, false, false, false) => "ds41_mx4_dm4_128_bf16",
        }
    };
    let kind = if k.gu_q { 1 } else { 2 };
    let defs = [
        Some(("DS41_MX4_ONLY_W4A4", 1)),
        Some(("DS41_MX4_NO_BN128", 1)),
        Some(("DS41_MX4_NO_DMR_F32", 1)),
        Some(("DS41_MX4_NO_TMA", 1)),
        Some(("DS41_MX4_W4A4_KIND", kind)),
        Some(("DS41_MX4_W4A4_BM", k.tile_m)),
        Some(("DS41_MX4_W4A4_PLANAR", usize::from(k.planar))),
        Some(("DS41_MX4_W4A4_OUT4", usize::from(k.w4a4 == 1))),
        Some(("DS41_MX4_W4A4_F32", usize::from(out_f32))),
        Some(("DS41_MX4_W4A4_SQ", usize::from(k.sorted_x))),
        k.group_m.map(|gm| ("DS41_MX4_GM", gm as usize)),
        (k.dmix_gn > 0).then_some(("DS41_MX4_DMIX_GN", k.dmix_gn as usize)),
    ]
    .into_iter()
    .flatten();
    tessera_device::cuda_source_with(mx4_source(), entry, defs)
}
