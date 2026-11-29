//! RDNA 3/3.5 ROCm trellis WMMA rule dispatch.

use super::prep_fuse::{PrepCfg, plan_trellis_pre};
use super::{TrellisMma, TrellisPreMma, TrellisReduce};
use crate::epi::{match_epi_site, pick_divisor};
use crate::{BLOCK, THREADS, rocm_needs, rocm_rule};
use std::sync::OnceLock;
use tessera_device::{Backend, flatten_for};
use tessera_linear::Dense;
use tessera_lower::{Draft, Needs, T, Tree};

const ROCM_TRELLIS: &str = include_str!("rocm.cu");
const SMEM_T1: usize = 24 * 1024;
const SMEM_T2: usize = 32 * 1024;
const SMEM_PRE: usize = 21_504;

pub(crate) fn rocm_trellis_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_trellis.kernel", ROCM_TRELLIS))
}

fn dtr_ks_for(m: usize, n: usize, k: usize, narrow_m: usize, targets: [usize; 2]) -> usize {
    let ibs = k / BLOCK;
    if m > 16 || ibs <= 1 {
        return 1;
    }
    let target = if m <= narrow_m {
        targets[0]
    } else {
        targets[1]
    };
    let cap = ibs.min(16);
    let want = target.div_ceil(n / BLOCK).clamp(1, cap);
    pick_divisor(ibs, want, cap)
}

pub(crate) fn small_tile(m: usize) -> usize {
    if m <= 16 { 16 } else { 32 }
}

pub(crate) fn small_needs(tile: usize) -> Needs {
    rocm_needs(if tile == 16 { SMEM_T1 } else { SMEM_T2 }, THREADS, true)
}

pub(crate) fn pre_tile(m: usize, n: usize) -> usize {
    let tail_ok = m >= 512 || m.is_multiple_of(256) || (m % 256) >= 192;
    if m >= 256 && tail_ok && m.div_ceil(256) * (n / BLOCK) >= 40 {
        256
    } else if m > 64 {
        128
    } else {
        64
    }
}

pub(crate) fn pre_needs() -> Needs {
    rocm_needs(SMEM_PRE, THREADS, true)
}

pub(crate) fn rocm_pre_ks(m: usize, n: usize, k: usize) -> usize {
    let ibs = k / BLOCK;
    let tile = pre_tile(m, n);
    let base = (n / BLOCK) * m.div_ceil(tile);
    if tile == 256 || ibs < 8 || base >= 64 {
        return 1;
    }
    let cap = if base <= 8 { 8 } else { 4 }.min(ibs / 2);
    let want = 64usize.div_ceil(base).clamp(1, cap);
    pick_divisor(ibs, want, cap)
}

pub(crate) fn small_entry(t: &TrellisMma) -> &'static str {
    match (t.tile, t.bits, t.book, t.turned, t.ks > 1) {
        (16, 4, 0, true, true) => "rocm_dtr_k4_t1s",
        (16, 4, 0, true, false) => "rocm_dtr_k4_t1",
        (16, 4, 0, false, true) => "rocm_dtr_k4_p1s",
        (16, 4, 0, false, false) => "rocm_dtr_k4_p1",
        (32, 4, 0, true, true) => "rocm_dtr_k4_t2s",
        (32, 4, 0, true, false) => "rocm_dtr_k4_t2",
        (16, _, _, _, _) => "rocm_dtr_gen1",
        (_, _, _, _, _) => "rocm_dtr_gen2",
    }
}

pub(crate) fn pre_entry(t: &TrellisPreMma) -> &'static str {
    match (t.tile, t.bits, t.book, t.turned, t.ks > 1, t.rot_out) {
        (256, 4, 0, true, false, true) => "rocm_dtr_pre_k4_t16r",
        (256, 4, 0, true, false, false) => "rocm_dtr_pre_k4_t16",
        (128, 4, 0, true, false, true) => "rocm_dtr_pre_k4_t8r",
        (128, 4, 0, true, true, _) => "rocm_dtr_pre_k4_t8s",
        (128, 4, 0, true, false, false) => "rocm_dtr_pre_k4_t8",
        (64, 4, 0, true, false, true) => "rocm_dtr_pre_k4_t4r",
        (64, 4, 0, true, true, _) => "rocm_dtr_pre_k4_t4s",
        (64, 4, 0, true, false, false) => "rocm_dtr_pre_k4_t4",
        (256, _, _, _, _, _) => "rocm_dtr_pre_gen16",
        (128, _, _, _, _, _) => "rocm_dtr_pre_gen8",
        (_, _, _, _, _, _) => "rocm_dtr_pre_gen4",
    }
}

pub(crate) fn dense_pick(tree: &Tree, at: T) -> Option<Dense> {
    Dense::find(tree, at, BLOCK)?.ok()
}

fn eval_rocm_trellis(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let Some((d, epi)) = match_epi_site(tree, at, dense_pick) else {
        return Dense::find(tree, at, BLOCK).and_then(|r| r.err().map(Err));
    };
    let (m, n, k, turned) = (d.m, d.n, d.k, d.turned());
    if m < 33 && epi.mode != 0 {
        return None;
    }
    if m >= 33 {
        let cfg = PrepCfg {
            mx8: false,
            rocm: true,
            prep_blk: None,
            red_blk: None,
        };
        return Some(plan_trellis_pre(tree, at, &d, epi, cfg));
    }
    let ks = dtr_ks_for(m, n, k, 4, [80, 40]);
    let mma = TrellisMma {
        m,
        n,
        k,
        ks,
        tile: small_tile(m),
        min_blocks: None,
        bits: d.bits,
        book: d.book,
        turned,
        x_bf16: false,
        y_bf16: false,
        rocm: true,
        form: d.form,
    };
    let red = TrellisReduce {
        m,
        n,
        ks,
        min_blocks: None,
        turned,
        y_bf16: false,
        rocm: true,
    };
    Some(Ok(d.drafts(mma, ks, red)))
}

rocm_rule!("rocm_trellis_mma", check = eval_rocm_trellis);
