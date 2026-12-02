//! CUDA and ROCm trellis matmul rules. Linking registers them.

#[cfg(test)]
mod knobs_test;
mod mma;
pub(crate) mod moe;
mod moe_split;
#[cfg(test)]
mod moe_split_test;
mod prep_fuse;
#[cfg(test)]
mod prep_fuse_test;
mod reduce;
#[cfg(test)]
mod source_test;

pub use mma::{TrellisMma, TrellisPreMma};
pub use prep_fuse::{PrepCfg, plan_trellis_pre, rocm_dense_pick};
pub use reduce::TrellisReduce;
pub(crate) use reduce::{TrellisPrep, TrellisRedEpi};
pub(crate) use tessera_device::{Backend, cuda_rule, f32_only, io_defs, needs};
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, RocmSource, cuda_needs, pick_divisor};
use tessera_linear::{Epi, match_cuda_site};
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree};

const TRELLIS: &str = include_str!("mma.cu");
const PREFILL: &str = include_str!("prefill.cu");
const DTR_SMEM: usize = 4096 * 4;

tessera_device::device_module!(pub(crate) trellis_source, pub(crate) trellis_source_with = Cuda("trellis.kernel", TRELLIS));
tessera_device::device_module!(pub(crate) prefill_source, pub(crate) prefill_source_with = Cuda("prefill.kernel", PREFILL));

macro_rules! dtr_knobs {
    ($k:literal) => {
        tessera_lower::knob!($k, "splits", 1, 16);
        tessera_lower::knob!($k, "split_max_rows", 1, 64);
        tessera_lower::knob!($k, "small_rows", 1, 16);
        tessera_lower::knob!($k, "mid_rows", 2, 64);
        tessera_lower::knob!($k, "target_small", 1, 1024);
        tessera_lower::knob!($k, "target_mid", 1, 1024);
        tessera_lower::knob!($k, "target_large", 1, 1024);
        tessera_lower::knob!($k, "split_cap_mid", 1, 16);
        tessera_lower::knob!($k, "split_cap_large", 1, 16);
        tessera_lower::knob!($k, "tile_rows", 8, 32);
        tessera_lower::knob!($k, "tile8_max_rows", 1, 32);
        tessera_lower::knob!($k, "tile16_max_rows", 1, 64);
        tessera_lower::knob!($k, "prefill_min_rows", 1, 1024);
        tessera_lower::knob!($k, "prefill_tile", 32, 128);
        tessera_lower::knob!($k, "prefill_tile32_max_rows", 1, 128);
        tessera_lower::knob!($k, "prefill_wide_rows", 32, 2048);
        tessera_lower::knob!($k, "prefill_wide_cols", 128, 65536);
        tessera_lower::knob!($k, "prefill_large_rows", 64, 2048);
        tessera_lower::knob!($k, "prefill_min_groups", 1, 1024);
        tessera_lower::knob!($k, "min_blocks", 1, 16);
        tessera_lower::knob!($k, "t8_min_blocks", 1, 16);
        tessera_lower::knob!($k, "t16_min_blocks", 1, 16);
        tessera_lower::knob!($k, "prep_min_blocks", 1, 16);
        tessera_lower::knob!($k, "reduce_min_blocks", 1, 16);
    };
}

dtr_knobs!("trellis_mma");
dtr_knobs!("trellis_turned");
tessera_lower::knob!("trellis_pre_sk", "splits", 1, 16);
tessera_lower::knob!("trellis_pre_sk", "min_ibs", 2, 64);
tessera_lower::knob!("trellis_pre_sk", "max_base", 1, 1024);
tessera_lower::knob!("trellis_pre_sk", "mid_base", 1, 256);
tessera_lower::knob!("trellis_pre_sk", "target", 1, 1024);
tessera_lower::knob!("trellis_pre_sk", "cap_small", 1, 16);
tessera_lower::knob!("trellis_pre_sk", "cap_t128", 1, 16);
tessera_lower::knob!("trellis_pre_sk", "cap", 1, 16);

/// Split groups a matmul of 16 rows or fewer targets.
const TARGET_GROUPS: usize = 288;

fn dtr_ks(m: usize, n: usize, k: usize, tree: &Tree, rule: &str) -> usize {
    let ibs = k / BLOCK;
    if let Some(want) = tree.knobs.get(rule, "splits") {
        let cap = ibs.clamp(1, 16);
        return pick_divisor(ibs, want.clamp(1, cap), cap);
    }
    let split_max_rows = tree.knobs.get(rule, "split_max_rows").unwrap_or(32);
    if m > split_max_rows || ibs <= 1 {
        return 1;
    }
    let ob = n / BLOCK;
    let small_rows = tree.knobs.get(rule, "small_rows").unwrap_or(2);
    let mid_rows = tree.knobs.get(rule, "mid_rows").unwrap_or(16);
    let target = if m <= small_rows {
        tree.knobs
            .get(rule, "target_small")
            .unwrap_or(TARGET_GROUPS)
    } else if m <= mid_rows {
        tree.knobs.get(rule, "target_mid").unwrap_or(TARGET_GROUPS)
    } else {
        tree.knobs.get(rule, "target_large").unwrap_or(96)
    };
    let cap_limit = if m <= mid_rows {
        tree.knobs.get(rule, "split_cap_mid").unwrap_or(16)
    } else {
        tree.knobs.get(rule, "split_cap_large").unwrap_or(8)
    };
    let cap = cap_limit.min(ibs);
    let want = target.div_ceil(ob).clamp(1, cap);
    pick_divisor(ibs, want, cap)
}

pub(crate) fn dtr_pre_tile(tree: &Tree, rule: &str, m: usize, n: usize) -> usize {
    let tile32_max = tree
        .knobs
        .get(rule, "prefill_tile32_max_rows")
        .unwrap_or(32);
    let wide_rows = tree.knobs.get(rule, "prefill_wide_rows").unwrap_or(64);
    let wide_cols = tree.knobs.get(rule, "prefill_wide_cols").unwrap_or(2048);
    let large = tree.knobs.get(rule, "prefill_large_rows").unwrap_or(128);
    let groups = tree.knobs.get(rule, "prefill_min_groups").unwrap_or(48);
    if m <= tile32_max {
        32
    } else if (m > wide_rows && n >= wide_cols)
        || (m >= large && m.div_ceil(128) * (n / BLOCK) >= groups)
    {
        128
    } else {
        64
    }
}

pub(crate) fn cuda_pre_ks(
    tree: &Tree,
    rule: &str,
    m: usize,
    n: usize,
    k: usize,
    tile: usize,
) -> usize {
    let ibs = k / BLOCK;
    if let Some(want) = tree
        .knobs
        .get("trellis_pre_sk", "splits")
        .or_else(|| tree.knobs.get(rule, "splits"))
    {
        let cap = want.min((ibs / 2).max(1));
        return pick_divisor(ibs, want.min(cap), cap);
    }
    let min_ibs = tree.knobs.get("trellis_pre_sk", "min_ibs").unwrap_or(8);
    if ibs < min_ibs {
        return 1;
    }
    let base = (n / BLOCK) * m.div_ceil(tile);
    let max_base = tree.knobs.get("trellis_pre_sk", "max_base").unwrap_or(32);
    if base >= max_base {
        return 1;
    }
    let mid_base = tree.knobs.get("trellis_pre_sk", "mid_base").unwrap_or(16);
    let max_k = if base <= mid_base {
        tree.knobs.get("trellis_pre_sk", "cap_small").unwrap_or(8)
    } else if tile == 128 {
        tree.knobs.get("trellis_pre_sk", "cap_t128").unwrap_or(4)
    } else {
        tree.knobs.get("trellis_pre_sk", "cap").unwrap_or(6)
    };
    let target = tree.knobs.get("trellis_pre_sk", "target").unwrap_or(96);
    let cap = max_k.min((ibs / 2).max(1));
    pick_divisor(ibs, target.div_ceil(base).clamp(1, cap), cap)
}

fn dtr_tile(tree: &Tree, rule: &str, m: usize) -> usize {
    let t8 = tree.knobs.get(rule, "tile8_max_rows").unwrap_or(8);
    let t16 = tree.knobs.get(rule, "tile16_max_rows").unwrap_or(16);
    if m <= t8 {
        8
    } else if m <= t16 {
        16
    } else {
        32
    }
}

pub(crate) fn dtr_needs(bytes: usize) -> Needs {
    Needs {
        bf16_tile: true,
        ..cuda_needs(bytes)
    }
}

pub(crate) fn prefill_dtr_defs(
    mx8: bool,
    only_k4: bool,
    blk: Option<(&'static str, u32)>,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
) -> Vec<(&'static str, usize)> {
    let mut defs = Vec::new();
    if !mx8 {
        defs.push(("DTR_FORCE_FP16", 1));
    }
    if only_k4 {
        defs.push(("PRE_ONLY_DTR_K4", 1));
    }
    if let Some((name, val)) = blk {
        defs.push((name, val as usize));
    }
    io_defs(defs, x_bf16, y_bf16, o_bf16)
}

pub(crate) fn ptr_pre_defs(
    mx8: bool,
    only_pmcgx: bool,
    blk: Option<(&'static str, u32)>,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
) -> Vec<(&'static str, usize)> {
    let mut defs = vec![("PTR_PREFILL", 1)];
    if !mx8 {
        defs.push(("DTR_FORCE_FP16", 1));
    }
    if only_pmcgx {
        defs.push(("PTR_PRE_ONLY_PMCGX", 1));
    }
    if let Some((name, val)) = blk {
        defs.push((name, val as usize));
    }
    io_defs(defs, x_bf16, y_bf16, o_bf16)
}

pub(crate) fn is_k2_form(k2: u32, book: u32) -> bool {
    book == 3 || !k2.is_multiple_of(2)
}

pub(crate) fn arg_bits(bits: u32, book: u32) -> u32 {
    if is_k2_form(bits, book) {
        bits
    } else {
        bits / 2
    }
}

pub(crate) fn find_matmul(tree: &Tree, at: T, skip: Option<T>, depth: usize) -> Option<T> {
    if Some(at) == skip || depth == 0 {
        return None;
    }
    let node = tree.node(at);
    if node.term == tessera_lower::Term::Op(tessera_graph::Op::Matmul) {
        return Some(at);
    }
    if tree.leaf(at)
        || matches!(
            node.term,
            tessera_lower::Term::Op(tessera_graph::Op::Select(_))
        )
    {
        return None;
    }
    for &arg in &node.args {
        if let Some(mm) = find_matmul(tree, arg, skip, depth - 1) {
            return Some(mm);
        }
    }
    None
}

fn trellis_drafts(tree: &Tree, at: T, d: &Dense, epi: Epi) -> Option<Result<Vec<Draft>, String>> {
    let (m, n, k, turned) = (d.m, d.n, d.k, d.turned());
    let rule = if turned {
        "trellis_turned"
    } else {
        "trellis_mma"
    };
    let pre_min_rows = tree.knobs.get(rule, "prefill_min_rows").unwrap_or(17);
    if m >= pre_min_rows {
        let mm = find_matmul(tree, at, None, 12).unwrap_or(at);
        let cfg = prep_fuse::PrepCfg {
            mx8: tree.compute_at(mm) == Compute::Bf16 && !is_k2_form(d.k2, d.book),
            rocm: RocmSource(None),
            prep_blk: tree.knobs.get(rule, "prep_min_blocks").map(|v| v as u32),
            red_blk: tree.knobs.get(rule, "reduce_min_blocks").map(|v| v as u32),
        };
        return Some(prep_fuse::plan_trellis_pre(tree, at, d, epi, cfg));
    }
    if epi.mode != 0 {
        return None;
    }
    let ks = dtr_ks(m, n, k, tree, rule);
    let tile = match tree.knobs.get(rule, "tile_rows") {
        Some(8) => 8,
        Some(16) => 16,
        Some(32) => 32,
        Some(v) => return Some(Err(format!("tile_rows={v} (requires 8, 16, or 32)"))),
        None => dtr_tile(tree, rule, m),
    };
    let mma = TrellisMma {
        m,
        n,
        k,
        ks,
        tile,
        min_blocks: tree.knobs.get(rule, "min_blocks").map(|v| v as u32),
        bits: d.k2,
        book: d.book,
        turned,
        y_bf16: d.y_bf16,
        rocm: RocmSource(None),
        x_bf16: d.x_bf16,
        form: d.form,
    };
    let reads = [d.x, d.w].into_iter().chain(d.turn.into_iter().flatten());
    let mut draft = Draft::new(mma, reads, m * n);
    if ks > 1 {
        draft = draft
            .scratch(ks * m * n)
            .counters((n / BLOCK) * m.div_ceil(tile));
    }
    Some(Ok(vec![draft]))
}

pub(crate) fn dense_pick(tree: &Tree, at: T) -> Option<Dense> {
    let d = Dense::find_half(tree, at, BLOCK, true)?.ok()?;
    let mm = find_matmul(tree, at, None, 12).unwrap_or(at);
    if tree.compute_at(mm) == Compute::Exact && is_k2_form(d.k2, d.book) {
        return None;
    }
    Some(d)
}

/// Rotated or plain dense trellis matmul.
fn eval_trellis(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let Some((d, epi)) = match_cuda_site(tree, at, dense_pick) else {
        return Dense::find_half(tree, at, BLOCK, true).and_then(|r| r.err().map(Err));
    };
    trellis_drafts(tree, at, &d, epi)
}

pub(crate) fn max_tiles(rows: usize, count: usize, bm: usize) -> usize {
    (rows / bm + count + 1).min(rows)
}

pub(crate) fn meta_len(rows: usize, count: usize, bm: usize) -> usize {
    1 + 3 * max_tiles(rows, count, bm) + rows + 2 * (count + 1)
}

pub(crate) fn pre_len(rows: usize, count: usize, k: usize, bm: usize) -> usize {
    max_tiles(rows, count, bm) * (k / BLOCK) * (bm / 8) * 512
}

pub(crate) fn pre_smem(bm: usize, mx8: bool) -> usize {
    match (mx8, bm) {
        (true, 128) => 2 * 16 * 272 * 4 + 2 * 1536 * 4,
        (true, _) => 2 * 8 * 272 * 4 + 16384,
        (false, _) => (bm / 8) * 512 * 4 + 16384,
    }
}

pub(crate) fn pre_name(turned: bool, mx8: bool, bm: usize) -> &'static str {
    match (bm, mx8, turned) {
        (128, true, true) => "picked_pre16_t",
        (128, true, false) => "picked_pre16",
        (128, false, true) => "picked_pre16_f16_t",
        (128, false, false) => "picked_pre16_f16",
        (_, true, true) => "picked_pre8_t",
        (_, true, false) => "picked_pre8",
        (_, false, true) => "picked_pre8_f16_t",
        (_, false, false) => "picked_pre8_f16",
    }
}

pub(crate) fn prep_entry(dual: bool, mx8: bool, x_bf16: bool) -> &'static str {
    match (dual, mx8, x_bf16) {
        (true, true, true) => "ptr_prep2_bf16",
        (true, true, false) => "ptr_prep2",
        (true, false, true) => "ptr_prep2_f16_bf16",
        (true, false, false) => "ptr_prep2_f16",
        (false, true, true) => "ptr_prep_bf16",
        (false, true, false) => "ptr_prep",
        (false, false, true) => "ptr_prep_f16_bf16",
        (false, false, false) => "ptr_prep_f16",
    }
}

pub(crate) fn pre_bf16_entry(
    base: &'static str,
    y_bf16: bool,
    o_bf16: bool,
    mw_bf16: bool,
) -> &'static str {
    let suffix = match (mw_bf16, y_bf16, o_bf16) {
        (true, _, true) => "_omwb",
        (true, _, false) => "_mwb",
        (false, true, true) => "_yob",
        (false, true, false) => "_yb",
        (false, false, true) => "_ob",
        (false, false, false) => return base,
    };
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static NAMES: OnceLock<Mutex<HashMap<(&'static str, &'static str), &'static str>>> =
        OnceLock::new();
    let mut map = NAMES.get_or_init(Default::default).lock().unwrap();
    map.entry((base, suffix))
        .or_insert_with(|| Box::leak(format!("{base}{suffix}").into_boxed_str()))
}

/// Vectorized F32-to-BF16 cast after F32-accumulated MoE Mix.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_cast_bf16",
    sizes = [self.len],
    work = self.len,
    accepts = form.name() == "f32",
    emits = form.name() == "bf16",
    needs = needs(Backend::Cuda, 0, 256),
    source = prefill_source_with("ptr_cast_bf16", vec![("PTR_PREFILL", 1), ("PTR_CAST_ONLY", 1)]),
    launches = cast_bf16_launches,
    load = cast_bf16_load,
    load_key = tessera_lower::load_key(self.len),
)]
pub(crate) struct PtrCastBf16 {
    pub(crate) len: usize,
}

fn cast_bf16_launches(k: &PtrCastBf16, step: &Step) -> Vec<Launch> {
    let n_v4 = k.len / 4;
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(n_v4)],
        shape: Shape::Grid {
            across: n_v4.div_ceil(256),
            down: 1,
            threads: 256,
        },
    }]
}

fn cast_bf16_load(k: &PtrCastBf16, _: usize) -> Option<Load> {
    Some(Load {
        reads: vec![(4 * k.len) as f64],
        written: (2 * k.len) as f64,
        threads: (k.len / 4).div_ceil(256) * 256,
        group: 256,
        trips: 1.0,
        flight: 512.0,
        ..Load::default()
    })
}

cuda_rule!("trellis_mma", check = eval_trellis);
