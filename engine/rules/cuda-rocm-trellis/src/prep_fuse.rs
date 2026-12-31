//! Fused CUDA/ROCm trellis prep (norm + multi-output) and direct xpre chains.

use super::chain::{match_clamped_relu2, match_geglu, match_split_silu};
use super::reduce::RocmTrellisPrepGeglu;
use super::rocm_mma::Tune as RocmTune;
use super::{
    DtrTune, TrellisPreMma, TrellisPrep, TrellisRedEpi, cuda_pre_ks, dense_pick, dense_pick_cuda,
    dense_pick_pre, dtr_needs, dtr_pre_tile, elem, is_k2_form, plan_target, prefill_defs,
};
use crate::{f32_only, io_defs};
use tessera_device::cuda_prefixed;
use tessera_device::epilogue::{
    self, EPI_MUL, EPI_RELU2, EPI_ROT_OUT, EPI_SILU_MUL, EPI_SLOT_SHIFT,
};
use tessera_graph::{Op, Order, Stage};
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, RocmSource, THREADS, pick_divisor, rocm_needs};
use tessera_linear::{Epi, is_io, match_cuda_site};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term, Tree,
};

const PREP_FUSE: &str = include_str!("prep_fuse.cu");

tessera_device::device_module!(pub(crate) prep_fuse_cuda, prep_fuse_source_with = Cuda("prep_fuse.kernel", PREP_FUSE));

tessera_device::device_module!(pub(crate) prep_fuse_rocm = Rocm("prep_fuse.kernel", PREP_FUSE));

fn prep_fuse_source(p: &TrellisPrepFused) -> Source {
    if p.rocm {
        let defs = io_defs(
            p.min_blocks.map(|v| ("DTR_PREP_WAVES", v as usize)),
            p.x_bf16,
            false,
            false,
        );
        return tessera_lower::Source::rocm(
            cuda_prefixed(prep_fuse_rocm(), defs),
            "dtr_prep_fused",
        );
    }
    let mut defs = prefill_defs(
        false,
        p.mx8,
        false,
        p.min_blocks.map(|v| ("DTR_PREP_BLK", v)),
        [p.x_bf16, false, false],
    );
    if p.stream_out {
        defs.push(("DTR_PREP_STREAM", 1));
    }
    let entry = if let Some(unroll) = p.rms_unroll {
        defs.extend([("DTR_RMS_UNROLL", unroll), ("DTR_RMS_COUNT", p.count)]);
        if p.count == 1 {
            "dtr_prep_rms_f16"
        } else {
            "dtr_prep_rms2_f16"
        }
    } else if p.mx8 {
        "dtr_prep_fused"
    } else {
        "dtr_prep_fused_f16"
    };
    prep_fuse_source_with(entry, defs)
}

fn pre_len(m: usize, k: usize) -> usize {
    m.div_ceil(64) * (k / BLOCK) * 8 * 512
}

fn prep_fused_name(p: &TrellisPrepFused) -> &'static str {
    let names = [
        ["trellis_prep_ln", "rocm_trellis_prep_ln"],
        ["trellis_prep_rms", "rocm_trellis_prep_rms"],
        ["trellis_prep_rms2", "rocm_trellis_prep_rms2"],
        ["trellis_prep_rms3", "rocm_trellis_prep_rms3"],
        ["trellis_prep_pair", "rocm_trellis_prep_pair"],
        ["trellis_prep_multi", "rocm_trellis_prep_multi"],
        ["trellis_prep_silu", "rocm_trellis_prep_silu"],
    ];
    let row = match (
        p.flags & 128 != 0,
        p.flags & 32 != 0,
        p.flags & 16 != 0,
        p.count,
    ) {
        (true, _, _, _) => 6,
        (_, true, true, _) => 0,
        (_, true, false, 1) => 1,
        (_, true, false, 2) => 2,
        (_, true, false, _) => 3,
        (_, false, _, 2) => 4,
        (_, false, _, _) => 5,
    };
    names[row][usize::from(p.rocm)]
}

/// Fused norm and multi-output trellis input rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = prep_fused_name(self),
    sizes = [self.m, self.k, self.count],
    work = self.m * self.k * self.count,
    accepts = tessera_cuda_trellis_a8::norm_accepts(self.flags, self.x_bf16, input, form),
    emits = f32_only,
    needs = if self.rocm { rocm_needs(8192, THREADS, true) } else { dtr_needs(if self.mx8 { 4352 } else { 8192 }) },
    order = Order::PerConfig,
    source = prep_fuse_source(self),
    launches = prep_fused_launches,
    load = prep_fused_load,
    load_key = tessera_lower::load_key((
        self.m, self.k, self.count, self.flags, self.min_blocks, self.mx8, self.x_bf16,
        self.stream_out, self.rocm, self.rms_unroll,
    )),
    shared,
    unproven,
    pdl,
)]
struct TrellisPrepFused {
    m: usize,
    k: usize,
    count: usize,
    eps: f32,
    flags: u32,
    min_blocks: Option<u32>,
    mx8: bool,
    x_bf16: bool,
    stream_out: bool,
    rms_unroll: Option<usize>,
    rocm: bool,
}

fn prep_fused_load(p: &TrellisPrepFused, _: usize) -> Option<Load> {
    let share = p.count.max(1) as f64;
    let across = if (p.flags & 32) != 0 { 1 } else { p.k / BLOCK };
    let x_cols = if (p.flags & 128) != 0 { 2 * p.k } else { p.k };
    let mut reads = vec![(elem(p.x_bf16) * p.m * x_cols) as f64 / share];
    for (has, bf) in [(1, 2), (4, 8)] {
        if (p.flags & has) != 0 {
            reads.push((elem((p.flags & bf) != 0) * p.k) as f64 / share);
        }
    }
    if (p.flags & 64) != 0 {
        reads.extend(std::iter::repeat_n((4 * p.k) as f64 / share, p.count));
    }
    Some(Load {
        threads: across * p.m.div_ceil(8) * THREADS,
        group: THREADS,
        trips: 1.0,
        reads,
        written: (p.m * p.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_fused_launches(p: &TrellisPrepFused, step: &Step) -> Vec<Launch> {
    let across = if (p.flags & 32) != 0 { 1 } else { p.k / BLOCK };
    let shape = Shape::grid((across, p.m.div_ceil(8)), THREADS);
    let (w, b, suh0) = tessera_cuda_trellis_a8::norm_input_slots(p.flags);
    let opt = |slot: Option<usize>| slot.map_or(step.read(0), |i| step.read(i));
    let suh = |i: usize| match p.flags & 64 {
        0 => step.read(0),
        _ => step.read(suh0 + if p.count > i { i } else { 0 }),
    };
    let args = vec![
        step.read(0),
        opt(w),
        opt(b),
        suh(0),
        suh(1),
        suh(2),
        suh(3),
        step.out(),
        Arg::count(p.m),
        Arg::count(p.k),
        Arg::value(&p.eps),
        Arg::count(p.count),
        Arg::value(&p.flags),
    ];
    crate::one_launch(args, shape)
}

/// Prefill trellis plan settings.
#[derive(Clone, Copy)]
pub(crate) struct PrepCfg {
    pub mx8: bool,
    pub a8: u32,
    pub rocm: RocmSource,
    pub prep_blk: Option<u32>,
    pub red_blk: Option<u32>,
}

#[derive(Clone, Copy)]
struct NormSpec {
    x: T,
    w: Option<T>,
    b: Option<T>,
    eps: f32,
    center: bool,
    x_bf16: bool,
}

#[derive(Clone, Copy, Default)]
struct EpiRead {
    mode: u32,
    other: Option<Read>,
    bias2: Option<Read>,
    y_bf16: bool,
    o_bf16: bool,
    clamp_bits: u32,
}

impl EpiRead {
    fn from_epi(epi: Epi) -> Self {
        Self {
            mode: epi.mode,
            other: epi.other.map(Read::Node),
            bias2: epi.bias2.map(Read::Node),
            y_bf16: epi.y_bf16,
            o_bf16: epi.o_bf16,
            clamp_bits: 0,
        }
    }
}

fn plain_1d(tree: &Tree, t: T, width: usize) -> Option<bool> {
    if tree.elements(t) != width || tree.node(t).shape.last() != Some(&width) {
        return None;
    }
    match tree.node(t).form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn match_norm_input(tree: &Tree, h: T, m: usize, k: usize, allow_bf16: bool) -> Option<NormSpec> {
    let len = m * k;
    let node = tree.node(h);
    if !is_io(node.form, allow_bf16) || tree.elements(h) != len || node.shape.last() != Some(&k) {
        return None;
    }
    let (norm_t, b) = if node.term == Term::Stage(Stage::Add) && node.args.len() == 2 {
        let (a, c) = (node.args[0], node.args[1]);
        let pair = if tree.elements(a) == len && plain_1d(tree, c, k).is_some() {
            Some((a, c))
        } else if tree.elements(c) == len && plain_1d(tree, a, k).is_some() {
            Some((c, a))
        } else {
            None
        };
        let (nt, bt) = pair?;
        if tree.root(nt) {
            return None;
        }
        (nt, Some(bt))
    } else {
        (h, None)
    };
    let n_node = tree.node(norm_t);
    if n_node.shape.last() != Some(&k) {
        return None;
    }
    let (src, w, eps) = match n_node.term {
        Term::Stage(Stage::RmsNorm { eps }) => {
            let wt = n_node.args[1];
            plain_1d(tree, wt, k)?;
            (n_node.args[0], Some(wt), eps)
        }
        Term::Stage(Stage::Rms { eps }) => (n_node.args[0], None, eps),
        _ => return None,
    };
    let (x, center) = if !tree.root(src) && tree.node(src).term == Term::Stage(Stage::Center) {
        let c_node = tree.node(src);
        if c_node.shape.last() != Some(&k) {
            return None;
        }
        (c_node.args[0], true)
    } else {
        (src, false)
    };
    // Keep Mix + RmsNorm intact for fused residual-stream kernels.
    if !center
        && w.is_some()
        && b.is_none()
        && !tree.root(x)
        && matches!(tree.node(x).term, Term::Op(Op::Mix(_)))
    {
        return None;
    }
    if tree.elements(x) != len
        || tree.node(x).shape.last() != Some(&k)
        || !is_io(tree.node(x).form, allow_bf16)
    {
        return None;
    }
    let x_bf16 = allow_bf16 && tree.node(x).form.name() == "bf16";
    Some(NormSpec {
        x,
        w,
        b,
        eps,
        center,
        x_bf16,
    })
}

fn build_fused_prep(
    tree: &Tree,
    h: T,
    norm: Option<NormSpec>,
    suhs: &[T],
    [m, k]: [usize; 2],
    cfg: PrepCfg,
    extra: u32,
) -> Draft {
    let mut flags = extra | if suhs.is_empty() { 0 } else { 64 };
    let count = suhs.len().max(1);
    let mut reads = Vec::with_capacity(3 + suhs.len());
    let (eps, x_bf16) = if let Some(ns) = norm {
        flags |= 32 | if ns.center { 16 } else { 0 };
        reads.push(Read::Node(ns.x));
        for (opt, bit_has, bit_bf) in [(ns.w, 1, 2), (ns.b, 4, 8)] {
            if let Some(t) = opt {
                flags |= bit_has
                    | if tree.node(t).form.name() == "bf16" {
                        bit_bf
                    } else {
                        0
                    };
                reads.push(Read::Node(t));
            }
        }
        (ns.eps, ns.x_bf16)
    } else {
        reads.push(Read::Node(h));
        (0.0, tree.node(h).form.name() == "bf16")
    };
    reads.extend(suhs.iter().copied().map(Read::Node));
    if cfg.a8 != 0 {
        let spec = tessera_cuda_trellis_a8::FusedSpec {
            m,
            k,
            mode: cfg.a8,
            count,
            eps,
            flags,
            x_bf16,
            min_blocks: cfg.prep_blk,
        };
        return tessera_cuda_trellis_a8::fused_prep_draft(spec, reads);
    }
    let mx8 = !cfg.rocm.is_some() && cfg.mx8;
    let tune = DtrTune::at(&tree.knobs, plan_target(tree, m), "trellis_turned");
    let stream_mb = tune.prep_stream_mb();
    let out_bytes = count * m * k * if mx8 { 1 } else { 2 };
    let stream_bytes = out_bytes.saturating_add(if norm.is_some() {
        m * k * elem(x_bf16)
    } else {
        0
    });
    let stream_out = !cfg.rocm.is_some() && stream_mb > 0 && stream_bytes >= (stream_mb << 20);
    let rms = !cfg.rocm.is_some()
        && !mx8
        && norm.is_some_and(|n| !n.center)
        && matches!(suhs.len(), 1 | 2)
        && extra == 0
        && tune.prep_rms() != 0;
    let kernel = TrellisPrepFused {
        m,
        k,
        count,
        eps,
        flags,
        min_blocks: rms
            .then(|| tune.prep_rms_min_blocks())
            .flatten()
            .map(|v| v as u32)
            .or(cfg.prep_blk),
        rms_unroll: rms.then(|| tune.prep_rms_unroll()),
        mx8,
        x_bf16,
        stream_out,
        rocm: cfg.rocm.is_some(),
    };
    Draft::new(kernel, reads, count * pre_len(m, k))
}

/// Finds shared norm and multi-suh prep for rotated trellis readers.
fn shared_prep_plan(
    tree: &Tree,
    at: T,
    h: T,
    [m, k]: [usize; 2],
    cfg: PrepCfg,
    absorb_norm: bool,
    my_suh: Option<T>,
) -> Option<(Draft, Vec<T>)> {
    let h_live = tree.outputs.iter().any(|(o, _)| *o == h) || tree.appends(h);
    let mut direct = 0usize;
    let mut all_mul = !h_live;
    for i in (h.0 + 1)..(tree.len() as u32) {
        let t = T(i);
        let n = tree.node(t);
        if n.args.contains(&h) {
            direct += 1;
            if tree.root(t) || n.term != Term::Stage(Stage::Mul) || n.args.first() != Some(&h) {
                all_mul = false;
            }
        }
    }
    if direct == 0 {
        return None;
    }
    let a8_norm_min = if cfg.a8 != 0 {
        let (on, min_rows) = tessera_cuda_trellis_a8::fuse_cfg(tree, m);
        if !on || (cfg.a8 == 1 && k / BLOCK > tessera_cuda_trellis_a8::MAX_SINGLE_NBLK) {
            return None;
        }
        Some(min_rows)
    } else {
        None
    };
    let want_c = tree.compute_at(at);
    let tune = DtrTune::at(&tree.knobs, plan_target(tree, m), "trellis_turned");
    let mut found = 0usize;
    let mut suhs = Vec::with_capacity(direct.min(4));
    for i in (h.0 + 1)..(tree.len() as u32) {
        let t = T(i);
        let n = tree.node(t);
        if n.term != Term::Stage(Stage::Mul) {
            continue;
        }
        let Some(&prev) = n.args.first() else {
            continue;
        };
        if !matches!(
            tree.node(prev).term,
            Term::Stage(Stage::Hadamard { block }) if block as usize == BLOCK
        ) {
            continue;
        }
        let found_d = if cfg.rocm.is_some() {
            rocm_dense_pick(tree, t).map(Ok)
        } else {
            Dense::find_cuda(tree, t, BLOCK, true)
        };
        let Some(Ok(c)) = found_d else {
            continue;
        };
        let c_mx8 =
            want_c == Compute::Bf16 && crate::dense_mx8_ok(c.k2, c.book, tune.mx8_f16() != 0);
        let c_a8 = if cfg.a8 != 0 {
            tessera_cuda_trellis_a8::dense_mode(tree, t, &c, c_mx8)
        } else {
            0
        };
        if c.x == h
            && c.m == m
            && c.k == k
            && tree.compute_at(t) == want_c
            && (cfg.rocm.is_some() || (c_mx8 == cfg.mx8 && c_a8 == cfg.a8))
            && let Some([suh, _]) = c.turn
        {
            found += 1;
            suhs.push(suh);
        }
    }
    suhs.sort_by_key(|t| t.0);
    suhs.dedup();
    if suhs.is_empty() {
        return None;
    }
    if suhs.len() > 4 {
        if cfg.a8 == 0 {
            return None;
        }
        let pos = suhs.iter().position(|&s| Some(s) == my_suh)?;
        let start = (pos / 4) * 4;
        suhs = suhs[start..(start + 4).min(suhs.len())].to_vec();
        if suhs.len() < 2 {
            return None;
        }
    }
    let all_trellis = all_mul && found == direct;
    // Fuse norm only when all readers are rotated trellis.
    let (norm_fits_sm, max_direct) = if let Some(min_rows) = a8_norm_min {
        (m >= min_rows, 4)
    } else {
        (
            m >= tune.prep_norm_min_rows() && m * k >= tune.prep_norm_min_elems(),
            2,
        )
    };
    let can_absorb = absorb_norm && all_trellis && norm_fits_sm && direct <= max_direct;
    let norm = if can_absorb {
        match_norm_input(tree, h, m, k, true)
    } else {
        None
    };
    if norm.is_none() && suhs.len() < 2 {
        return None;
    }
    let draft = build_fused_prep(tree, h, norm, &suhs, [m, k], cfg, 0);
    Some((draft, suhs))
}

fn plain_prep_draft(d: &Dense, cfg: PrepCfg) -> Draft {
    let suh = d.turn.map(|[u, _]| u);
    let reads = [d.x].into_iter().chain(suh).map(Read::Node).collect();
    let prep = TrellisPrep {
        m: d.m,
        k: d.k,
        min_blocks: cfg.prep_blk,
        turned: d.turned(),
        pre_rotated: d.pre_rotated,
        mx8: !cfg.rocm.is_some() && cfg.mx8,
        x_bf16: d.x_bf16,
        rocm: cfg.rocm,
    };
    let plain = |reads| Draft::new(prep, reads, pre_len(d.m, d.k));
    tessera_cuda_trellis_a8::prep_or(d, cfg.a8, cfg.prep_blk, reads, plain)
}

/// Rows per ROCm prefill block: 128 only without padding.
pub(crate) fn rocm_pre_tile(tune: RocmTune<'_>, m: usize, n: usize) -> usize {
    let tail_ok = m >= 512 || m.is_multiple_of(256) || (m % 256) >= tune.pre_t256_tail_min();
    let nblk = n / BLOCK;
    if m >= 256 && tail_ok && m.div_ceil(256) * nblk >= tune.pre_t256_min_groups() {
        256
    } else if m > 64 && m.is_multiple_of(128) && (m / 128) * nblk >= tune.pre_full_grid() {
        128
    } else {
        64
    }
}

pub(crate) fn rocm_pre_ks(tune: RocmTune<'_>, m: usize, n: usize, k: usize) -> usize {
    let ibs = k / BLOCK;
    let tile = rocm_pre_tile(tune, m, n);
    let (full, mid) = (tune.pre_full_grid(), tune.pre_sk_mid_base());
    let base = (n / BLOCK) * m.div_ceil(tile);
    if tile == 256 || ibs < 4 || base >= full || (ibs < 8 && base > mid) {
        return 1;
    }
    let cap = if base <= 8 { 8 } else { 4 }.min(ibs / 2);
    let want = full.div_ceil(base).clamp(1, cap);
    pick_divisor(ibs, want, cap)
}

/// ROCm sites: whole widths, or book 3 to `k2` 8.
pub(crate) fn rocm_dense_pick(tree: &Tree, at: T) -> Option<Dense> {
    dense_pick(tree, at).filter(|d| !is_k2_form(d.k2, d.book) || (d.book == 3 && d.k2 <= 8))
}

/// As `rocm_dense_pick`, also accepting pre-rotated inputs.
pub(crate) fn rocm_dense_pick_pre(tree: &Tree, at: T) -> Option<Dense> {
    dense_pick_pre(tree, at).filter(|d| !is_k2_form(d.k2, d.book) || (d.book == 3 && d.k2 <= 8))
}

pub fn resolve_tile(tree: &Tree, rule: &str, m: usize, n: usize) -> Result<usize, String> {
    match crate::tune::DtrTune::at(&tree.knobs, crate::plan_target(tree, m), rule).prefill_tile() {
        Some(v @ (32 | 64 | 96 | 128)) => Ok(v),
        Some(v) => Err(format!("prefill_tile={v} (requires 32, 64, 96, or 128)")),
        None => Ok(dtr_pre_tile(tree, rule, m, n)),
    }
}

pub(super) fn resolve_blk(tune: DtrTune<'_>, tile: usize, _d: &Dense, rocm: bool) -> Option<u32> {
    if rocm {
        return None;
    }
    match tile {
        32 => tune.t4_min_blocks(),
        64 => tune.t8_min_blocks(),
        96 => tune.t12_min_blocks(),
        128 => tune.t16_min_blocks(),
        _ => None,
    }
    .or_else(|| tune.min_blocks())
    .map(|v| v as u32)
}

#[allow(
    clippy::too_many_arguments,
    reason = "trellis draft builder takes site and epilogue state"
)]
fn append_trellis_drafts(
    drafts: &mut Vec<Draft>,
    tree: &Tree,
    d: &Dense,
    xpre: Read,
    xslot: u32,
    epi: EpiRead,
    rot_out: Option<T>,
    cfg: PrepCfg,
) -> Result<usize, String> {
    let (m, n, k, turned, cuda) = (d.m, d.n, d.k, d.turned(), !cfg.rocm.is_some());
    let rule = if turned {
        "trellis_turned"
    } else {
        "trellis_mma"
    };
    let tune = DtrTune::at(&tree.knobs, plan_target(tree, m), rule);
    let rocm_tune = RocmTune::at(&tree.knobs, plan_target(tree, m));
    let mut tile = if !cuda {
        rocm_pre_tile(rocm_tune, m, n)
    } else {
        resolve_tile(tree, rule, m, n)?
    };
    // Downshift tile on small-K narrow-N CUDA sites.
    if cuda && k / BLOCK < tune.prefill_down_max_ibs() {
        let nblk = n / BLOCK;
        if tune.prefill_tile().is_none() {
            if tile == 128 && m.div_ceil(128) * nblk <= tune.prefill_t128_down_groups() {
                tile = 64;
            }
            if tile == 64 && m.div_ceil(64) * nblk < tune.prefill_t64_down_groups() {
                tile = 32;
            }
        }
    }
    let ks = if cuda {
        cuda_pre_ks(tree, rule, m, n, k, tile)?
    } else if turned && matches!((d.book, d.bits), (1 | 2, 2..=4) | (0, 4) | (3, _)) {
        rocm_pre_ks(rocm_tune, m, n, k)
    } else {
        1
    };
    let pre_blk = resolve_blk(tune, tile, d, !cuda);
    let svh = d.turn.map(|[_, v]| Read::Node(v));
    let out_len = if rot_out.is_some() {
        if cfg.a8 == 2 {
            tessera_cuda_trellis_a8::xpre_len(m, n, 2, false)
        } else {
            pre_len(m, n)
        }
    } else {
        m * n
    };
    let slot_bits = xslot << EPI_SLOT_SHIFT;
    let mx8 = cuda && cfg.mx8;
    let pre_tma = cuda && !mx8 && cfg.a8 == 0 && !crate::is_q7x(d.book) && tune.pre_tma() != 0;
    let split = TrellisPreMma {
        m,
        n,
        k,
        ks,
        tile,
        min_blocks: pre_blk,
        bits: d.k2,
        book: d.book,
        turned,
        y_bf16: false,
        rocm: cfg.rocm,
        mx8,
        mode: slot_bits,
        o_bf16: false,
        rot_out: false,
        swizzle: tune.prefill_swizzle(),
        a8: cfg.a8,
        out_stream_mb: tune.out_stream_mb(),
        w_keep_l2: tune.w_keep_l2(),
        pre_tma,
        clamp_bits: 0,
        form: d.form,
    };
    let tail_reads = |head: &[Read]| {
        head.iter()
            .copied()
            .chain(svh)
            .chain(epi.other)
            .chain(epi.bias2)
            .chain(rot_out.map(Read::Node))
            .collect::<Vec<_>>()
    };
    if ks > 1 {
        let mma_idx = drafts.len();
        drafts.push(Draft::new(split, [xpre, Read::Node(d.w)], ks * m * n));
        let red = TrellisRedEpi {
            m,
            n,
            ks,
            turned,
            mode: epi.mode | if rot_out.is_some() { EPI_ROT_OUT } else { 0 },
            mx8,
            min_blocks: cfg.red_blk,
            y_bf16: rot_out.is_none() && epi.y_bf16,
            o_bf16: epi.o_bf16,
            clamp_bits: epi.clamp_bits,
            a8: if rot_out.is_some() && cfg.a8 == 2 {
                2
            } else {
                0
            },
            rocm: cfg.rocm,
        };
        let red_idx = drafts.len();
        drafts.push(Draft::new(
            red,
            tail_reads(&[Read::Draft(mma_idx)]),
            out_len,
        ));
        return Ok(red_idx);
    }
    let mma_idx = drafts.len();
    let mma = TrellisPreMma {
        ks: 1,
        y_bf16: rot_out.is_none() && epi.y_bf16,
        mode: epi.mode | slot_bits,
        o_bf16: epi.o_bf16,
        rot_out: rot_out.is_some(),
        clamp_bits: epi.clamp_bits,
        ..split
    };
    drafts.push(Draft::new(
        mma,
        tail_reads(&[xpre, Read::Node(d.w)]),
        out_len,
    ));
    Ok(mma_idx)
}

fn slot_of(suhs: &[T], target: T) -> Option<u32> {
    suhs.iter().position(|&s| s == target).map(|i| i as u32)
}

const ROCM_EPI_GEGLU: u32 = 512;

fn match_rocm_geglu_site(tree: &Tree, at: T, shape: [usize; 2]) -> Option<(Dense, Epi)> {
    let (gate_t, up_t) = match_geglu(tree, at, shape)?;
    if tree.compute_at(gate_t) != tree.compute_at(at) {
        return None;
    }
    let p = rocm_dense_pick(tree, gate_t)?;
    let epi = Epi {
        mode: EPI_MUL | ROCM_EPI_GEGLU,
        other: Some(up_t),
        o_bf16: tree.node(up_t).form.name() == "bf16",
        ..Epi::default()
    };
    Some((p, epi))
}

fn try_fuse_chain(
    tree: &Tree,
    at: T,
    d: &Dense,
    d_epi: Epi,
    cfg: PrepCfg,
) -> Option<Result<Vec<Draft>, String>> {
    let [d_suh, _] = d.turn?;
    if tree.root(d.x) || tree.compute_at(d.x) != tree.compute_at(at) {
        return None;
    }
    let rocm = cfg.rocm.is_some();
    let pick = if rocm {
        rocm_dense_pick
    } else {
        dense_pick_cuda
    };
    let allow_geglu = rocm && RocmTune::at(&tree.knobs, plan_target(tree, d.m)).chain_geglu() != 0;
    let (p, p_epi, clamp_bits) = allow_geglu
        .then(|| match_rocm_geglu_site(tree, d.x, [d.m, d.k]))
        .flatten()
        .map(|(p, e)| (p, e, 0))
        .or_else(|| {
            (!rocm)
                .then(|| match_clamped_relu2(tree, d.x, pick))
                .flatten()
        })
        .or_else(|| match_cuda_site(tree, d.x, pick).map(|(p, e)| (p, e, 0)))?;
    let mx8_f16 = DtrTune::at(&tree.knobs, plan_target(tree, d.m), "trellis_turned").mx8_f16() != 0;
    let bf16 = tree.compute_at(at) == Compute::Bf16;
    let mode_ok = |s: &Dense| {
        if rocm {
            return true;
        }
        let s_mx8 = bf16 && crate::dense_mx8_ok(s.k2, s.book, mx8_f16);
        if cfg.a8 != 0 {
            tessera_cuda_trellis_a8::dense_mode(tree, d.x, s, s_mx8) == cfg.a8
        } else {
            s_mx8 == cfg.mx8
        }
    };
    let same = (p.k2, p.book) == (d.k2, d.book);
    let pair = allow_geglu && p.book == 3 && p.k2 <= 8 && same;
    let mul1 = matches!(p.book, 1 | 2) && matches!(p.bits, 2..=4) && (!rocm || same);
    let ok = mul1
        || pair
        || (p.bits == 4 && p.book == 0 && (!rocm || same))
        || (!rocm && is_k2_form(p.k2, p.book));
    let sr2_owned = !rocm
        && cfg.a8 == 0
        && (p.book, p.bits, d.book, d.bits) == (1, 4, 1, 4)
        && epilogue::code(p_epi.mode) == EPI_RELU2
        && d_epi.mode == 0
        && bf16;
    if p_epi.bias2.is_some()
        || (!rocm && crate::shadow::yields(tree, d.x, &p, p_epi, "trellis_mma"))
        || (cfg.a8 == 1 && p_epi.mode == 0)
        || !p.turned()
        || !ok
        || !mode_ok(&p)
        || sr2_owned
        || (rocm && !pair && is_k2_form(d.k2, d.book))
        || (p.m, p.n) != (d.m, d.k)
    {
        return None;
    }
    let [p_suh, _] = p.turn?;
    let is_glu =
        epilogue::code(p_epi.mode) == EPI_SILU_MUL || (rocm && (p_epi.mode & ROCM_EPI_GEGLU) != 0);
    let (prep_d, p_slot, up) = if is_glu
        && let Some(up_t) = p_epi.other
        && !tree.root(up_t)
        && tree.compute_at(up_t) == tree.compute_at(at)
        && let Some(up) = pick(tree, up_t)
        && mode_ok(&up)
        && (!rocm || pair || !is_k2_form(up.k2, up.book))
        && (!rocm || (up.k2, up.book) == (p.k2, p.book))
        && (up.x, up.m, up.n, up.k) == (p.x, p.m, p.n, p.k)
        && let Some([up_suh, _]) = up.turn
    {
        let allow_pair = cfg.a8 == 0
            || (tessera_cuda_trellis_a8::fuse_cfg(tree, p.m).0
                && (cfg.a8 != 1 || p.k / BLOCK <= tessera_cuda_trellis_a8::MAX_SINGLE_NBLK));
        let (prep_d, up_slot, gate_slot) = if let Some((pd, suhs)) = shared_prep_plan(
            tree,
            d.x,
            p.x,
            [p.m, p.k],
            cfg,
            cfg.a8 == 0 || !tree.root(p.x),
            None,
        ) {
            (pd, slot_of(&suhs, up_suh)?, slot_of(&suhs, p_suh)?)
        } else if up_suh == p_suh {
            (plain_prep_draft(&up, cfg), 0, 0)
        } else if allow_pair {
            let mut suhs = [up_suh, p_suh];
            suhs.sort_by_key(|t| t.0);
            let pd = build_fused_prep(tree, p.x, None, &suhs, [p.m, p.k], cfg, 0);
            (pd, slot_of(&suhs, up_suh)?, slot_of(&suhs, p_suh)?)
        } else {
            return None;
        };
        (prep_d, gate_slot, Some((up, up_slot)))
    } else if let Some((pd, suhs)) =
        shared_prep_plan(tree, d.x, p.x, [p.m, p.k], cfg, !tree.root(p.x), None)
    {
        (pd, slot_of(&suhs, p_suh)?, None)
    } else {
        (plain_prep_draft(&p, cfg), 0, None)
    };
    let fuse = || -> Result<Vec<Draft>, String> {
        let mut drafts = vec![prep_d];
        let p_read = if let Some((up, up_slot)) = up {
            let up_bf16 = rocm && up.y_bf16;
            let up_idx = append_trellis_drafts(
                &mut drafts,
                tree,
                &up,
                Read::Draft(0),
                up_slot,
                EpiRead {
                    y_bf16: up_bf16,
                    ..EpiRead::default()
                },
                None,
                cfg,
            )?;
            EpiRead {
                mode: p_epi.mode,
                other: Some(Read::Draft(up_idx)),
                o_bf16: up_bf16,
                y_bf16: d.x_bf16,
                ..EpiRead::default()
            }
        } else {
            EpiRead {
                mode: p_epi.mode,
                other: p_epi.other.map(Read::Node),
                o_bf16: p_epi.o_bf16,
                y_bf16: d.x_bf16,
                clamp_bits,
                ..EpiRead::default()
            }
        };
        let p_rot = (cfg.a8 != 1).then_some(d_suh);
        let p_idx = append_trellis_drafts(
            &mut drafts,
            tree,
            &p,
            Read::Draft(0),
            p_slot,
            p_read,
            p_rot,
            cfg,
        )?;
        let xpre_next = if cfg.a8 == 1 {
            let prep2 = tessera_cuda_trellis_a8::prep_or(
                d,
                cfg.a8,
                cfg.prep_blk,
                vec![Read::Draft(p_idx), Read::Node(d_suh)],
                |_| unreachable!(),
            );
            drafts.push(prep2);
            drafts.len() - 1
        } else {
            p_idx
        };
        let epi = EpiRead::from_epi(d_epi);
        append_trellis_drafts(
            &mut drafts,
            tree,
            d,
            Read::Draft(xpre_next),
            0,
            epi,
            None,
            cfg,
        )?;
        Ok(drafts)
    };
    Some(fuse())
}

/// Plans prefill trellis drafts with fused prep and chains.
pub(crate) fn plan_trellis_pre(
    tree: &Tree,
    at: T,
    d: &Dense,
    epi: Epi,
    cfg: PrepCfg,
) -> Result<Vec<Draft>, String> {
    if !d.pre_rotated
        && (cfg.a8 == 0 || tessera_cuda_trellis_a8::chain_enabled(tree, d.m))
        && let Some(fused) = try_fuse_chain(tree, at, d, epi, cfg)
    {
        return fused;
    }
    let (prep_d, slot) = if d.pre_rotated {
        (plain_prep_draft(d, cfg), 0)
    } else if let Some([my_suh, _]) = d.turn
        && let Some((pd, suhs)) = shared_prep_plan(
            tree,
            at,
            d.x,
            [d.m, d.k],
            cfg,
            !tree.root(d.x),
            Some(my_suh),
        )
        && let Some(slot) = slot_of(&suhs, my_suh)
    {
        (pd, slot)
    } else if cfg.a8 == 0
        && let Some(raw) = match_split_silu(tree, d.x, [d.m, d.k])
    {
        let suh: Vec<T> = d.turn.map(|[u, _]| u).into_iter().collect();
        (
            build_fused_prep(tree, raw, None, &suh, [d.m, d.k], cfg, 128),
            0,
        )
    } else if cfg.rocm.is_some()
        && RocmTune::at(&tree.knobs, plan_target(tree, d.m)).prep_geglu() != 0
        && let Some((gate, up)) = match_geglu(tree, d.x, [d.m, d.k])
    {
        let suh = d.turn.map(|[u, _]| u);
        let reads: Vec<_> = [gate, up].into_iter().chain(suh).map(Read::Node).collect();
        let prep = RocmTrellisPrepGeglu {
            m: d.m,
            k: d.k,
            turned: d.turned(),
            x_bf16: tree.node(gate).form.name() == "bf16",
            o_bf16: tree.node(up).form.name() == "bf16",
            rocm: cfg.rocm,
        };
        (Draft::new(prep, reads, pre_len(d.m, d.k)), 0)
    } else {
        (plain_prep_draft(d, cfg), 0)
    };
    let mut drafts = vec![prep_d];
    append_trellis_drafts(
        &mut drafts,
        tree,
        d,
        Read::Draft(0),
        slot,
        EpiRead::from_epi(epi),
        None,
        cfg,
    )?;
    Ok(drafts)
}
