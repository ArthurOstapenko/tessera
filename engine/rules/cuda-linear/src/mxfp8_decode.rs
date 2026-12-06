//! High-occupancy direct-FMA MXFP8 thin-decode (M = 1..4) CUDA rules.

use crate::plain_bf16;
use tessera_device::epilogue::{
    self, EPI_BIAS_ADD, EPI_GELU, EPI_GELU_TANH, EPI_ROW_SCALE_ADD, has_bias2, has_other,
};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Op, Order};
use tessera_linear::io::{epi_accepts, push_epi_reads, weight_x_accepts, x_accepts};
use tessera_linear::{Epi, MatmulBase, MmDims, check_mm_base, match_cuda_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree, load_key,
};

pub(crate) const SRC: &str = include_str!("mxfp8_decode.cu");
const WIDE_WARPS: usize = 4;
const SMEM_U32_PER_WARP: usize = 136;
const NARROW_MAX_N: usize = 512;
const NARROW_MIN_K: usize = 2048;
const NARROW8_MAX_N: usize = 512;
const NARROW8_MIN_K: usize = 4096;

pub(crate) const MAX_M: usize = 4;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 16;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 1024;

tessera_device::device_module!(
    mxfp8_decode_source,
    mxfp8_decode_source_with = Cuda("mxfp8_decode.kernel", SRC, crate::LINEAR_UTIL)
);

tessera_lower::knob_table! {
    kernel "cuda_mxfp8_decode" as DecodeTune;
    evict, knob 0..=1, unset;
    wide_warps = WIDE_WARPS, knob 1..=8;
    narrow_max_n = NARROW_MAX_N, knob 0..=8192;
    narrow_min_k = NARROW_MIN_K, knob 256..=16384;
    wide_m1_min_blocks, knob 1..=12, unset;
    wide_mn_min_blocks, knob 1..=7, unset;
    nar4_min_blocks, knob 1..=8, unset;
    nar8_min_blocks, knob 1..=4, unset;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DecKind {
    Wide,
    Nar4,
    Nar8,
}

impl DecKind {
    fn name(self) -> &'static str {
        match self {
            Self::Wide => "cuda_mxfp8_decode",
            Self::Nar4 | Self::Nar8 => "cuda_mxfp8_decode_narrow",
        }
    }

    fn warps(self, wide_warps: usize) -> usize {
        match self {
            Self::Wide => wide_warps,
            Self::Nar4 => 4,
            Self::Nar8 => 8,
        }
    }

    fn threads(self, wide_warps: usize) -> usize {
        self.warps(wide_warps) * 32
    }

    fn smem(self, m: usize, wide_warps: usize) -> usize {
        let w = self.warps(wide_warps);
        match self {
            Self::Wide => w * SMEM_U32_PER_WARP * 4,
            Self::Nar4 | Self::Nar8 => (w * SMEM_U32_PER_WARP + m * w) * 4,
        }
    }

    fn entry(self, m: usize) -> &'static str {
        match (self, m) {
            (Self::Wide, 1) => "cuda_mxfp8_dec_wide_m1",
            (Self::Wide, 2) => "cuda_mxfp8_dec_wide_m2",
            (Self::Wide, 3) => "cuda_mxfp8_dec_wide_m3",
            (Self::Wide, 4) => "cuda_mxfp8_dec_wide_m4",
            (Self::Nar4, 2) => "cuda_mxfp8_dec_nar4_m2",
            (Self::Nar4, 3) => "cuda_mxfp8_dec_nar4_m3",
            (Self::Nar4, 4) => "cuda_mxfp8_dec_nar4_m4",
            (Self::Nar8, 2) => "cuda_mxfp8_dec_nar8_m2",
            (Self::Nar8, 3) => "cuda_mxfp8_dec_nar8_m3",
            (Self::Nar8, 4) => "cuda_mxfp8_dec_nar8_m4",
            _ => unreachable!("mxfp8_decode invalid (kind, m)"),
        }
    }

    fn groups(self, n: usize, wide_warps: usize) -> usize {
        match self {
            Self::Wide => n.div_ceil(wide_warps),
            Self::Nar4 | Self::Nar8 => n,
        }
    }
}

pub(crate) fn check_bounds(m: usize, n: usize, k: usize) -> Option<()> {
    let ok = (1..=MAX_M).contains(&m)
        && (1..=MAX_N).contains(&n)
        && (1024..=MAX_K).contains(&k)
        && k.is_multiple_of(256);
    if !ok {
        return None;
    }
    for v in [m, n, k] {
        u32::try_from(v).ok()?;
    }
    n.checked_mul((k / 32).checked_mul(33)?)?;
    m.checked_mul(k)?.checked_mul(4)?;
    m.checked_mul(n)?.checked_mul(4)?;
    Some(())
}

/// Direct-FMA MXFP8 thin-decode kernel for `M = 1..4`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.name(),
    sizes = self.dims,
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = dec_accepts,
    emits = x_accepts(self.bf16[1], form),
    needs = dec_needs(self),
    order = Order::PerConfig,
    source = dec_source(self),
    launches = dec_launches,
    shape = Shape::grid(
        (self.kind.groups(self.dims[1], self.wide_warps), 1),
        self.kind.threads(self.wide_warps),
    ),
    load = dec_load,
    load_key = load_key((
        (self.kind, self.dims, self.mode, self.bf16, self.gb10),
        (self.form.name(), self.wide_warps, self.evict, self.min_blocks),
    )),
    unproven,
)]
struct CudaMxfp8Decode {
    kind: DecKind,
    dims: [usize; 3],
    mode: u32,
    bf16: [bool; 3],
    form: &'static dyn Stored,
    wide_warps: usize,
    evict: Option<u32>,
    min_blocks: Option<u32>,
    gb10: bool,
}

fn dec_source(k: &CudaMxfp8Decode) -> Source {
    let mut defs = Vec::new();
    if k.mode == 0 && k.dims[2].is_multiple_of(512) {
        defs.push(("MXD_PLAIN", 1));
    }
    defs.extend(k.evict.map(|v| ("MXD_EVICT", v as usize)));
    if k.kind == DecKind::Wide && k.wide_warps != WIDE_WARPS {
        defs.push(("MXD_WIDE_WARPS", k.wide_warps));
    }
    if let Some(blk) = k.min_blocks {
        let name = match (k.kind, k.dims[0]) {
            (DecKind::Wide, 1) => "MXD_WIDE_M1_BLK",
            (DecKind::Wide, _) => "MXD_WIDE_MN_BLK",
            (DecKind::Nar4, _) => "MXD_NAR4_BLK",
            (DecKind::Nar8, _) => "MXD_NAR8_BLK",
        };
        defs.push((name, blk as usize));
    }
    let io = io_defs(defs, k.bf16[0], k.bf16[1], k.bf16[2]);
    mxfp8_decode_source_with(k.kind.entry(k.dims[0]), io)
}

fn dec_needs(k: &CudaMxfp8Decode) -> Needs {
    let w = k.wide_warps;
    needs(Backend::Cuda, k.kind.smem(k.dims[0], w), k.kind.threads(w))
}

fn dec_accepts(k: &CudaMxfp8Decode, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return epi_accepts(k.mode, input, 2, k.bf16[2], form);
    }
    weight_x_accepts(input, k.bf16[0], k.form, form)
}

fn dec_launches(k: &CudaMxfp8Decode, step: &Step) -> Vec<Launch> {
    let [_, n, kk] = k.dims;
    let other = step.read(if has_other(k.mode) { 2 } else { 0 });
    let args = vec![
        step.read(0),
        step.read(1),
        other,
        step.out(),
        Arg::count(n),
        Arg::count(kk),
        Arg::value(&k.mode),
    ];
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn dec_load(k: &CudaMxfp8Decode, _: usize) -> Option<Load> {
    const HELD: [[f64; 8]; 3] = [
        [42.0, 53.0, 56.0, 72.0, 68.0, 80.0, 72.0, 80.0],
        [60.0, 72.0, 60.0, 72.0, 71.0, 80.0, 77.0, 80.0],
        [54.0, 55.0, 54.0, 55.0, 63.0, 64.0, 71.0, 76.0],
    ];
    let ([m, n, kk], [x_bf16, y_bf16, o_bf16]) = (k.dims, k.bf16);
    let (groups, threads) = (k.kind.groups(n, k.wide_warps), k.kind.threads(k.wide_warps));
    let (x_elem, y_elem) = (if x_bf16 { 2 } else { 4 }, if y_bf16 { 2 } else { 4 });
    let mut reads = vec![k.form.bytes(n * kk) as f64, (x_elem * m * kk) as f64];
    push_epi_reads(&mut reads, k.mode, o_bf16, m, n);
    let (ki, step_k) = match k.kind {
        DecKind::Wide => (0, 512.0),
        DecKind::Nar4 => (1, 2048.0),
        DecKind::Nar8 => (2, 4096.0),
    };
    let held = HELD[ki][(m - 1).min(3) * 2 + usize::from(!x_bf16)];
    let gb10_m1 = k.gb10 && m == 1;
    let x_loads = if gb10_m1 {
        if x_bf16 { 2.0 } else { 4.0 }
    } else {
        0.03125 * (m as f64)
    };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: (kk as f64 / step_k).max(1.0),
        trip: Ops {
            float: (20 * m) as f64,
            int: 16.0,
            loads: 1.03125 + x_loads,
            width: 16.0,
            fresh: if gb10_m1 { 0.9 } else { 1.0 },
            shared: 1.0,
            held,
            e4m3: 16.0,
            ..Ops::default()
        },
        reads,
        written: (y_elem * m * n) as f64,
        flight: 256.0,
        group_bytes: k.kind.smem(m, k.wide_warps) as f64,
    })
}

fn has_blocking_knobs(tree: &Tree, m: usize) -> bool {
    const M1: [&str; 7] = [
        "warps",
        "narrow_max_n",
        "narrow_warps",
        "prefetch",
        "load_hint",
        "unroll",
        "min_blocks",
    ];
    const MN: [&str; 4] = ["splits", "min_blocks", "wide_rows", "target_groups"];
    if m == 1 {
        return M1
            .iter()
            .any(|k| tree.knobs.get("fast_gemv_mxfp8", k).is_some());
    }
    MN.iter().any(|k| {
        tree.knobs.get("fast_mm_mxfp8", k).is_some()
            || tree.knobs.get("fast_mm_mxfp8_sk", k).is_some()
    })
}

fn dec_tune<'a>(tree: &'a Tree<'_>, m: usize) -> DecodeTune<'a> {
    let target = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    DecodeTune::at(&tree.knobs, target)
}

fn clamp_blk(v: Option<usize>, cap: usize, w: usize) -> Option<u32> {
    v.map(|b| b.min((cap / w).max(1)) as u32)
}

struct DecSite(MatmulBase);

impl MmDims for DecSite {
    fn dims(&self) -> (usize, usize) {
        (self.0.m, self.0.n)
    }
}

fn pick_mm_site(tree: &Tree, mat: T) -> Option<DecSite> {
    let base = check_mm_base(tree, mat, true)?.ok()?;
    if base.x_mx8 || base.form.name() != "mxfp8" || has_blocking_knobs(tree, base.m) {
        return None;
    }
    check_bounds(base.m, base.n, base.k)?;
    Some(DecSite(base))
}

fn propose_m1_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if has_blocking_knobs(tree, 1) || node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, w] = node.args[..] else { return None };
    let w_node = tree.leaf(w).then(|| tree.node(w))?;
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    if w_node.form.name() != "mxfp8"
        || k < 2048
        || !k.is_multiple_of(1024)
        || tree.elements(x) != k
        || crate::mxfp8_narrow::has_multi_sibling(tree, at)
    {
        return None;
    }
    check_bounds(1, n, k)?;
    let (x_bf16, y_bf16, tune) = (
        plain_bf16(tree.node(x).form)?,
        plain_bf16(node.form)?,
        dec_tune(tree, 1),
    );
    if n <= tune.narrow_max_n() {
        return None;
    }
    let wide_warps = tune.wide_warps();
    let kernel = CudaMxfp8Decode {
        kind: DecKind::Wide,
        dims: [1, n, k],
        mode: 0,
        bf16: [x_bf16, y_bf16, false],
        form: w_node.form,
        wide_warps,
        evict: tune.evict().map(|v| v as u32),
        min_blocks: clamp_blk(tune.wide_m1_min_blocks(), 48, wide_warps),
        gb10: tree.chip.starts_with("sm_121"),
    };
    Some(vec![Draft::new(kernel, [x, w], n)])
}

fn has_bf16_absorbed(tree: &Tree, at: T, skip: &[T]) -> bool {
    let mut stack: Vec<T> = tree
        .node(at)
        .args
        .iter()
        .copied()
        .filter(|a| !skip.contains(a))
        .collect();
    while let Some(u) = stack.pop() {
        let node = tree.node(u);
        if node.form.name() != "f32" {
            return true;
        }
        if node.term != Term::Op(Op::Matmul) {
            stack.extend(node.args.iter().copied().filter(|a| !skip.contains(a)));
        }
    }
    false
}

fn draft_mm(
    tree: &Tree,
    at: T,
    site: DecSite,
    epi: Epi,
    kind: DecKind,
    tune: DecodeTune<'_>,
) -> Option<Vec<Draft>> {
    let base = site.0;
    let code = epilogue::code(epi.mode);
    if epi.y_mx8
        || epi.o_mx8
        || has_bias2(epi.mode)
        || matches!(
            code,
            EPI_BIAS_ADD | EPI_GELU | EPI_GELU_TANH | EPI_ROW_SCALE_ADD
        )
    {
        return None;
    }
    if epi.mode != 0 {
        let mut skip = vec![base.x, base.w];
        skip.extend(epi.other);
        if has_bf16_absorbed(tree, at, &skip) {
            return None;
        }
    }
    let wide_warps = if kind == DecKind::Wide {
        tune.wide_warps()
    } else {
        WIDE_WARPS
    };
    let min_blocks = match (kind, base.m) {
        (DecKind::Wide, 1) => clamp_blk(tune.wide_m1_min_blocks(), 48, wide_warps),
        (DecKind::Wide, _) => clamp_blk(tune.wide_mn_min_blocks(), 28, wide_warps),
        (DecKind::Nar4, _) => tune.nar4_min_blocks().map(|v| v as u32),
        (DecKind::Nar8, _) => tune.nar8_min_blocks().map(|v| v as u32),
    };
    let kernel = CudaMxfp8Decode {
        kind,
        dims: [base.m, base.n, base.k],
        mode: epi.mode,
        bf16: [base.x_bf16, epi.y_bf16, epi.o_bf16],
        form: base.form,
        wide_warps,
        evict: tune.evict().map(|v| v as u32),
        min_blocks,
        gb10: tree.chip.starts_with("sm_121"),
    };
    let reads = [base.x, base.w].into_iter().chain(epi.other);
    Some(vec![Draft::new(kernel, reads, base.m * base.n)])
}

fn propose_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some(m1) = propose_m1_wide(tree, at) {
        return Some(m1);
    }
    let (site, epi) = match_cuda_site(tree, at, pick_mm_site)?;
    let tune = dec_tune(tree, site.0.m);
    if site.0.n <= tune.narrow_max_n() && site.0.k >= tune.narrow_min_k() {
        return None;
    }
    draft_mm(tree, at, site, epi, DecKind::Wide, tune)
}

fn propose_narrow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, pick_mm_site)?;
    let tune = dec_tune(tree, site.0.m);
    if site.0.n > tune.narrow_max_n() || site.0.k < tune.narrow_min_k() {
        return None;
    }
    let kind = if site.0.n <= NARROW8_MAX_N && site.0.k >= NARROW8_MIN_K {
        DecKind::Nar8
    } else {
        DecKind::Nar4
    };
    draft_mm(tree, at, site, epi, kind, tune)
}

cuda_rule!("cuda_mxfp8_decode", propose_wide);
cuda_rule!("cuda_mxfp8_decode_narrow", propose_narrow);
