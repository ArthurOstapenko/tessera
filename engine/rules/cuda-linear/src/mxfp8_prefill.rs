//! Blackwell high-occupancy MXFP8 prefill prep and matmul rules.

use crate::bf16_n256;
use tessera_device::epilogue::{self, EPI_ROW_SCALE_ADD, EPI_SIGMOID, has_bias2, has_other};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::{epi_accepts, push_epi_reads, x_accepts};
use tessera_linear::{Epi, MatmulBase, MmDims, check_mm_base_with, match_mm_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree, load_key,
};

struct PrefillSite {
    mat: T,
    x: T,
    w: T,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    x_bf16: bool,
    form: &'static dyn Stored,
}

impl MmDims for PrefillSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pick_split_k(
    base: usize,
    min_base: usize,
    target: usize,
    chunks: usize,
    min_div: usize,
    max_ks: usize,
    m: usize,
    n: usize,
) -> usize {
    if base >= min_base || chunks < 4 {
        return 1;
    }
    let out_bytes = m.saturating_mul(n).saturating_mul(4).max(1);
    let by_l2 = (8 * 1024 * 1024) / out_bytes;
    let cap = (chunks / min_div).min(max_ks).min(by_l2).max(1);
    target.div_ceil(base).clamp(1, cap)
}

fn pick_sk(m: usize, n: usize, k: usize) -> usize {
    pick_split_k(
        m.div_ceil(128) * n.div_ceil(128),
        MIN_GROUPS_128,
        TARGET_SK_GROUPS,
        k / 128,
        4,
        8,
        m,
        n,
    )
}

pub(crate) fn mm_prefill_launches(
    step: &Step,
    shape: Shape,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
) -> Vec<Launch> {
    let args = if ks > 1 {
        vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(m),
            Arg::count(n),
            Arg::count(k),
            Arg::count(ks),
        ]
    } else if mode == 0 {
        vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(m),
            Arg::count(n),
            Arg::count(k),
        ]
    } else {
        let pick = |ok, i| step.read(if ok { i } else { 0 });
        vec![
            step.read(0),
            step.read(1),
            pick(has_other(mode), 2),
            pick(has_bias2(mode), 3),
            step.out(),
            Arg::count(m),
            Arg::count(n),
            Arg::count(k),
            Arg::value(&mode),
        ]
    };
    vec![Launch { args, shape }]
}

/// Split-K reduction kernel for prefill matmuls.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.mxfp8 { "cuda_mm_mxfp8_reduce" } else { "cuda_mm_bf16_n256_reduce" },
    sizes = [self.m, self.n, self.ks],
    work = self.m * self.n * self.ks,
    accepts = split_red_accepts,
    emits = split_red_emits,
    needs = Needs {
        bf16_tile: !self.mxfp8,
        mxfp8_tile: self.mxfp8,
        ..needs(Backend::Cuda, 0, 256)
    },
    order = Order::PerConfig,
    source = split_red_source(self),
    launches = split_red_launches,
    shape = Shape::grid(((self.m * (self.n / 4)).div_ceil(256), 1), 256),
    load = split_red_load,
    load_key = load_key((self.mxfp8, self.m, self.n, self.ks, self.mode, self.y_bf16, self.o_bf16)),
    unproven,
)]
struct CudaSplitReduce {
    mxfp8: bool,
    m: usize,
    n: usize,
    ks: usize,
    mode: u32,
    y_bf16: bool,
    o_bf16: bool,
}

fn split_red_source(r: &CudaSplitReduce) -> tessera_lower::Source {
    let defs = io_defs(None, false, r.y_bf16, r.o_bf16);
    if r.mxfp8 {
        return mxfp8_prefill_source_with("cuda_mxfp8_reduce", defs);
    }
    let entry = match r.mode {
        0 => "cuda_bf16_red_plain",
        EPI_SIGMOID => "cuda_bf16_red_sig",
        _ => "cuda_bf16_red_epi",
    };
    bf16_n256::bf16_n256_source_with(entry, defs)
}

fn split_red_accepts(r: &CudaSplitReduce, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        _ => epi_accepts(r.mode, input, 1, r.o_bf16, form),
    }
}

fn split_red_emits(r: &CudaSplitReduce, form: &dyn Stored) -> bool {
    x_accepts(r.y_bf16, form)
}

fn split_red_launches(r: &CudaSplitReduce, step: &Step) -> Vec<Launch> {
    let pick = |ok, i| step.read(if ok { i } else { 0 });
    vec![Launch {
        args: vec![
            step.read(0),
            pick(has_other(r.mode), 1),
            pick(has_bias2(r.mode), 2),
            step.out(),
            Arg::count(r.m),
            Arg::count(r.n),
            Arg::count(r.ks),
            Arg::value(&r.mode),
        ],
        shape: r.shape().expect("a grid"),
    }]
}

fn split_red_load(r: &CudaSplitReduce, _: usize) -> Option<Load> {
    let y_elem = if r.y_bf16 { 2 } else { 4 };
    let mut reads = vec![(4 * r.ks * r.m * r.n) as f64];
    push_epi_reads(&mut reads, r.mode, r.o_bf16, r.m, r.n);
    let groups = (r.m * (r.n / 4)).div_ceil(256);
    Some(Load {
        threads: groups * 256,
        group: 256,
        trips: r.ks as f64,
        reads,
        written: (y_elem * r.m * r.n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

pub(crate) fn split_red_draft(
    mxfp8: bool,
    m: usize,
    n: usize,
    ks: usize,
    epi: &Epi,
    partial_draft: usize,
) -> Draft {
    let red = CudaSplitReduce {
        mxfp8,
        m,
        n,
        ks,
        mode: epi.mode,
        y_bf16: epi.y_bf16,
        o_bf16: epi.o_bf16,
    };
    let reads = [Read::Draft(partial_draft)]
        .into_iter()
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node));
    Draft::new(red, reads, m * n)
}

const SRC: &str = include_str!("mxfp8_prefill.cu");
const SMEM_256: usize = 81_952;
const SMEM_128: usize = 37_904;
const MIN_ROWS_256: usize = 256;
const MIN_ROWS_128: usize = 128;
const MIN_GROUPS_256: usize = 48;
const MIN_GROUPS_128: usize = 48;
const TARGET_SK_GROUPS: usize = 96;

pub(crate) const MAX_M: usize = (u32::MAX as usize) - 256;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 128;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 256;

tessera_device::device_module!(
    pub(crate) mxfp8_prefill_source,
    pub(crate) mxfp8_prefill_source_with = Cuda(
        "mxfp8_prefill.kernel",
        SRC,
        &[("prefill_util.cuh", include_str!("prefill_util.cuh"))]
    )
);

fn pre_len(m: usize, k: usize) -> usize {
    m.div_ceil(128) * k * 33
}

fn prep_grid(m: usize, k: usize) -> (usize, usize) {
    (k / 128, m.div_ceil(128) * 4)
}

pub(crate) fn check_bounds(m: usize, n: usize, k: usize, ks: usize) -> Option<()> {
    if m < MIN_ROWS_128
        || n < 128
        || k == 0
        || ks == 0
        || m > MAX_M
        || n > MAX_N
        || k > MAX_K
        || !n.is_multiple_of(16)
        || !k.is_multiple_of(256)
    {
        return None;
    }
    u32::try_from(m).ok()?;
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(ks).ok()?;
    let nblk = k / 32;
    let row_bytes = nblk.checked_mul(33)?;
    n.checked_mul(row_bytes)?;
    let mb128 = m.div_ceil(128);
    let m_pad = mb128.checked_mul(128)?;
    let x_elems = m_pad.checked_mul(k)?;
    x_elems.checked_mul(4)?;
    (x_elems / 128).checked_mul(33)?.checked_mul(4)?;
    let out_elems = m.checked_mul(n)?;
    out_elems.checked_mul(ks)?.checked_mul(4)?;
    u32::try_from(mb128.checked_mul(4)?).ok()?;
    u32::try_from(n.div_ceil(128).checked_mul(ks)?).ok()?;
    u32::try_from((out_elems / 4).div_ceil(256)).ok()?;
    Some(())
}

/// Streaming MXFP8 activation quantizer (evict-first X loads, L2-cached xq/xs).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_mxfp8_prep",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, 128, 256)
    },
    order = Order::PerConfig,
    source = mxfp8_prefill_source_with(
        "cuda_mxfp8_prep",
        io_defs(None, self.x_bf16, false, false),
    ),
    launches = prep_launches,
    shape = Shape::grid(prep_grid(self.m, self.k), 256),
    load = prep_load,
    load_key = load_key((self.m, self.k, self.x_bf16)),
    shared,
    unproven,
)]
struct CudaMxfp8Prep {
    m: usize,
    k: usize,
    x_bf16: bool,
}

fn prep_accepts(p: &CudaMxfp8Prep, _: usize, form: &dyn Stored) -> bool {
    x_accepts(p.x_bf16, form)
}

fn f32_only<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn prep_launches(p: &CudaMxfp8Prep, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(p.m), Arg::count(p.k)],
        shape: p.shape().expect("a grid"),
    }]
}

fn prep_load(p: &CudaMxfp8Prep, _: usize) -> Option<Load> {
    let (gx, gy) = prep_grid(p.m, p.k);
    let groups = gx * gy;
    let x_elem = if p.x_bf16 { 2 } else { 4 };
    // Evict-first X loads keep quantized xq/xs L2-resident.
    let mut load = Load {
        threads: groups * 256,
        group: 256,
        trips: 1.0,
        reads: vec![(x_elem * p.m * p.k) as f64],
        written: 0.0,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

/// Blackwell MXFP8 prefill matmul (256x128 3-stage or 128x128 occ=2).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.big { "cuda_mm_mxfp8_256x128" } else if self.ks > 1 { "cuda_mm_mxfp8_128_sk" } else { "cuda_mm_mxfp8_128" },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mm_accepts,
    emits = mm_emits,
    needs = mm_needs(self),
    order = Order::PerConfig,
    source = mxfp8_prefill_source_with(mm_entry(self), io_defs(None, false, self.y_bf16, self.o_bf16)),
    launches = mm_launches,
    shape = mm_shape(self),
    load = mm_load,
    load_key = load_key((self.big, self.m, self.n, self.k, self.ks, self.mode, [self.y_bf16, self.o_bf16], self.form.name())),
    unproven,
)]
struct CudaMxfp8Mm {
    big: bool,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    y_bf16: bool,
    o_bf16: bool,
    form: &'static dyn Stored,
}

fn mm_entry(k: &CudaMxfp8Mm) -> &'static str {
    if k.big {
        if k.mode == 0 {
            "cuda_mxfp8_256x128_plain"
        } else {
            "cuda_mxfp8_256x128_epi"
        }
    } else if k.ks > 1 {
        "cuda_mxfp8_128_sk"
    } else if k.mode == 0 {
        "cuda_mxfp8_128_plain"
    } else {
        "cuda_mxfp8_128_epi"
    }
}

fn mm_needs(k: &CudaMxfp8Mm) -> Needs {
    if k.big {
        Needs {
            mxfp8_tile: true,
            dynamic_shared: SMEM_256,
            ..needs(Backend::Cuda, 0, 512)
        }
    } else {
        Needs {
            mxfp8_tile: true,
            ..needs(Backend::Cuda, SMEM_128, 256)
        }
    }
}

fn mm_shape(k: &CudaMxfp8Mm) -> Shape {
    if k.big {
        Shape::grid((k.n.div_ceil(128), k.m.div_ceil(256)), 512)
    } else {
        Shape::grid((k.n.div_ceil(128) * k.ks, k.m.div_ceil(128)), 256)
    }
}

fn mm_accepts(k: &CudaMxfp8Mm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        _ => epi_accepts(k.mode, input, 2, k.o_bf16, form),
    }
}

fn mm_emits(k: &CudaMxfp8Mm, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn mm_launches(k: &CudaMxfp8Mm, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    mm_prefill_launches(step, shape, k.m, k.n, k.k, k.ks, k.mode)
}

fn mm_load(k: &CudaMxfp8Mm, _: usize) -> Option<Load> {
    let (bm, group, shared, tile_bytes) = if k.big {
        (256, 512, 4.0, 10_240.0)
    } else {
        (128, 256, 0.0, 10_240.0)
    };
    let groups = k.n.div_ceil(128) * k.ks * k.m.div_ceil(bm);
    let y_elem = if k.ks > 1 {
        4 * k.ks
    } else if k.y_bf16 {
        2
    } else {
        4
    };
    let mut reads = vec![
        k.form.bytes(k.n * k.k) as f64,
        (4 * pre_len(k.m, k.k)) as f64,
    ];
    // Model sw=8 weight-group re-reads across M-tile waves.
    let m_tiles = k.m.div_ceil(bm);
    if k.ks == 1 && m_tiles > 1 {
        let n_groups = k.n.div_ceil(1024);
        let w_grp = k.form.bytes(k.n.min(1024) * k.k) as f64;
        reads.resize(reads.len() + n_groups * (m_tiles / 2), w_grp);
    }
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, k.o_bf16, k.m, k.n);
    }
    let mut load = Load {
        threads: groups * group,
        group,
        trips: (k.k / 64) as f64 / k.ks as f64,
        reads,
        written: (y_elem * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.held = 112.0;
    load.trip.shared = shared;
    load.trip.fp8_flops = (2 * bm * 128 * 64 / group) as f64;
    load.trip.loads = tile_bytes / (group as f64 * 16.0);
    load.trip.width = 16.0;
    Some(load)
}

fn pick_site(tree: &Tree, mat: T, min_rows: usize, min_n: usize, ks: usize) -> Option<PrefillSite> {
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        x_mx8,
        form,
    } = check_mm_base_with(tree, mat, true, false)?.ok()?;
    if x_mx8 || form.name() != "mxfp8" || m < min_rows || n < min_n {
        return None;
    }
    let ks = if ks == 0 { pick_sk(m, n, k) } else { ks };
    Some(PrefillSite {
        mat,
        x,
        w,
        m,
        n,
        k,
        ks,
        x_bf16,
        form,
    })
}

pub(crate) fn epi_supported(tree: &Tree, at: T, mat: T, epi: &Epi) -> bool {
    if epi.y_mx8 || epi.o_mx8 || epilogue::code(epi.mode) == EPI_ROW_SCALE_ADD {
        return false;
    }
    if epi.mode == 0 {
        return true;
    }
    if tree.node(mat).form.name() != "f32" {
        return false;
    }
    tree.node(at).args.iter().all(|&arg| {
        arg == mat
            || Some(arg) == epi.other
            || Some(arg) == epi.bias2
            || tree.node(arg).form.name() == "f32"
    })
}

fn prep_draft(site: &PrefillSite) -> Draft {
    let prep = CudaMxfp8Prep {
        m: site.m,
        k: site.k,
        x_bf16: site.x_bf16,
    };
    Draft::new(prep, [Read::Node(site.x)], pre_len(site.m, site.k))
}

fn direct_draft(site: &PrefillSite, epi: &Epi, big: bool) -> Vec<Draft> {
    let mm = CudaMxfp8Mm {
        big,
        m: site.m,
        n: site.n,
        k: site.k,
        ks: 1,
        mode: epi.mode,
        y_bf16: epi.y_bf16,
        o_bf16: epi.o_bf16,
        form: site.form,
    };
    let reads = [Read::Draft(0), Read::Node(site.w)]
        .into_iter()
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node));
    vec![prep_draft(site), Draft::new(mm, reads, site.m * site.n)]
}

fn propose_256(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_mm_site(tree, at, |tr, m| {
        let s = pick_site(tr, m, MIN_ROWS_256, 256, 1)?;
        if s.m.div_ceil(256) * s.n.div_ceil(128) < MIN_GROUPS_256 {
            return None;
        }
        check_bounds(s.m, s.n, s.k, 1)?;
        Some(s)
    })?;
    epi_supported(tree, at, site.mat, &epi).then(|| direct_draft(&site, &epi, true))
}

fn propose_128(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_mm_site(tree, at, |tr, m| {
        let s = pick_site(tr, m, MIN_ROWS_128, 128, 0)?;
        check_bounds(s.m, s.n, s.k, s.ks)?;
        Some(s)
    })?;
    if !epi_supported(tree, at, site.mat, &epi) {
        return None;
    }
    if site.ks > 1 {
        let mm = CudaMxfp8Mm {
            big: false,
            m: site.m,
            n: site.n,
            k: site.k,
            ks: site.ks,
            mode: 0,
            y_bf16: false,
            o_bf16: false,
            form: site.form,
        };
        return Some(vec![
            prep_draft(&site),
            Draft::new(
                mm,
                [Read::Draft(0), Read::Node(site.w)],
                site.ks * site.m * site.n,
            ),
            split_red_draft(true, site.m, site.n, site.ks, &epi, 1),
        ]);
    }
    Some(direct_draft(&site, &epi, false))
}

cuda_rule!("cuda_mm_mxfp8_256x128", propose_256);
cuda_rule!("cuda_mm_mxfp8_128", propose_128);
