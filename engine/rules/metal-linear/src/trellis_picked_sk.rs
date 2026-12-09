//! Decode and split-K reduction for picked trellis experts on Metal.

use crate::trellis_metal::{BLOCK, DEC_SMEM, GUESS, THREADS, fixed};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T};

const REDUCE_THREADS: usize = 32;

/// Tuning parameters for split-K picked decode.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitConfig {
    pub(crate) splits: Option<usize>,
    pub(crate) goal: usize,
    pub(crate) min_k: usize,
    pub(crate) cap: usize,
}

/// Chooses the K-split factor for picked expert decode.
pub(crate) fn split_k_picked(cfg: SplitConfig, rows: usize, n: usize, k: usize) -> usize {
    let ibs = k / BLOCK;
    if ibs <= 1 {
        return 1;
    }
    if let Some(s) = cfg.splits {
        return s.min(ibs);
    }
    if k < cfg.min_k {
        return 1;
    }
    let base = (n / BLOCK) * rows;
    if base >= cfg.goal {
        return 1;
    }
    let want = cfg.goal.div_ceil(base.max(1)).clamp(1, cfg.cap).min(ibs);
    (2..=ibs.min(cfg.cap))
        .filter(|d| ibs.is_multiple_of(*d))
        .min_by_key(|d| (d.abs_diff(want), *d < want))
        .unwrap_or(want)
}

/// Picked expert matmuls on Metal. Zero `bits` means mixed.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "picked_metal_t" } else { "picked_metal" }),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = self.site.accepts(input, form),
    emits = crate::f32_only,
    needs = Needs::metal(THREADS, DEC_SMEM),
    order = Order::PerConfig,
    source = fixed(picked_entry(self)),
    launches = picked_launches,
    load = Some(self.site.load(BLOCK, THREADS)),
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.site.form.name(),
        (self.site.x_bf16, self.site.y_bf16, self.site.o_bf16),
    )),
)]
pub(crate) struct PickedTrellisMetal {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) book: u32,
}

fn picked_entry(p: &PickedTrellisMetal) -> &'static str {
    match (p.site.turned, p.book) {
        (true, 0) => "tm_pickmix_mcg_t",
        (true, 1) => "tm_pickmix_mul1_t",
        (true, 2) => "tm_pickmix_pmcgx_t",
        (true, 3) => "tm_pickmix_pmul1xf16_t",
        (true, 4) => "tm_pickmix_pmul1x_t",
        _ => "tm_picked_gen",
    }
}

fn picked_launches(p: &PickedTrellisMetal, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: p.site.n / BLOCK,
        down: p.site.rows,
        threads: THREADS,
    };
    let args = p.site.args(step, p.bits, p.book);
    vec![Launch { args, shape }]
}

/// Split-K partial product for rotated picked experts on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed("picked_metal_sk_t"),
    sizes = [self.site.rows, self.site.n, self.site.k, self.splits],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = sk_accepts,
    emits = crate::f32_only,
    needs = Needs::metal(THREADS, DEC_SMEM),
    order = Order::PerConfig,
    source = fixed(sk_entry(self.book)),
    launches = sk_launches,
    load = sk_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.splits,
        self.book,
        self.site.form.name(),
    )),
)]
struct PickedTrellisSkMetal {
    site: Coded,
    bits: u32,
    book: u32,
    splits: usize,
}

fn sk_entry(book: u32) -> &'static str {
    match book {
        0 => "tm_pick_sk_mcg_t",
        1 => "tm_pick_sk_mul1_t",
        3 => "tm_pick_sk_pmul1xf16_t",
        4 => "tm_pick_sk_pmul1x_t",
        _ => "tm_pick_sk_pmcgx_t",
    }
}

fn sk_accepts(k: &PickedTrellisSkMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 3 => form.name() == "f32",
        1 => form.name() == k.site.form.name(),
        2 => form.name() == "u32",
        _ => false,
    }
}

fn sk_load(k: &PickedTrellisSkMetal, _: usize) -> Option<Load> {
    let s = k.site;
    let out = s.rows * s.n;
    let mut load = Load {
        threads: (s.n / BLOCK) * k.splits * s.rows * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK).div_ceil(k.splits) as f64,
        reads: vec![
            s.form.bytes(out * s.k) as f64,
            (4 * (s.rows / s.repeat) * s.k) as f64,
            (4 * s.rows) as f64,
            (4 * s.rows * s.k) as f64,
        ],
        written: (4 * k.splits * out) as f64,
        flight: 1024.0,
        group_bytes: DEC_SMEM as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn sk_launches(k: &PickedTrellisSkMetal, step: &Step) -> Vec<Launch> {
    let s = k.site;
    let shape = Shape::Grid {
        across: (s.n / BLOCK) * k.splits,
        down: s.rows,
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        s.su_arg(step, 3),
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.k),
        Arg::count(s.count),
        Arg::count(s.repeat),
        Arg::count(s.first),
        Arg::value(&k.bits),
        Arg::count(k.splits),
    ];
    vec![Launch { args, shape }]
}

/// Deterministic split-K reduction, Hadamard rotation and post-op for picked experts.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_reduce",
    sizes = [self.site.rows, self.site.n, self.splits, self.site.post as usize + 1],
    work = self.site.rows * self.site.n * self.splits,
    guess = GUESS,
    accepts = red_accepts,
    emits = crate::f32_only,
    needs = Needs::metal(REDUCE_THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_pick_reduce"),
    launches = red_launches,
    load = red_load,
    load_key = tessera_lower::load_key((self.site.rows, self.site.n, self.splits, self.site.post)),
)]
struct MetalPickReduce {
    site: Coded,
    splits: usize,
}

fn red_accepts(_: &MetalPickReduce, input: usize, form: &dyn Stored) -> bool {
    form.name() == if input == 1 { "u32" } else { "f32" }
}

fn red_load(r: &MetalPickReduce, _: usize) -> Option<Load> {
    let s = r.site;
    let out = s.rows * s.n;
    let mut reads = vec![
        (4 * r.splits * out) as f64,
        (4 * s.rows) as f64,
        (4 * out) as f64,
    ];
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 => reads.push((4 * out) as f64),
        _ => {}
    }
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * REDUCE_THREADS,
        group: REDUCE_THREADS,
        trips: r.splits as f64,
        reads,
        written: (4 * out) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn red_launches(r: &MetalPickReduce, step: &Step) -> Vec<Launch> {
    let s = r.site;
    let extra = if s.has_extra() {
        step.read(3)
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        step.read(1),
        s.sv_arg(step, 2),
        extra,
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.count),
        Arg::count(s.first),
        Arg::count(r.splits),
        Arg::value(&s.post),
    ];
    let shape = Shape::Grid {
        across: s.n / BLOCK,
        down: s.rows,
        threads: REDUCE_THREADS,
    };
    vec![Launch { args, shape }]
}

/// Split-K picked decode drafts: partial matmul followed by rotated reduction.
pub(crate) fn split_way(
    site: Coded,
    reads: &[T],
    (bits, book): (u32, u32),
    splits: usize,
) -> Vec<Draft> {
    let sk = PickedTrellisSkMetal {
        site,
        bits,
        book,
        splits,
    };
    let sk_reads = [
        Read::Node(reads[0]),
        Read::Node(reads[1]),
        Read::Node(reads[2]),
        Read::Node(reads[3]),
    ];
    let mut red_reads = vec![Read::Draft(0), Read::Node(reads[2]), Read::Node(reads[4])];
    if site.has_extra() {
        red_reads.push(Read::Node(reads[5]));
    }
    let red = MetalPickReduce { site, splits };
    vec![
        Draft::new(sk, sk_reads, splits * site.rows * site.n),
        Draft::new(red, red_reads, site.rows * site.n),
    ]
}
