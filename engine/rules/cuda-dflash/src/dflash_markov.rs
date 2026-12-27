//! Fused CUDA DSpark Markov and confidence head rules.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, grid_bounds_ok, plan_target};
use tessera_composites::dflash_markov::{
    AnchorMatch, ArgmaxMatch, ConfMatch, Kind, Matched, PackMatch, WinnerMatch, is_markov_root,
    match_markov,
};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Step, T, Tree, load_key,
};

pub const MARKOV_RULE: &str = "cuda_dspark_markov";

const DM_THREADS: usize = 128;
const DM_WARPS: usize = DM_THREADS / 32;
const ANCHOR_THREADS: usize = DM_THREADS;
const PACK_THREADS: usize = DM_THREADS;
const WINNER_THREADS: usize = DM_THREADS;
const MAX_STEPS: usize = 16;
const MAX_STEP_RANK: usize = 1024;
const MAX_WIDTH: usize = (u32::MAX as usize) - DM_THREADS * 4;

pub const MARKOV_ENTRIES: [&str; 10] = [
    "cuda_dspark_anchor",
    "cuda_dspark_argmax",
    "cuda_dspark_argmax_pair",
    "cuda_dspark_peaks",
    "cuda_dspark_reduce",
    "cuda_dspark_reduce_pair",
    "cuda_dspark_winner",
    "cuda_dspark_pack",
    "cuda_dspark_conf",
    "cuda_dspark_step_peaks",
];

tessera_lower::knob_table! {
    kernel "dspark_markov" as MarkovTune;
    single_max = 4096, knob 1..=1_048_576;
    single_max = 16384, chip "sm_121";
    peaks_parts = 128, knob 1..=1024;
    peaks_parts = 48, chip "sm_121";
    step_parts = 512, knob 1..=1024;
    step_parts = 480, chip "sm_121";
    step_p_tile = 8, knob 1..=16;
    step_p_tile = 16, chip "sm_121";
    step_fuse = 1, knob 0..=1;
    enabled = 1, knob 0..=1;
}

pub(crate) mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_lower::kernel_base! {
        kernel "dflash_markov";
        abstract {}
        concrete { dm_threads: DM_THREADS = 128; }
    }
    const fn required(_: &Port) -> &'static [&'static str] {
        &["dm_threads"]
    }
    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::check_markov(tree, at, port)
    }
}

tessera_lower::kernel_module! {
    file = "dflash_markov.cu",
    base = base,
    rule = "cuda_dspark_markov",
}

#[derive(Clone, Copy)]
struct MarkovCfg {
    single_max: usize,
    peaks_parts: usize,
    step_parts: usize,
    step_p_tile: usize,
    step_fuse: bool,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.entry(),
    sizes = [self.dims[0], self.dims[1], self.dims[2], self.dims[3]],
    work = self.work_elems(),
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = dm_accepts,
    emits = dm_emits,
    needs = dm_needs(self),
    source = PORT.source(self.tune, self.entry()),
    launches = dm_launches,
    load = dm_load,
    load_key = load_key((
        self.kind,
        self.dims,
        self.first,
        self.whole,
        self.n_reads,
        self.flags,
        self.p_tile,
        self.tune,
    )),
)]
struct DSparkMarkov {
    kind: Kind,
    dims: [usize; 4],
    first: usize,
    whole: usize,
    n_reads: u8,
    flags: u8,
    p_tile: u8,
    tune: base::Tune,
}

impl DSparkMarkov {
    fn entry(&self) -> &'static str {
        MARKOV_ENTRIES[self.kind as usize]
    }

    fn threads(&self) -> usize {
        match self.kind {
            Kind::Anchor => ANCHOR_THREADS,
            Kind::Pack => PACK_THREADS,
            Kind::Winner => WINNER_THREADS,
            _ => DM_THREADS,
        }
    }

    fn smem_bytes(&self) -> usize {
        match self.kind {
            Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks | Kind::Reduce | Kind::ReducePair => {
                DM_WARPS * 8
            }
            Kind::Conf => DM_WARPS * 4,
            Kind::StepPeaks => DM_WARPS * 16 * 8,
            _ => 0,
        }
    }

    fn step_p_tile(&self) -> usize {
        usize::from(self.p_tile.max(1)).min(self.dims[0].max(1))
    }

    fn step_dyn_smem(&self) -> usize {
        if self.kind == Kind::StepPeaks {
            let pt = self.step_p_tile();
            let rank = self.dims[2];
            if pt == 1 {
                return (rank * 2).next_multiple_of(16);
            }
            let p_pad = if pt <= 8 { 8 } else { 16 };
            let sm_x = (p_pad * ((rank >> 1) + 1) * 4).next_multiple_of(16);
            let w_stride = if rank.is_multiple_of(64) {
                64
            } else if rank.is_multiple_of(32) {
                32
            } else {
                24
            };
            let sm_w = DM_WARPS * 16 * w_stride * 2;
            sm_w + sm_x
        } else {
            0
        }
    }

    fn work_elems(&self) -> usize {
        let [d0, d1, d2, d3] = self.dims;
        match self.kind {
            Kind::Anchor => d0 * d2,
            Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks => d0 * d1,
            Kind::Reduce | Kind::ReducePair => d0 * d2,
            Kind::Winner | Kind::Pack => d0 * d1,
            Kind::Conf => d0 * d1 * (d2 + d3),
            Kind::StepPeaks => d0 * d1 * d2,
        }
    }

    fn grid_x(&self) -> usize {
        let [d0, d1, d2, d3] = self.dims;
        match self.kind {
            Kind::Anchor => (d0 * (d2 / 4)).div_ceil(ANCHOR_THREADS),
            Kind::Argmax | Kind::ArgmaxPair | Kind::Reduce | Kind::ReducePair => d0,
            Kind::Peaks => d0 * d2,
            Kind::Winner => d0.div_ceil(WINNER_THREADS),
            Kind::Pack => (d0 * d1).div_ceil(PACK_THREADS),
            Kind::Conf => d0 * d1,
            Kind::StepPeaks => d0.div_ceil(self.step_p_tile()) * d3,
        }
    }
}

fn dm_needs(k: &DSparkMarkov) -> Needs {
    Needs {
        dynamic_shared: k.step_dyn_smem(),
        ..PORT.module.needs(k.smem_bytes(), k.threads())
    }
}

fn dm_accepts(k: &DSparkMarkov, i: usize, f: &dyn Stored) -> bool {
    match k.kind {
        Kind::Anchor => match i {
            0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
            1 => f.name() == "u32",
            _ => false,
        },
        Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks => {
            i == 0 && form_bf16(f) == Some(flag_bf16(k.flags, 0))
        }
        Kind::Reduce | Kind::ReducePair | Kind::Winner => i == 0 && f.name() == "f32",
        Kind::Pack => i < usize::from(k.n_reads) && f.name() == "u32",
        Kind::Conf => match i {
            0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
            1 => form_bf16(f) == Some(flag_bf16(k.flags, 2)),
            2 => form_bf16(f) == Some(flag_bf16(k.flags, 3)),
            j if j < usize::from(k.n_reads) => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
            _ => false,
        },
        Kind::StepPeaks => match i {
            0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
            1 if flag_bf16(k.flags, 4) => f.name() == "int4_g32",
            1 => f.name() == "bf16",
            2 => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
            _ => false,
        },
    }
}

fn dm_emits(k: &DSparkMarkov, f: &dyn Stored) -> bool {
    match k.kind {
        Kind::Anchor => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
        Kind::Argmax | Kind::Reduce | Kind::Winner | Kind::Pack => f.name() == "u32",
        Kind::ArgmaxPair | Kind::Peaks | Kind::ReducePair | Kind::StepPeaks => f.name() == "f32",
        Kind::Conf => form_bf16(f) == Some(flag_bf16(k.flags, 4)),
    }
}

fn dm_launches(k: &DSparkMarkov, step: &Step) -> Vec<Launch> {
    let [d0, d1, d2, d3] = k.dims;
    let mut args = Vec::new();
    match k.kind {
        Kind::Anchor => args.extend([
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(k.whole),
            Arg::count(k.first),
            Arg::count(usize::from(k.flags)),
        ]),
        Kind::Argmax | Kind::ArgmaxPair => args.extend([
            step.read(0),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(k.first),
            Arg::count(k.whole),
            Arg::count(usize::from(k.flags)),
        ]),
        Kind::Peaks => args.extend([
            step.read(0),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(usize::from(k.flags)),
        ]),
        Kind::Reduce => args.extend([
            step.read(0),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(k.first),
            Arg::count(k.whole),
        ]),
        Kind::ReducePair => args.extend([
            step.read(0),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(k.first),
            Arg::count(k.whole),
            Arg::count(usize::from(k.flags)),
        ]),
        Kind::Winner => args.extend([
            step.read(0),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(k.whole),
            Arg::count(usize::from(k.flags)),
        ]),
        Kind::Pack => {
            let n = usize::from(k.n_reads);
            for i in 0..MAX_STEPS {
                args.push(step.read(if i < n { i } else { 0 }));
            }
            args.extend([step.out(), Arg::count(d0), Arg::count(d1)]);
        }
        Kind::Conf => {
            args.extend([step.read(0), step.read(1), step.read(2)]);
            let n_emb = usize::from(k.n_reads).saturating_sub(3);
            for i in 0..MAX_STEPS {
                args.push(step.read(if i < n_emb { 3 + i } else { 0 }));
            }
            args.extend([
                step.out(),
                Arg::count(d0),
                Arg::count(d1),
                Arg::count(d2),
                Arg::count(d3),
                Arg::count(usize::from(k.flags)),
            ]);
        }
        Kind::StepPeaks => args.extend([
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(k.whole),
            Arg::count(k.first),
            Arg::count(d3),
            Arg::count(k.step_p_tile()),
            Arg::count(usize::from(k.flags)),
        ]),
    }
    vec![Launch {
        args,
        shape: Shape::grid((k.grid_x(), 1), k.threads()),
    }]
}

fn dm_load(k: &DSparkMarkov, _: usize) -> Option<Load> {
    let [d0, d1, d2, d3] = k.dims;
    let b = |bit, n| flag_bytes(k.flags, bit, n);
    let (reads, written, trips) = match k.kind {
        Kind::Anchor => (vec![b(0, d0 * d2), (d0 * 4) as f64], b(1, d0 * d2), 1.0),
        Kind::Argmax => (
            vec![b(0, d0 * d1)],
            (d0 * 4) as f64,
            d1.div_ceil(DM_THREADS * 4) as f64,
        ),
        Kind::ArgmaxPair => (
            vec![b(0, d0 * d1)],
            (d0 * 8) as f64,
            d1.div_ceil(DM_THREADS * 4) as f64,
        ),
        Kind::Peaks => (
            vec![b(0, d0 * d1)],
            (d0 * d2 * 8) as f64,
            d1.div_ceil(d2.max(1) * DM_THREADS * 4) as f64,
        ),
        Kind::Reduce => (
            vec![(d0 * d2 * 8) as f64],
            (d0 * 4) as f64,
            d2.div_ceil(DM_THREADS) as f64,
        ),
        Kind::ReducePair => (
            vec![(d0 * d2 * 8) as f64],
            (d0 * 8) as f64,
            d2.div_ceil(DM_THREADS) as f64,
        ),
        Kind::Winner => (vec![(d0 * d1 * 8) as f64], (d0 * 4) as f64, d1 as f64),
        Kind::Pack => (vec![(d0 * d1 * 4) as f64], (d0 * d1 * 4) as f64, 1.0),
        Kind::Conf => (
            vec![
                b(0, d0 * d1 * d2),
                b(2, d2 + d3),
                b(3, 1),
                b(1, d0 * d1 * d3),
            ],
            b(4, d0 * d1),
            (d2 + d3).div_ceil(DM_THREADS * 4) as f64,
        ),
        Kind::StepPeaks => {
            let p_blocks = d0.div_ceil(k.step_p_tile());
            let w2_row = match flag_bf16(k.flags, 4) {
                true => d2 / 32 * 18,
                false => d2 * 2,
            };
            let g = (d2 / 8).next_power_of_two().clamp(1, 32);
            let rows_per_warp = 32 / g;
            let rows_per_cta = (DM_THREADS / 32) * rows_per_warp;
            let iters = d1.div_ceil(d3.max(1)).div_ceil(rows_per_cta).max(1);
            (
                vec![
                    b(0, d0 * d2),
                    (p_blocks * d1 * w2_row) as f64,
                    b(1, d0 * d1),
                ],
                (d0 * d3 * 8) as f64,
                (iters * d2.div_ceil(g * 8)) as f64,
            )
        }
    };
    let trip = if k.kind == Kind::StepPeaks {
        Ops {
            float: 16.0,
            loads: 1.0,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        }
    } else {
        Ops::default()
    };
    let th = k.threads();
    Some(Load {
        threads: k.grid_x() * th,
        group: th,
        group_bytes: k.smem_bytes() as f64,
        trips,
        trip,
        reads,
        written,
        flight: if k.kind == Kind::StepPeaks {
            32.0
        } else {
            th as f64
        },
    })
}

fn bounds_ok(grid_x: usize, threads: usize, counts: &[usize]) -> bool {
    grid_bounds_ok(grid_x, threads, counts, u32::MAX as usize)
}

fn build_anchor(m: AnchorMatch, tune: base::Tune) -> Option<Vec<Draft>> {
    if m.rank > MAX_WIDTH {
        return None;
    }
    let k = DSparkMarkov {
        kind: Kind::Anchor,
        dims: [m.picks, m.block, m.rank, 0],
        first: m.first,
        whole: m.vocab,
        n_reads: 2,
        flags: m.flags,
        p_tile: 0,
        tune,
    };
    bounds_ok(
        k.grid_x(),
        k.threads(),
        &[m.picks, m.block, m.rank, m.vocab, m.first, m.pb],
    )
    .then(|| vec![Draft::new(k, [m.table, m.ids], m.out_len)])
}

fn build_argmax(m: ArgmaxMatch, cfg: MarkovCfg, tune: base::Tune) -> Option<Vec<Draft>> {
    if m.rows == 0 || m.width == 0 || m.width > MAX_WIDTH {
        return None;
    }
    let reduce_kind = if m.pair {
        Kind::ReducePair
    } else {
        Kind::Reduce
    };
    if cfg.step_fuse
        && let Some(sa) = m.step_add
        && sa.rank <= MAX_STEP_RANK
    {
        let parts = m
            .width
            .div_ceil(128)
            .max(48)
            .min(cfg.step_parts)
            .clamp(1, m.width);
        let scratch_len = m.rows.checked_mul(parts)?.checked_mul(2)?;
        let sp = DSparkMarkov {
            kind: Kind::StepPeaks,
            dims: [m.rows, m.width, sa.rank, parts],
            first: sa.step_idx,
            whole: sa.n_steps,
            n_reads: 3,
            flags: sa.flags,
            p_tile: cfg.step_p_tile.clamp(1, 16) as u8,
            tune,
        };
        let reduce = DSparkMarkov {
            kind: reduce_kind,
            dims: [m.rows, m.width, parts, 0],
            first: m.first,
            whole: m.whole,
            n_reads: 1,
            flags: m.flags,
            p_tile: 0,
            tune,
        };
        let ok = bounds_ok(
            sp.grid_x(),
            sp.threads(),
            &[
                m.rows,
                m.width,
                sa.rank,
                parts,
                sa.n_steps,
                sa.step_idx,
                scratch_len,
            ],
        ) && bounds_ok(
            reduce.grid_x(),
            reduce.threads(),
            &[m.rows, m.width, parts, m.first, m.whole],
        );
        if ok {
            return Some(vec![
                Draft::new(
                    sp,
                    [
                        Read::Node(sa.emb),
                        Read::Node(sa.w2),
                        Read::Node(sa.base_src),
                    ],
                    scratch_len,
                ),
                Draft::new(reduce, [Read::Draft(0)], m.out_len),
            ]);
        }
    }
    if !(m.pair || flag_bf16(m.flags, 0)) {
        return None;
    }
    if m.width <= cfg.single_max {
        let kind = if m.pair {
            Kind::ArgmaxPair
        } else {
            Kind::Argmax
        };
        let k = DSparkMarkov {
            kind,
            dims: [m.rows, m.width, 0, 0],
            first: m.first,
            whole: m.whole,
            n_reads: 1,
            flags: m.flags,
            p_tile: 0,
            tune,
        };
        return bounds_ok(
            k.grid_x(),
            k.threads(),
            &[m.rows, m.width, m.first, m.whole],
        )
        .then(|| vec![Draft::new(k, [m.x], m.out_len)]);
    }
    let max_parts = if m.width.is_multiple_of(4) {
        m.width / 4
    } else {
        m.width
    };
    let parts = cfg.peaks_parts.min(max_parts).max(1);
    let scratch_len = m.rows.checked_mul(parts)?.checked_mul(2)?;
    let peaks = DSparkMarkov {
        kind: Kind::Peaks,
        dims: [m.rows, m.width, parts, 0],
        first: 0,
        whole: 0,
        n_reads: 1,
        flags: m.flags,
        p_tile: 0,
        tune,
    };
    let reduce = DSparkMarkov {
        kind: reduce_kind,
        dims: [m.rows, m.width, parts, 0],
        first: m.first,
        whole: m.whole,
        n_reads: 1,
        flags: m.flags,
        p_tile: 0,
        tune,
    };
    let ok = bounds_ok(
        peaks.grid_x(),
        peaks.threads(),
        &[m.rows, m.width, parts, m.first, m.whole, scratch_len],
    ) && bounds_ok(reduce.grid_x(), reduce.threads(), &[m.rows, m.width, parts]);
    ok.then(|| {
        vec![
            Draft::new(peaks, [Read::Node(m.x)], scratch_len),
            Draft::new(reduce, [Read::Draft(0)], m.out_len),
        ]
    })
}

fn build_winner(m: WinnerMatch, tune: base::Tune) -> Option<Vec<Draft>> {
    let k = DSparkMarkov {
        kind: Kind::Winner,
        dims: [m.rows, m.ranks, 0, 0],
        first: 0,
        whole: m.pad_bits,
        n_reads: 1,
        flags: m.flags,
        p_tile: 0,
        tune,
    };
    bounds_ok(k.grid_x(), k.threads(), &[m.rows, m.ranks])
        .then(|| vec![Draft::new(k, [m.gathered], m.rows)])
}

fn build_pack(m: PackMatch, tune: base::Tune) -> Option<Vec<Draft>> {
    let k = DSparkMarkov {
        kind: Kind::Pack,
        dims: [m.picks, m.steps, 0, 0],
        first: 0,
        whole: 0,
        n_reads: m.steps as u8,
        flags: 0,
        p_tile: 0,
        tune,
    };
    bounds_ok(k.grid_x(), k.threads(), &[m.picks, m.steps, m.out_len])
        .then(|| vec![Draft::new(k, m.leaves, m.out_len)])
}

fn build_conf(m: ConfMatch, tune: base::Tune) -> Option<Vec<Draft>> {
    if m.hidden > MAX_WIDTH || m.rank > MAX_WIDTH {
        return None;
    }
    let k = DSparkMarkov {
        kind: Kind::Conf,
        dims: [m.picks, m.steps, m.hidden, m.rank],
        first: 0,
        whole: 0,
        n_reads: m.reads.len() as u8,
        flags: m.flags,
        p_tile: 0,
        tune,
    };
    bounds_ok(
        k.grid_x(),
        k.threads(),
        &[m.picks, m.steps, m.hidden, m.rank, m.rows],
    )
    .then(|| vec![Draft::new(k, m.reads, m.rows)])
}

fn check_markov(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    if !is_markov_root(tree, at) {
        return None;
    }
    let rows_hint = tree.node(at).shape.first().copied().unwrap_or(1).max(1);
    let target = plan_target(tree, rows_hint);
    let mt = MarkovTune::at(&tree.knobs, target);
    if mt.enabled() == 0 {
        return None;
    }
    let cfg = MarkovCfg {
        single_max: mt.single_max(),
        peaks_parts: mt.peaks_parts(),
        step_parts: mt.step_parts(),
        step_p_tile: mt.step_p_tile(),
        step_fuse: mt.step_fuse() != 0,
    };
    let tune = port.tune(&tree.knobs, &target);
    let drafts = match match_markov(tree, at, MAX_STEPS)? {
        Matched::Anchor(m) => build_anchor(m, tune),
        Matched::Argmax(m) => build_argmax(m, cfg, tune),
        Matched::Winner(m) => build_winner(m, tune),
        Matched::Pack(m) => build_pack(m, tune),
        Matched::Conf(m) => build_conf(m, tune),
    }?;
    Some(Ok(drafts))
}
