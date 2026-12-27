//! Fused ROCm DSpark Markov and confidence head lowering rules.

use tessera_composites::dflash_bridge::{flag_bf16, flag_bytes, form_bf16};
use tessera_composites::dflash_markov::{
    ArgmaxMatch, Kind, Matched, StepAdd, is_markov_root, match_markov,
};
use tessera_device::{ROCM_LACKS, cuda_prefixed, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Lanes, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key, plan_target,
};

/// Lowering rule name registered for ROCm DSpark Markov.
pub const MARKOV_RULE: &str = "rocm_dspark_markov";

const MAX_STEPS: usize = 16;
const TC_WAVES: usize = 4;
const TC_STATIC_SMEM: usize = TC_WAVES * 16 * 64 * 2;
const STEP_TC_ENTRY: &str = "rocm_dspark_step_tc";

/// Kernel names exposed by the ROCm DSpark Markov rule.
pub const MARKOV_ENTRIES: [&str; 10] = [
    "rocm_dspark_anchor",
    "rocm_dspark_argmax",
    "rocm_dspark_argmax_pair",
    "rocm_dspark_peaks",
    "rocm_dspark_reduce",
    "rocm_dspark_reduce_pair",
    "rocm_dspark_winner",
    "rocm_dspark_pack",
    "rocm_dspark_conf",
    "rocm_dspark_step_peaks",
];

tessera_device::device_module!(
    rocm_markov_text = Rocm(
        "rocm_dflash_markov.kernel",
        include_str!("dflash_markov.cu");
        lanes = Lanes::OneOf(&[32, 64])
    )
);

tessera_device::device_module!(
    rocm_markov_tc_text = Rocm(
        "rocm_dflash_markov_tc.kernel",
        include_str!("dflash_markov_tc.cu");
        lanes = Lanes::Exactly(32)
    )
);

tessera_lower::knob_table! {
    kernel "rocm_dspark_markov" as MarkovTune;
    single_max = 16384, knob 1..=1_048_576;
    peaks_parts = 48, knob 1..=1024;
    step_parts = 256, knob 1..=1024;
    step_p_tile = 16, knob 1..=16;
    waves = 4, knob 1..=8;
    waves_per_eu, knob 1..=16, unset;
    step_tc = 1, knob 0..=1;
    step_fuse = 1, knob 0..=1;
    enabled = 1, knob 0..=1;
}

#[derive(Clone, Copy)]
enum OutForm {
    U32,
    F32,
    Flag(u8),
}

#[derive(Clone, Copy)]
enum InMode {
    Anchor,
    Scan,
    RawF32,
    Pack,
    Conf,
    Step,
}

#[derive(Clone, Copy)]
struct KindSpec {
    out: OutForm,
    smem_per_wave: u8,
    in_mode: InMode,
    buf_reads: u8,
    pad16: bool,
}

const fn ks(out: OutForm, smem: u8, in_mode: InMode, buf_reads: u8, pad16: bool) -> KindSpec {
    KindSpec {
        out,
        smem_per_wave: smem,
        in_mode,
        buf_reads,
        pad16,
    }
}

const SPECS: [KindSpec; 10] = [
    ks(OutForm::Flag(1), 0, InMode::Anchor, 2, false),
    ks(OutForm::U32, 8, InMode::Scan, 1, false),
    ks(OutForm::F32, 8, InMode::Scan, 1, false),
    ks(OutForm::F32, 8, InMode::Scan, 1, false),
    ks(OutForm::U32, 8, InMode::RawF32, 1, false),
    ks(OutForm::F32, 8, InMode::RawF32, 1, false),
    ks(OutForm::U32, 0, InMode::RawF32, 1, false),
    ks(OutForm::U32, 0, InMode::Pack, 0, true),
    ks(OutForm::Flag(4), 4, InMode::Conf, 3, true),
    ks(OutForm::F32, 8, InMode::Step, 3, false),
];

#[derive(Clone, Copy, Debug, Hash)]
struct SpanMeta {
    dims: [usize; 4],
    first: usize,
    whole: usize,
    reads: u8,
    flags: u8,
}

#[derive(Clone, Copy, Debug, Hash)]
struct GridCfg {
    lanes: u16,
    waves: u8,
    p_tile: u8,
    occ: Option<u8>,
    tc: bool,
}

#[derive(Clone, Copy)]
struct PlanCtx {
    single_max: usize,
    peaks_parts: usize,
    step_parts: usize,
    step_p_tile: usize,
    waves: usize,
    waves_per_eu: Option<u8>,
    lanes: usize,
    group_bytes: usize,
    rdna_wmma: bool,
    step_tc: bool,
    step_fuse: bool,
}

impl PlanCtx {
    fn from_tree(tree: &Tree, rows_hint: usize) -> Option<Self> {
        let mt = MarkovTune::at(&tree.knobs, plan_target(tree, rows_hint));
        let lanes = tree.lanes;
        if mt.enabled() == 0 || (lanes != 32 && lanes != 64) {
            return None;
        }
        let chip = tree.chip.as_str();
        Some(Self {
            single_max: mt.single_max(),
            peaks_parts: mt.peaks_parts(),
            step_parts: mt.step_parts(),
            step_p_tile: mt.step_p_tile(),
            waves: mt.waves(),
            waves_per_eu: mt.waves_per_eu().map(|v| v as u8),
            lanes,
            group_bytes: tree.group_bytes,
            rdna_wmma: chip.starts_with("gfx11") || chip.starts_with("gfx12"),
            step_tc: mt.step_tc() != 0,
            step_fuse: mt.step_fuse() != 0,
        })
    }

    fn eff_waves(&self) -> usize {
        self.waves.min(1024 / self.lanes).max(1)
    }

    fn max_width(&self) -> usize {
        let th = self.eff_waves().max(TC_WAVES) * self.lanes;
        (u32::MAX as usize) - th * 8
    }

    fn make(&self, kind: Kind, meta: SpanMeta, p_tile: usize, tc: bool) -> RocmMarkov {
        let waves = if tc { TC_WAVES } else { self.eff_waves() };
        RocmMarkov {
            kind,
            meta,
            cfg: GridCfg {
                lanes: self.lanes as u16,
                waves: waves as u8,
                p_tile: p_tile as u8,
                occ: self.waves_per_eu,
                tc,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = MARKOV_ENTRIES[self.kind as usize],
    sizes = [self.meta.dims[0], self.meta.dims[1], self.meta.dims[2], self.meta.dims[3]],
    work = self.grid_and_work().1,
    guess = GUESS * if self.cfg.tc { 0.05 } else { 0.1 },
    order = Order::PerConfig,
    accepts = accepts_form,
    emits = emits_form,
    needs = kernel_needs(self),
    source = kernel_source(self),
    launches = kernel_launches,
    load = kernel_load,
    load_key = load_key((self.kind, self.meta, self.cfg)),
)]
struct RocmMarkov {
    kind: Kind,
    meta: SpanMeta,
    cfg: GridCfg,
}

impl RocmMarkov {
    fn spec(&self) -> KindSpec {
        SPECS[self.kind as usize]
    }

    fn lanes(&self) -> usize {
        usize::from(self.cfg.lanes)
    }

    fn eff_waves(&self) -> usize {
        if self.cfg.tc {
            TC_WAVES
        } else {
            usize::from(self.cfg.waves).min(1024 / self.lanes()).max(1)
        }
    }

    fn threads(&self) -> usize {
        self.eff_waves() * self.lanes()
    }

    fn eff_p_tile(&self) -> usize {
        usize::from(self.cfg.p_tile.max(1)).min(self.meta.dims[0].max(1))
    }

    fn static_smem(&self) -> usize {
        if self.cfg.tc {
            TC_STATIC_SMEM
        } else {
            self.eff_waves() * usize::from(self.spec().smem_per_wave)
        }
    }

    fn dyn_smem(&self) -> usize {
        if self.kind != Kind::StepPeaks {
            return 0;
        }
        let rank = self.meta.dims[2];
        if self.cfg.tc {
            16 * (rank.next_multiple_of(16) + 8) * 2
        } else {
            wave_smem_bytes(self.eff_p_tile(), rank)
        }
    }

    fn grid_and_work(&self) -> (usize, usize) {
        let [d0, d1, d2, d3] = self.meta.dims;
        let th = self.threads();
        match self.kind {
            Kind::Anchor => ((d0 * (d2 / 4)).div_ceil(th), d0 * d2),
            Kind::Argmax | Kind::ArgmaxPair => (d0, d0 * d1),
            Kind::Peaks => (d0 * d2, d0 * d1),
            Kind::Reduce | Kind::ReducePair => (d0, d0 * d2),
            Kind::Winner => (d0.div_ceil(th), d0 * d1),
            Kind::Pack => ((d0 * d1).div_ceil(th), d0 * d1),
            Kind::Conf => (d0 * d1, d0 * d1 * (d2 + d3)),
            Kind::StepPeaks => (d0.div_ceil(self.eff_p_tile()) * d3, d0 * d1 * d2),
        }
    }

    fn fits_limits(&self, scalars: &[usize]) -> bool {
        let th = self.threads();
        let gx = self.grid_and_work().0;
        let lanes = self.lanes();
        let valid_lanes = (lanes == 32 || lanes == 64) && (!self.cfg.tc || lanes == 32);
        let valid_th = th > 0 && th <= 1024 && th.is_multiple_of(lanes);
        let valid_grid = gx > 0
            && gx
                .checked_mul(th)
                .and_then(|v| u32::try_from(v).ok())
                .is_some();
        valid_lanes && valid_th && valid_grid && scalars.iter().all(|&v| u32::try_from(v).is_ok())
    }
}

fn wave_smem_bytes(p_tile: usize, rank: usize) -> usize {
    (p_tile * rank * 2).next_multiple_of(16)
}

fn scan_vec_width(flags: u8, width: usize) -> usize {
    if flag_bf16(flags, 0) && width.is_multiple_of(8) {
        8
    } else if width.is_multiple_of(4) {
        4
    } else {
        1
    }
}

fn kernel_needs(k: &RocmMarkov) -> Needs {
    Needs {
        lanes: Lanes::Exactly(k.lanes()),
        group_bytes: k.static_smem(),
        dynamic_shared: k.dyn_smem(),
        group_threads: k.threads(),
        compiler: true,
        lacks: ROCM_LACKS,
        tile: k.cfg.tc,
        ..Needs::default()
    }
}

fn kernel_source(k: &RocmMarkov) -> Source {
    let occ = k.cfg.occ.map(|v| ("RDM_WAVES_PER_EU", usize::from(v)));
    if k.cfg.tc {
        let text = cuda_prefixed(rocm_markov_tc_text(32), occ);
        return Source::rocm(text, STEP_TC_ENTRY);
    }
    let defs = [Some(("RDM_WAVES", k.eff_waves())), occ];
    let text = cuda_prefixed(rocm_markov_text(k.lanes()), defs.into_iter().flatten());
    Source::rocm(text, MARKOV_ENTRIES[k.kind as usize])
}

fn accepts_form(k: &RocmMarkov, idx: usize, form: &dyn Stored) -> bool {
    let bf = |bit| form_bf16(form) == Some(flag_bf16(k.meta.flags, bit));
    let n_reads = usize::from(k.meta.reads);
    match k.spec().in_mode {
        InMode::Anchor => (idx == 0 && bf(0)) || (idx == 1 && form.name() == "u32"),
        InMode::Scan => idx == 0 && bf(0),
        InMode::RawF32 => idx == 0 && form.name() == "f32",
        InMode::Pack => idx < n_reads && form.name() == "u32",
        InMode::Conf => match idx {
            0 => bf(0),
            1 => bf(2),
            2 => bf(3),
            j if j < n_reads => bf(1),
            _ => false,
        },
        InMode::Step => {
            (idx == 0 && bf(0)) || (idx == 1 && form.name() == "bf16") || (idx == 2 && bf(1))
        }
    }
}

fn emits_form(k: &RocmMarkov, form: &dyn Stored) -> bool {
    match k.spec().out {
        OutForm::U32 => form.name() == "u32",
        OutForm::F32 => form.name() == "f32",
        OutForm::Flag(bit) => form_bf16(form) == Some(flag_bf16(k.meta.flags, bit)),
    }
}

fn kernel_launches(k: &RocmMarkov, step: &Step) -> Vec<Launch> {
    let m = k.meta;
    let [d0, d1, d2, d3] = m.dims;
    let fl = usize::from(m.flags);
    let spec = k.spec();
    let mut args = Vec::with_capacity(24);
    let base = usize::from(spec.buf_reads);
    for i in 0..base {
        args.push(step.read(i));
    }
    if spec.pad16 {
        let count = usize::from(m.reads).saturating_sub(base);
        for i in 0..MAX_STEPS {
            args.push(step.read(if i < count { base + i } else { 0 }));
        }
    }
    args.push(step.out());
    let scalars: &[usize] = match k.kind {
        Kind::Anchor => &[d0, d1, d2, m.whole, m.first, fl],
        Kind::Argmax | Kind::ArgmaxPair => &[d0, d1, m.first, m.whole, fl],
        Kind::Peaks => &[d0, d1, d2, fl],
        Kind::Reduce => &[d0, d1, d2, m.first, m.whole],
        Kind::ReducePair => &[d0, d1, d2, m.first, m.whole, fl],
        Kind::Winner => &[d0, d1, m.whole, fl],
        Kind::Pack => &[d0, d1],
        Kind::Conf => &[d0, d1, d2, d3, fl],
        Kind::StepPeaks => &[d0, d1, d2, m.whole, m.first, d3, k.eff_p_tile(), fl],
    };
    args.extend(scalars.iter().map(|&v| Arg::count(v)));
    let shape = Shape::grid((k.grid_and_work().0, 1), k.threads());
    vec![Launch { args, shape }]
}

struct Traffic {
    reads: Vec<f64>,
    written: f64,
    trips: f64,
    trip: Ops,
    flight: f64,
}

fn step_traffic(k: &RocmMarkov) -> Traffic {
    let [d0, d1, d2, d3] = k.meta.dims;
    let th = k.threads();
    let pt = k.eff_p_tile();
    let p_blks = d0.div_ceil(pt);
    let strips = if k.cfg.tc || pt == 1 {
        1
    } else {
        pt.div_ceil(4)
    };
    let reads = vec![
        flag_bytes(k.meta.flags, 0, d0 * d2),
        (p_blks * strips * d1 * d2 * 2) as f64,
        flag_bytes(k.meta.flags, 1, d0 * d1),
    ];
    let written = (d0 * d3 * 8) as f64;
    if k.cfg.tc {
        let v_tiles = d1.div_ceil(d3.max(1)).div_ceil(64).max(1);
        let trips = (v_tiles * d2.div_ceil(64)) as f64;
        let trip = Ops {
            bf16_flops: (16 * d2.min(64)) as f64,
            loads: 4.0,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        };
        return Traffic {
            reads,
            written,
            trips,
            trip,
            flight: 1024.0,
        };
    }
    let grp = (d2 / 8).next_power_of_two().clamp(1, k.lanes());
    let rows_cta = k.eff_waves() * (k.lanes() / grp);
    let iters = d1.div_ceil(d3.max(1)).div_ceil(rows_cta).max(1);
    let trips = (strips * iters * d2.div_ceil(grp * 8)) as f64;
    let trip = Ops {
        float: 16.0,
        loads: 1.0,
        fresh: 1.0,
        width: 16.0,
        ..Ops::default()
    };
    Traffic {
        reads,
        written,
        trips,
        trip,
        flight: (th * 4) as f64,
    }
}

fn scan_traffic(k: &RocmMarkov) -> Traffic {
    let [d0, d1, d2, _] = k.meta.dims;
    let th = k.threads();
    let fl = k.meta.flags;
    let step_el = th * scan_vec_width(fl, d1);
    let pair_bytes = matches!(k.kind, Kind::ArgmaxPair | Kind::ReducePair);
    let out_bytes = if pair_bytes { 8 } else { 4 };
    let (reads, written, trips, flight) = match k.kind {
        Kind::Argmax | Kind::ArgmaxPair => (
            vec![flag_bytes(fl, 0, d0 * d1)],
            (d0 * out_bytes) as f64,
            d1.div_ceil(step_el) as f64,
            th * 4,
        ),
        Kind::Peaks => (
            vec![flag_bytes(fl, 0, d0 * d1)],
            (d0 * d2 * 8) as f64,
            d1.div_ceil(d2.max(1) * step_el) as f64,
            th * 4,
        ),
        _ => (
            vec![(d0 * d2 * 8) as f64],
            (d0 * out_bytes) as f64,
            d2.div_ceil(th) as f64,
            th,
        ),
    };
    Traffic {
        reads,
        written,
        trips,
        trip: Ops::default(),
        flight: flight as f64,
    }
}

fn aux_traffic(k: &RocmMarkov) -> Traffic {
    let [d0, d1, d2, d3] = k.meta.dims;
    let th = k.threads();
    let fb = |bit, n| flag_bytes(k.meta.flags, bit, n);
    let (reads, written, trips) = match k.kind {
        Kind::Anchor => (vec![fb(0, d0 * d2), (d0 * 4) as f64], fb(1, d0 * d2), 1.0),
        Kind::Winner => (vec![(d0 * d1 * 8) as f64], (d0 * 4) as f64, d1 as f64),
        Kind::Pack => (vec![(d0 * d1 * 4) as f64], (d0 * d1 * 4) as f64, 1.0),
        _ => (
            vec![
                fb(0, d0 * d1 * d2),
                fb(2, d2 + d3),
                fb(3, 1),
                fb(1, d0 * d1 * d3),
            ],
            fb(4, d0 * d1),
            (d2 + d3).div_ceil(th * 4) as f64,
        ),
    };
    Traffic {
        reads,
        written,
        trips,
        trip: Ops::default(),
        flight: th as f64,
    }
}

fn kernel_load(k: &RocmMarkov, _: usize) -> Option<Load> {
    let tr = match k.kind {
        Kind::StepPeaks => step_traffic(k),
        Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks | Kind::Reduce | Kind::ReducePair => {
            scan_traffic(k)
        }
        Kind::Anchor | Kind::Winner | Kind::Pack | Kind::Conf => aux_traffic(k),
    };
    let th = k.threads();
    Some(Load {
        threads: k.grid_and_work().0 * th,
        group: th,
        group_bytes: (k.static_smem() + k.dyn_smem()) as f64,
        trips: tr.trips,
        trip: tr.trip,
        reads: tr.reads,
        written: tr.written,
        flight: tr.flight,
    })
}

fn emit_step_pair(
    m: &ArgmaxMatch,
    sa: &StepAdd,
    ctx: &PlanCtx,
    parts: usize,
    p_tile: usize,
    tc: bool,
) -> Option<[Draft; 2]> {
    let scratch_len = m.rows.checked_mul(parts)?.checked_mul(2)?;
    let sp_meta = SpanMeta {
        dims: [m.rows, m.width, sa.rank, parts],
        first: sa.step_idx,
        whole: sa.n_steps,
        reads: 3,
        flags: sa.flags,
    };
    let sp = ctx.make(Kind::StepPeaks, sp_meta, p_tile, tc);
    if sp.static_smem() + sp.dyn_smem() > ctx.group_bytes {
        return None;
    }
    let red_kind = if m.pair {
        Kind::ReducePair
    } else {
        Kind::Reduce
    };
    let red_meta = SpanMeta {
        dims: [m.rows, m.width, parts, 0],
        first: m.first,
        whole: m.whole,
        reads: 1,
        flags: m.flags,
    };
    let red = ctx.make(red_kind, red_meta, 0, false);
    let sp_lim = [
        m.rows,
        m.width,
        sa.rank,
        parts,
        sa.n_steps,
        sa.step_idx,
        scratch_len,
    ];
    let red_lim = [m.rows, m.width, parts, m.first, m.whole];
    if !sp.fits_limits(&sp_lim) || !red.fits_limits(&red_lim) {
        return None;
    }
    let reads = [
        Read::Node(sa.emb),
        Read::Node(sa.w2),
        Read::Node(sa.base_src),
    ];
    Some([
        Draft::new(sp, reads, scratch_len),
        Draft::new(red, [Read::Draft(0)], m.out_len),
    ])
}

fn emit_argmax(m: ArgmaxMatch, ctx: &PlanCtx) -> Option<Vec<Draft>> {
    if m.rows == 0 || m.width == 0 || m.width > ctx.max_width() {
        return None;
    }
    if ctx.step_fuse
        && let Some(sa) = m.step_add
        && !flag_bf16(sa.flags, 4)
    {
        let parts = m.width.div_ceil(128).min(ctx.step_parts).clamp(1, m.width);
        let tc_ok = ctx.step_tc && ctx.lanes == 32 && ctx.rdna_wmma && m.rows >= 2 && sa.rank >= 16;
        let tc_tile = ctx.step_p_tile.clamp(1, 16).min(m.rows);
        let tc_pair = tc_ok
            .then(|| emit_step_pair(&m, &sa, ctx, parts, tc_tile, true))
            .flatten();
        let avail = ctx.group_bytes.saturating_sub(ctx.eff_waves() * 8);
        let mut wt = ctx.step_p_tile.clamp(1, 16).min(m.rows);
        while wt > 0 && wave_smem_bytes(wt, sa.rank) > avail {
            wt -= 1;
        }
        let wave_pair = (wt > 0)
            .then(|| emit_step_pair(&m, &sa, ctx, parts, wt, false))
            .flatten();
        match (tc_pair, wave_pair) {
            (Some([t0, t1]), Some([w0, w1])) => {
                return Some(vec![t0.choice(0), t1.choice(0), w0.choice(1), w1.choice(1)]);
            }
            (Some(p), None) | (None, Some(p)) => return Some(p.into()),
            (None, None) => {}
        }
    }
    if !(m.pair || flag_bf16(m.flags, 0)) {
        return None;
    }
    if m.width <= ctx.single_max || (m.rows >= 32 && !m.pair) {
        let kind = if m.pair {
            Kind::ArgmaxPair
        } else {
            Kind::Argmax
        };
        let meta = SpanMeta {
            dims: [m.rows, m.width, 0, 0],
            first: m.first,
            whole: m.whole,
            reads: 1,
            flags: m.flags,
        };
        let k = ctx.make(kind, meta, 0, false);
        return k
            .fits_limits(&[m.rows, m.width, m.first, m.whole])
            .then(|| vec![Draft::new(k, [m.x], m.out_len)]);
    }
    let unit = scan_vec_width(m.flags, m.width);
    let cta_elems = ctx.eff_waves() * ctx.lanes * unit;
    let max_parts = m.width.div_ceil(cta_elems).max(1);
    let parts = ctx.peaks_parts.min(max_parts).max(1);
    let scratch_len = m.rows.checked_mul(parts)?.checked_mul(2)?;
    let pk = ctx.make(
        Kind::Peaks,
        SpanMeta {
            dims: [m.rows, m.width, parts, 0],
            first: 0,
            whole: 0,
            reads: 1,
            flags: m.flags,
        },
        0,
        false,
    );
    let red_kind = if m.pair {
        Kind::ReducePair
    } else {
        Kind::Reduce
    };
    let red = ctx.make(
        red_kind,
        SpanMeta {
            dims: [m.rows, m.width, parts, 0],
            first: m.first,
            whole: m.whole,
            reads: 1,
            flags: m.flags,
        },
        0,
        false,
    );
    let pk_ok = pk.fits_limits(&[m.rows, m.width, parts, m.first, m.whole, scratch_len]);
    let red_ok = red.fits_limits(&[m.rows, m.width, parts]);
    (pk_ok && red_ok).then(|| {
        vec![
            Draft::new(pk, [Read::Node(m.x)], scratch_len),
            Draft::new(red, [Read::Draft(0)], m.out_len),
        ]
    })
}

fn emit_single(
    ctx: &PlanCtx,
    kind: Kind,
    meta: SpanMeta,
    limits: &[usize],
    reads: Vec<T>,
    out_len: usize,
) -> Option<Vec<Draft>> {
    let k = ctx.make(kind, meta, 0, false);
    k.fits_limits(limits)
        .then(|| vec![Draft::new(k, reads, out_len)])
}

fn eval_rocm_markov(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if !is_markov_root(tree, at) {
        return None;
    }
    let rows_hint = tree.node(at).shape.first().copied().unwrap_or(1).max(1);
    let ctx = PlanCtx::from_tree(tree, rows_hint)?;
    let drafts = match match_markov(tree, at, MAX_STEPS)? {
        Matched::Argmax(m) => emit_argmax(m, &ctx),
        Matched::Anchor(m) => (m.rank <= ctx.max_width())
            .then(|| {
                let meta = SpanMeta {
                    dims: [m.picks, m.block, m.rank, 0],
                    first: m.first,
                    whole: m.vocab,
                    reads: 2,
                    flags: m.flags,
                };
                let lim = [m.picks, m.block, m.rank, m.vocab, m.first, m.pb];
                emit_single(
                    &ctx,
                    Kind::Anchor,
                    meta,
                    &lim,
                    vec![m.table, m.ids],
                    m.out_len,
                )
            })
            .flatten(),
        Matched::Winner(m) => {
            let meta = SpanMeta {
                dims: [m.rows, m.ranks, 0, 0],
                first: 0,
                whole: m.pad_bits,
                reads: 1,
                flags: m.flags,
            };
            emit_single(
                &ctx,
                Kind::Winner,
                meta,
                &[m.rows, m.ranks],
                vec![m.gathered],
                m.rows,
            )
        }
        Matched::Pack(m) => {
            let meta = SpanMeta {
                dims: [m.picks, m.steps, 0, 0],
                first: 0,
                whole: 0,
                reads: m.steps as u8,
                flags: 0,
            };
            emit_single(
                &ctx,
                Kind::Pack,
                meta,
                &[m.picks, m.steps, m.out_len],
                m.leaves,
                m.out_len,
            )
        }
        Matched::Conf(m) => (m.hidden <= ctx.max_width() && m.rank <= ctx.max_width())
            .then(|| {
                let meta = SpanMeta {
                    dims: [m.picks, m.steps, m.hidden, m.rank],
                    first: 0,
                    whole: 0,
                    reads: m.reads.len() as u8,
                    flags: m.flags,
                };
                let lim = [m.picks, m.steps, m.hidden, m.rank, m.rows];
                emit_single(&ctx, Kind::Conf, meta, &lim, m.reads, m.rows)
            })
            .flatten(),
    }?;
    Some(Ok(drafts))
}

rocm_rule!("rocm_dspark_markov", check = eval_rocm_markov);
