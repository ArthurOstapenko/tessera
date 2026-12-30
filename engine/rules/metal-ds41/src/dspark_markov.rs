//! Metal fused DSpark Markov and confidence head rules.

use tessera_composites::dflash_bridge::{flag_bf16, flag_bytes, form_bf16};
use tessera_composites::dflash_markov::{
    AnchorMatch, ArgmaxMatch, ConfMatch, Kind, MatchOpts, Matched, PackMatch, StepAdd, WinnerMatch,
    is_markov_root, match_markov_with,
};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::{Module, Target, included_text};
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Tree, load_key, plan_target,
};

/// Lowering rule name registered for Metal DSpark Markov.
pub const MARKOV_RULE: &str = "metal_dspark_markov";

/// Metal entry names for the 10 DSpark Markov kernels.
pub const MARKOV_ENTRIES: [&str; 10] = [
    "metal_dspark_anchor",
    "metal_dspark_argmax",
    "metal_dspark_argmax_pair",
    "metal_dspark_peaks",
    "metal_dspark_reduce",
    "metal_dspark_reduce_pair",
    "metal_dspark_winner",
    "metal_dspark_pack",
    "metal_dspark_conf",
    "metal_dspark_step_peaks",
];

const LANES: usize = 32;
const MAX_STEPS: usize = 16;
const MAX_WARPS: usize = 8;
const LACKS: &[Backend] = Backend::Metal.others();
const RAW_SRC: &str = include_str!("dspark_markov.metal");

static MARKOV_MODULE: Module = Module {
    krate: "metal-ds41",
    file: "dspark_markov.metal",
    rule: MARKOV_RULE,
    raw: RAW_SRC,
    flat: included_text,
    needs: Needs::NONE,
    defines: &[],
    entries: [&[], &[]],
};

tessera_lower::knob_table! {
    kernel "metal_dspark_markov" as MarkovTune;
    single_max = 16384, knob 1..=1_048_576;
    peaks_parts = 64, knob 1..=1024;
    peaks_parts = 80, chip "applegpu_g17d";
    step_parts = 256, knob 1..=1024;
    step_parts = 320, chip "applegpu_g17d";
    step_p_tile = 4, knob 1..=16;
    step_p_tile = 2, chip "applegpu_g17d";
    warps = 4, knob 1..=8;
    step_fuse = 1, knob 0..=1;
    enabled = 1, knob 0..=1;
}

fn pick_knob(tree: &Tree, target: &Target<'_>, name: &str, metal_val: usize) -> usize {
    if tree.knobs.lookup_at(MARKOV_RULE, name, target).is_some() {
        return metal_val;
    }
    tree.knobs
        .lookup_at("dspark_markov", name, target)
        .unwrap_or(metal_val)
}

#[derive(Clone, Copy)]
struct MarkovPlan {
    single_max: usize,
    peaks_parts: usize,
    step_parts: usize,
    step_p_tile: usize,
    warps: usize,
    group_bytes: usize,
    step_fuse: bool,
}

impl MarkovPlan {
    fn from_tree(tree: &Tree, rows_hint: usize) -> Option<Self> {
        let target = plan_target(tree, rows_hint);
        let mt = MarkovTune::at(&tree.knobs, target);
        if pick_knob(tree, &target, "enabled", mt.enabled()) == 0 {
            return None;
        }
        Some(Self {
            single_max: pick_knob(tree, &target, "single_max", mt.single_max()),
            peaks_parts: pick_knob(tree, &target, "peaks_parts", mt.peaks_parts()),
            step_parts: pick_knob(tree, &target, "step_parts", mt.step_parts()),
            step_p_tile: pick_knob(tree, &target, "step_p_tile", mt.step_p_tile()),
            warps: mt.warps().clamp(1, MAX_WARPS),
            group_bytes: tree.group_bytes,
            step_fuse: pick_knob(tree, &target, "step_fuse", mt.step_fuse()) != 0,
        })
    }

    fn max_width(&self) -> usize {
        (u32::MAX as usize) - self.warps * LANES * 8
    }
}

#[derive(Clone, Copy, Debug, Hash, Kernel)]
#[launch(
    crate = tessera_lower,
    name = MARKOV_ENTRIES[self.kind as usize],
    sizes = [self.dims[0], self.dims[1], self.dims[2], self.dims[3]],
    work = self.layout().0,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = accepts_in,
    emits = emits_out,
    needs = kernel_needs(self),
    source = Source::metal(MARKOV_MODULE.text(), kernel_entry(self)),
    launches = kernel_launches,
    load = kernel_load,
    load_key = load_key(*self),
)]
struct MetalMarkov {
    kind: Kind,
    warps: u8,
    p_tile: u8,
    flags: u8,
    reads: u8,
    dims: [usize; 4],
    first: usize,
    whole: usize,
}

impl MetalMarkov {
    fn threads(&self) -> usize {
        usize::from(self.warps.clamp(1, MAX_WARPS as u8)) * LANES
    }

    fn p_tile(&self) -> usize {
        usize::from(self.p_tile.max(1)).min(self.dims[0].max(1))
    }

    fn static_smem(&self) -> usize {
        match self.kind {
            Kind::Argmax
            | Kind::ArgmaxPair
            | Kind::Peaks
            | Kind::Reduce
            | Kind::ReducePair
            | Kind::StepPeaks => MAX_WARPS * 8,
            Kind::Conf => MAX_WARPS * 4,
            Kind::Anchor | Kind::Winner | Kind::Pack => 0,
        }
    }

    fn dyn_smem(&self) -> usize {
        if self.kind == Kind::StepPeaks {
            step_smem(self.p_tile(), self.dims[2])
        } else {
            0
        }
    }

    fn layout(&self) -> (usize, usize) {
        let [a, b, c, d] = self.dims;
        let th = self.threads();
        match self.kind {
            Kind::StepPeaks => (a * b * c, a.div_ceil(self.p_tile()) * d),
            Kind::Conf => (a * b * (c + d), a * b),
            Kind::Peaks => (a * b, a * c),
            Kind::Anchor => (a * c, (a * (c / 4)).div_ceil(th)),
            Kind::Pack => (a * b, (a * b).div_ceil(th)),
            Kind::Winner => (a * b, a.div_ceil(th)),
            Kind::Reduce | Kind::ReducePair => (a * c, a),
            Kind::Argmax | Kind::ArgmaxPair => (a * b, a),
        }
    }

    fn grid_x(&self) -> usize {
        self.layout().1
    }

    fn check_bounds(&self, scalars: &[usize]) -> bool {
        let th = self.threads();
        let gx = self.grid_x();
        gx > 0
            && th > 0
            && th <= 1024
            && gx
                .checked_mul(th)
                .and_then(|v| u32::try_from(v).ok())
                .is_some()
            && scalars.iter().all(|&v| u32::try_from(v).is_ok())
    }
}

fn step_smem(p_tile: usize, rank: usize) -> usize {
    (p_tile * rank * 2).next_multiple_of(16).max(16)
}

fn scan_width(flags: u8, width: usize) -> usize {
    match (flag_bf16(flags, 0), width & 7, width & 3) {
        (true, 0, _) => 8,
        (_, _, 0) => 4,
        _ => 1,
    }
}

fn kernel_entry(k: &MetalMarkov) -> &'static str {
    if k.kind != Kind::StepPeaks {
        return MARKOV_ENTRIES[k.kind as usize];
    }
    match (flag_bf16(k.flags, 4), k.p_tile()) {
        (true, 1) => "mdm_step_i4_p1",
        (true, 2) => "mdm_step_i4_p2",
        (true, _) => "mdm_step_i4_p4",
        (false, 1) => "mdm_step_bf_p1",
        (false, 2) => "mdm_step_bf_p2",
        (false, _) => "mdm_step_bf_p4",
    }
}

fn kernel_needs(k: &MetalMarkov) -> Needs {
    Needs {
        dynamic_shared: k.dyn_smem(),
        ..Needs::metal(k.threads(), k.static_smem())
    }
}

fn accepts_in(k: &MetalMarkov, idx: usize, form: &dyn Stored) -> bool {
    let bf = |bit| form_bf16(form) == Some(flag_bf16(k.flags, bit));
    let n = usize::from(k.reads);
    match k.kind {
        Kind::Anchor => (idx == 0 && bf(0)) || (idx == 1 && form.name() == "u32"),
        Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks => idx == 0 && bf(0),
        Kind::Reduce | Kind::ReducePair | Kind::Winner => idx == 0 && form.name() == "f32",
        Kind::Pack => idx < n && form.name() == "u32",
        Kind::Conf => match idx {
            0 => bf(0),
            1 => bf(2),
            2 => bf(3),
            j if j < n => bf(1),
            _ => false,
        },
        Kind::StepPeaks => {
            let w2 = if flag_bf16(k.flags, 4) {
                "int4_g32"
            } else {
                "bf16"
            };
            (idx == 0 && bf(0)) || (idx == 1 && form.name() == w2) || (idx == 2 && bf(1))
        }
    }
}

fn emits_out(k: &MetalMarkov, form: &dyn Stored) -> bool {
    match k.kind {
        Kind::Anchor => form_bf16(form) == Some(flag_bf16(k.flags, 1)),
        Kind::Argmax | Kind::Reduce | Kind::Winner | Kind::Pack => form.name() == "u32",
        Kind::ArgmaxPair | Kind::Peaks | Kind::ReducePair | Kind::StepPeaks => form.name() == "f32",
        Kind::Conf => form_bf16(form) == Some(flag_bf16(k.flags, 4)),
    }
}

fn push_bufs(args: &mut Vec<Arg>, step: &Step, k: &MetalMarkov) {
    let n = usize::from(k.reads);
    let fixed = match k.kind {
        Kind::Pack => 0,
        Kind::Anchor => 2,
        Kind::Conf | Kind::StepPeaks => 3,
        _ => 1,
    };
    for i in 0..fixed {
        args.push(step.read(i));
    }
    if matches!(k.kind, Kind::Pack | Kind::Conf) {
        let extra = n.saturating_sub(fixed);
        for slot in 0..MAX_STEPS {
            let src = if slot < extra { fixed + slot } else { 0 };
            args.push(step.read(src));
        }
    }
    args.push(step.out());
}

fn scalar_args(k: &MetalMarkov) -> ([usize; 8], usize) {
    let [a, b, c, d] = k.dims;
    let fl = usize::from(k.flags);
    match k.kind {
        Kind::Anchor => ([a, b, c, k.whole, k.first, fl, 0, 0], 6),
        Kind::Argmax | Kind::ArgmaxPair => ([a, b, k.first, k.whole, fl, 0, 0, 0], 5),
        Kind::Peaks => ([a, b, c, fl, 0, 0, 0, 0], 4),
        Kind::Reduce => ([a, b, c, k.first, k.whole, 0, 0, 0], 5),
        Kind::ReducePair => ([a, b, c, k.first, k.whole, fl, 0, 0], 6),
        Kind::Winner => ([a, b, k.whole, fl, 0, 0, 0, 0], 4),
        Kind::Pack => ([a, b, 0, 0, 0, 0, 0, 0], 2),
        Kind::Conf => ([a, b, c, d, fl, 0, 0, 0], 5),
        Kind::StepPeaks => ([a, b, c, k.whole, k.first, d, k.p_tile(), fl], 8),
    }
}

fn kernel_launches(k: &MetalMarkov, step: &Step) -> Vec<Launch> {
    let mut args = Vec::with_capacity(26);
    push_bufs(&mut args, step, k);
    let (vals, len) = scalar_args(k);
    for &v in &vals[..len] {
        args.push(Arg::count(v));
    }
    vec![Launch {
        args,
        shape: Shape::grid((k.grid_x(), 1), k.threads()),
    }]
}

fn step_geom(rank: usize, warps: usize, w2_int4: bool) -> (usize, usize, usize) {
    let k_unit = if w2_int4 { 32 } else { 8 };
    let grp = (rank / k_unit).next_power_of_two().clamp(1, LANES);
    let rows_tg = warps * (LANES / grp);
    (k_unit, grp, rows_tg)
}

fn step_load(k: &MetalMarkov) -> Load {
    let [picks, width, rank, parts] = k.dims;
    let th = k.threads();
    let pt = k.p_tile();
    let _ = picks.div_ceil(pt);
    let strips = pt.div_ceil(4);
    let w2_int4 = flag_bf16(k.flags, 4);
    let (k_unit, grp, rows_tg) = step_geom(rank, usize::from(k.warps), w2_int4);
    let (w2_row, trip) = if w2_int4 {
        (
            (rank / 32) * 18,
            Ops {
                float: 64.0,
                loads: 1.0,
                fresh: 1.0,
                width: 18.0,
                ..Ops::default()
            },
        )
    } else {
        (
            rank * 2,
            Ops {
                float: 16.0,
                loads: 1.0,
                fresh: 1.0,
                width: 16.0,
                ..Ops::default()
            },
        )
    };
    let iters = width.div_ceil(parts.max(1)).div_ceil(rows_tg).max(1);
    Load {
        threads: k.grid_x() * th,
        group: th,
        group_bytes: (k.static_smem() + k.dyn_smem()) as f64,
        trips: (strips * iters * rank.div_ceil(grp * k_unit)) as f64,
        trip,
        reads: vec![
            flag_bytes(k.flags, 0, picks * rank),
            (strips * width * w2_row) as f64,
            flag_bytes(k.flags, 1, picks * width),
        ],
        written: (picks * parts * 8) as f64,
        flight: (th * 4) as f64,
    }
}

fn kernel_load(k: &MetalMarkov, _: usize) -> Option<Load> {
    if k.kind == Kind::StepPeaks {
        return Some(step_load(k));
    }
    let [a, b, c, d] = k.dims;
    let th = k.threads();
    let fb = |bit, n| flag_bytes(k.flags, bit, n);
    let step_el = th * scan_width(k.flags, b);
    let (reads, written, trips) = match k.kind {
        Kind::Anchor => (vec![fb(0, a * c), (a * 4) as f64], fb(1, a * c), 1.0),
        Kind::Argmax => (
            vec![fb(0, a * b)],
            (a * 4) as f64,
            b.div_ceil(step_el) as f64,
        ),
        Kind::ArgmaxPair => (
            vec![fb(0, a * b)],
            (a * 8) as f64,
            b.div_ceil(step_el) as f64,
        ),
        Kind::Peaks => (
            vec![fb(0, a * b)],
            (a * c * 8) as f64,
            b.div_ceil(c.max(1) * step_el) as f64,
        ),
        Kind::Reduce => (
            vec![(a * c * 8) as f64],
            (a * 4) as f64,
            c.div_ceil(th) as f64,
        ),
        Kind::ReducePair => (
            vec![(a * c * 8) as f64],
            (a * 8) as f64,
            c.div_ceil(th) as f64,
        ),
        Kind::Winner => (vec![(a * b * 8) as f64], (a * 4) as f64, b as f64),
        Kind::Pack => (vec![(a * b * 4) as f64], (a * b * 4) as f64, 1.0),
        Kind::Conf => (
            vec![fb(0, a * b * c), fb(2, c + d), fb(3, 1), fb(1, a * b * d)],
            fb(4, a * b),
            (c + d).div_ceil(th * 4) as f64,
        ),
        Kind::StepPeaks => unreachable!(),
    };
    Some(Load {
        threads: k.grid_x() * th,
        group: th,
        group_bytes: k.static_smem() as f64,
        trips,
        trip: Ops::default(),
        reads,
        written,
        flight: th as f64,
    })
}

fn build_step(m: &ArgmaxMatch, sa: &StepAdd, plan: &MarkovPlan) -> Option<Vec<Draft>> {
    let w2_int4 = flag_bf16(sa.flags, 4);
    let k_align = if w2_int4 { 32 } else { 8 };
    if sa.rank == 0 || !sa.rank.is_multiple_of(k_align) {
        return None;
    }
    let avail = plan.group_bytes.saturating_sub(MAX_WARPS * 8);
    let mut pt = plan.step_p_tile.clamp(1, MAX_STEPS).min(m.rows);
    while pt > 0 && step_smem(pt, sa.rank) > avail {
        pt -= 1;
    }
    if pt == 0 {
        return None;
    }
    let (_, _, rows_tg) = step_geom(sa.rank, plan.warps, w2_int4);
    let parts = m
        .width
        .div_ceil(rows_tg.max(16))
        .min(plan.step_parts)
        .clamp(1, m.width);
    let scratch_len = m.rows.checked_mul(parts)?.checked_mul(2)?;
    let sp = MetalMarkov {
        kind: Kind::StepPeaks,
        dims: [m.rows, m.width, sa.rank, parts],
        first: sa.step_idx,
        whole: sa.n_steps,
        reads: 3,
        flags: sa.flags,
        p_tile: pt as u8,
        warps: plan.warps as u8,
    };
    let red = MetalMarkov {
        kind: if m.pair {
            Kind::ReducePair
        } else {
            Kind::Reduce
        },
        dims: [m.rows, m.width, parts, 0],
        first: m.first,
        whole: m.whole,
        reads: 1,
        flags: m.flags,
        p_tile: 0,
        warps: plan.warps as u8,
    };
    let sp_ok = sp.check_bounds(&[
        m.rows,
        m.width,
        sa.rank,
        parts,
        sa.n_steps,
        sa.step_idx,
        scratch_len,
    ]);
    let red_ok = red.check_bounds(&[m.rows, m.width, parts, m.first, m.whole]);
    (sp_ok && red_ok).then(|| {
        vec![
            Draft::new(
                sp,
                [
                    Read::Node(sa.emb),
                    Read::Node(sa.w2),
                    Read::Node(sa.base_src),
                ],
                scratch_len,
            ),
            Draft::new(red, [Read::Draft(0)], m.out_len),
        ]
    })
}

fn build_argmax(m: ArgmaxMatch, plan: &MarkovPlan) -> Option<Vec<Draft>> {
    if m.rows == 0 || m.width == 0 || m.width > plan.max_width() {
        return None;
    }
    if plan.step_fuse
        && let Some(sa) = m.step_add
        && let Some(pair) = build_step(&m, &sa, plan)
    {
        return Some(pair);
    }
    if !(m.pair || flag_bf16(m.flags, 0)) {
        return None;
    }
    if m.width <= plan.single_max || (m.rows >= 64 && !m.pair) {
        let k = MetalMarkov {
            kind: if m.pair {
                Kind::ArgmaxPair
            } else {
                Kind::Argmax
            },
            dims: [m.rows, m.width, 0, 0],
            first: m.first,
            whole: m.whole,
            reads: 1,
            flags: m.flags,
            p_tile: 0,
            warps: plan.warps as u8,
        };
        return k
            .check_bounds(&[m.rows, m.width, m.first, m.whole])
            .then(|| vec![Draft::new(k, [m.x], m.out_len)]);
    }
    let unit = scan_width(m.flags, m.width);
    let tg_elems = plan.warps * LANES * unit;
    let max_parts = m.width.div_ceil(tg_elems).max(1);
    let parts = plan.peaks_parts.min(max_parts).max(1);
    let scratch_len = m.rows.checked_mul(parts)?.checked_mul(2)?;
    let pk = MetalMarkov {
        kind: Kind::Peaks,
        dims: [m.rows, m.width, parts, 0],
        first: 0,
        whole: 0,
        reads: 1,
        flags: m.flags,
        p_tile: 0,
        warps: plan.warps as u8,
    };
    let red = MetalMarkov {
        kind: if m.pair {
            Kind::ReducePair
        } else {
            Kind::Reduce
        },
        dims: [m.rows, m.width, parts, 0],
        first: m.first,
        whole: m.whole,
        reads: 1,
        flags: m.flags,
        p_tile: 0,
        warps: plan.warps as u8,
    };
    if !pk.check_bounds(&[m.rows, m.width, parts, m.first, m.whole, scratch_len])
        || !red.check_bounds(&[m.rows, m.width, parts])
    {
        return None;
    }
    let stage1 = Draft::new(pk, [Read::Node(m.x)], scratch_len);
    let stage2 = Draft::new(red, [Read::Draft(0)], m.out_len);
    Some(vec![stage1, stage2])
}

fn build_anchor(m: AnchorMatch, plan: &MarkovPlan) -> Option<Vec<Draft>> {
    if m.rank > plan.max_width() {
        return None;
    }
    let k = MetalMarkov {
        kind: Kind::Anchor,
        dims: [m.picks, m.block, m.rank, 0],
        first: m.first,
        whole: m.vocab,
        reads: 2,
        flags: m.flags,
        p_tile: 0,
        warps: plan.warps as u8,
    };
    k.check_bounds(&[m.picks, m.block, m.rank, m.vocab, m.first, m.pb])
        .then(|| vec![Draft::new(k, [m.table, m.ids], m.out_len)])
}

fn build_winner(m: WinnerMatch, plan: &MarkovPlan) -> Option<Vec<Draft>> {
    let k = MetalMarkov {
        kind: Kind::Winner,
        dims: [m.rows, m.ranks, 0, 0],
        first: 0,
        whole: m.pad_bits,
        reads: 1,
        flags: m.flags,
        p_tile: 0,
        warps: plan.warps as u8,
    };
    k.check_bounds(&[m.rows, m.ranks])
        .then(|| vec![Draft::new(k, [m.gathered], m.rows)])
}

fn build_pack(m: PackMatch, plan: &MarkovPlan) -> Option<Vec<Draft>> {
    let k = MetalMarkov {
        kind: Kind::Pack,
        dims: [m.picks, m.steps, 0, 0],
        first: 0,
        whole: 0,
        reads: m.steps as u8,
        flags: 0,
        p_tile: 0,
        warps: plan.warps as u8,
    };
    k.check_bounds(&[m.picks, m.steps, m.out_len])
        .then(|| vec![Draft::new(k, m.leaves, m.out_len)])
}

fn build_conf(m: ConfMatch, plan: &MarkovPlan) -> Option<Vec<Draft>> {
    if m.hidden > plan.max_width() || m.rank > plan.max_width() {
        return None;
    }
    let k = MetalMarkov {
        kind: Kind::Conf,
        dims: [m.picks, m.steps, m.hidden, m.rank],
        first: 0,
        whole: 0,
        reads: m.reads.len() as u8,
        flags: m.flags,
        p_tile: 0,
        warps: plan.warps as u8,
    };
    k.check_bounds(&[m.picks, m.steps, m.hidden, m.rank, m.rows])
        .then(|| vec![Draft::new(k, m.reads, m.rows)])
}

const METAL_MATCH_OPTS: MatchOpts = MatchOpts {
    allow_mixed_f32: true,
    peel_w2_slice0: true,
};

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !is_markov_root(tree, at) {
        return None;
    }
    let rows_hint = tree.node(at).shape.first().copied().unwrap_or(1).max(1);
    let plan = MarkovPlan::from_tree(tree, rows_hint)?;
    match match_markov_with(tree, at, MAX_STEPS, METAL_MATCH_OPTS)? {
        Matched::Anchor(m) => build_anchor(m, &plan),
        Matched::Argmax(m) => build_argmax(m, &plan),
        Matched::Winner(m) => build_winner(m, &plan),
        Matched::Pack(m) => build_pack(m, &plan),
        Matched::Conf(m) => build_conf(m, &plan),
    }
}

tessera_lower::rule!("metal_dspark_markov", propose, lacks = LACKS);
