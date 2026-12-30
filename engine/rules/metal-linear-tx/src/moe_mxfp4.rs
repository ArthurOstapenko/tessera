//! Metal 4 NAX and grouped streaming MXFP4 MoE rules.

use crate::leak_source;
use std::sync::OnceLock;
use tessera_graph::{Act, Order, Stage};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Matmul, Picked};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key, plan_target,
};
use tessera_metal_linear::{
    METAL4_SRC, MX4_SRC, MoeTxShape, g17_units, is_g17_plus, match_relu2, moe_active_tiles,
    moe_grouped_load, pick_moe_bm, reduce_mode_draft,
};
use tessera_metal_trellis::group_draft;

const LACKS: &[Backend] = Backend::Metal.others();
const THREADS: usize = 128;
const BLOCK: usize = 32;
const MX4_BK: usize = 32;
const MX4_STRIDE: usize = 40;
const GU_BN: usize = 32;
const GU_THREADS: usize = 128;
const GRP_BM: usize = 4;
const GRP_COLS: usize = 16;
const GU_GRP_COLS: usize = 8;
const GRP_SMEM: usize = GRP_BM * 8;
const TX_SPLIT_MIN_K: usize = 1024;
const TX_SPLIT_MIN_BLK: usize = 16;
const TX_SPLIT_MAX: usize = 4;
const GUESS: f64 = 1.0e-12;
const MOE_GRP_METAL: &str = include_str!("moe_mxfp4_grp.metal");
const MOE_TX_METAL: &str = include_str!("moe_mxfp4.metal");

fn grp_source() -> &'static str {
    static TEXT: OnceLock<&'static str> = OnceLock::new();
    leak_source(&TEXT, &[MX4_SRC, MOE_GRP_METAL])
}

fn tx_source() -> &'static str {
    static TEXT: OnceLock<&'static str> = OnceLock::new();
    leak_source(&TEXT, &[METAL4_SRC, MX4_SRC, MOE_GRP_METAL, MOE_TX_METAL])
}

tessera_lower::knob_table! {
    kernel "moe_metal" as MoeTxTune;
    down_pf_min_rows, knob 4..=4096, unset;
    grp_min_rows, knob 2..=4096, unset;
    grp_max_rpe_x10 = 0, knob 0..=1000;
    gu_fuse, knob 0..=1, dynamic;
    tx_splits, knob 1..=16, unset;
    tx_split_goal, knob 1..=4096, dynamic;
    tx_fast_nr = 0, knob 0..=8;
}

#[derive(Clone, Copy)]
struct MoeKnobs<'a> {
    tree: &'a Tree<'a>,
    rows: usize,
    tx: MoeTxTune<'a>,
}

impl<'a> MoeKnobs<'a> {
    fn at(tree: &'a Tree<'a>, rows: usize) -> Self {
        Self {
            tree,
            rows,
            tx: MoeTxTune::at(&tree.knobs, plan_target(tree, rows)),
        }
    }

    fn pf_rows(self) -> Option<usize> {
        let tgt = plan_target(self.tree, self.rows);
        self.tree.knobs.at("moe_metal", "pf_min_rows", &tgt)
    }

    fn pf_rpe(self, fallback: impl FnOnce() -> usize) -> usize {
        let tgt = plan_target(self.tree, self.rows);
        self.tree
            .knobs
            .read_or("moe_metal", "pf_min_rpe_x10", Some(&tgt), &[], fallback)
    }

    fn bm_max(self, name: &str, default: usize) -> usize {
        let tgt = plan_target(self.tree, self.rows);
        self.tree
            .knobs
            .read_default("moe_metal", name, Some(&tgt), &[], default)
    }

    fn force_bm(self) -> Option<usize> {
        let tgt = plan_target(self.tree, self.rows);
        self.tree.knobs.at("moe_metal", "force_bm", &tgt)
    }
}

/// Fused grouped gate+up MXFP4 shape and clamp limit.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct MoeGuShape {
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    off_g: usize,
    off_u: usize,
    repeat: usize,
    first: usize,
    lim_bits: u32,
}

fn max_tiles(rows: usize, count: usize, bm: usize) -> usize {
    rows.min(rows / bm + count + 1)
}

/// Whether grouped MXFP4 prefill meets row and density floors.
fn grouped_ok(
    s_rows: usize,
    s_count: usize,
    g17: bool,
    single_tx: bool,
    tune: MoeKnobs<'_>,
) -> bool {
    let min_rows = if single_tx {
        tune.tx
            .down_pf_min_rows()
            .or_else(|| tune.pf_rows())
            .unwrap_or(if g17 { 75 } else { 45 })
    } else {
        tune.pf_rows().unwrap_or(if g17 { 45 } else { 16 })
    };
    let min_rpe = tune.pf_rpe(|| if g17 { 1 } else { 10 });
    s_count > 0
        && s_rows >= min_rows
        && s_rows.saturating_mul(10) >= s_count.saturating_mul(min_rpe)
}

/// Whether sparse MXFP4 rows prefer zero-SMEM grouped streaming.
fn grp_ok(s_rows: usize, s_count: usize, g17: bool, single_op: bool, tune: MoeKnobs<'_>) -> bool {
    if tune.force_bm().is_some() || tune.tx.tx_splits().is_some() || tune.tx.tx_fast_nr() > 0 {
        return false;
    }
    let max_rpe = tune.tx.grp_max_rpe_x10();
    if max_rpe == 0 || s_count == 0 {
        return false;
    }
    let min_rows = if single_op {
        tune.tx
            .grp_min_rows()
            .or_else(|| tune.tx.down_pf_min_rows())
            .or_else(|| tune.pf_rows())
            .unwrap_or(if g17 { 12 } else { 4096 })
    } else {
        tune.tx
            .grp_min_rows()
            .or_else(|| tune.pf_rows())
            .unwrap_or(if g17 { 12 } else { 4096 })
    };
    s_rows >= min_rows && s_rows.saturating_mul(10) <= s_count.saturating_mul(max_rpe)
}

fn pick_bm(
    rows: usize,
    count: usize,
    n: usize,
    min_bm: usize,
    max_bm: usize,
    t: MoeKnobs<'_>,
) -> usize {
    let lim = [
        t.bm_max("bm8_max_rpe", 6),
        t.bm_max("bm16_max_rpe", 14),
        t.bm_max("bm32_max_rpe", 28),
    ];
    pick_moe_bm([rows, count, n], (min_bm, max_bm), t.force_bm(), lim)
}

/// Split-K factor for low-occupancy grouped MXFP4 tiles.
fn tx_splits(
    s: MoeTxShape,
    bm: usize,
    bn: usize,
    g17: bool,
    units: usize,
    tune: MoeKnobs<'_>,
) -> usize {
    if let Some(forced) = tune.tx.tx_splits() {
        return forced.max(1);
    }
    if !g17 || bm > 16 || s.k < TX_SPLIT_MIN_K {
        return 1;
    }
    let nblk = s.k / MX4_BK;
    let active_tgs = (moe_active_tiles(s.rows, s.count, bm).ceil() as usize) * s.n.div_ceil(bn);
    let goal = tune
        .tx
        .tx_split_goal(|| (g17_units(units) * 10).clamp(128, 4096));
    if active_tgs >= goal || active_tgs == 0 {
        return 1;
    }
    goal.div_ceil(active_tgs)
        .min(TX_SPLIT_MAX)
        .min((nblk / TX_SPLIT_MIN_BLK).max(1))
        .max(1)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "moe_metal_tx_mxfp4",
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = matches!((input, form.name()), (0 | 2, "f32") | (1, "mxfp4")),
    emits = form.name() == "f32",
    needs = tx_needs(self),
    order = Order::PerConfig,
    source = Source::metal(tx_source(), self.entry),
    launches = tx_launches,
    load = tx_load,
    load_key = load_key((self.shape, self.bm, self.bn, self.splits, self.fast_nr, self.entry)),
)]
struct MetalMoeTx {
    shape: MoeTxShape,
    bm: usize,
    bn: usize,
    threads: usize,
    splits: usize,
    fast_nr: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn tx_smem(k: &MetalMoeTx) -> usize {
    let out_rows = k.bm.min(16);
    let out_b = out_rows * k.bn * 4;
    let nbuf = if k.bm <= 32 { 2 } else { 1 };
    let ab = nbuf * (k.bm + k.bn) * MX4_STRIDE * 2;
    ab.max(out_b) + k.bm * 8
}

fn tx_needs(k: &MetalMoeTx) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(k.threads, tx_smem(k))
    }
}

fn tx_load(k: &MetalMoeTx, _: usize) -> Option<Load> {
    let s = k.shape;
    let dims = [s.rows, s.n, s.k, s.count, s.repeat];
    let mut load = moe_grouped_load(
        dims,
        [k.bm, k.bn, MX4_BK, k.threads, k.splits],
        (1.0, 1024.0),
        k.form,
    );
    load.trip.tensor_flops = (2 * k.bm * k.bn * MX4_BK / k.threads) as f64;
    load.trip.shared = (k.bm * MX4_BK / 2 / k.threads) as f64;
    Some(load)
}

fn tx_launches(k: &MetalMoeTx, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let shape = Shape::grid((s.n.div_ceil(k.bn) * k.splits, tiles), k.threads);
    let mut args = s.args(step);
    args.push(Arg::count(k.splits));
    args.push(Arg::count(k.fast_nr));
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "moe_metal_tx_gu_mxfp4",
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = 2 * self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = matches!((input, form.name()), (0 | 3, "f32") | (1 | 2, "mxfp4")),
    emits = form.name() == "f32",
    needs = gu_needs(self.bm),
    order = Order::PerConfig,
    source = Source::metal(tx_source(), self.entry),
    launches = gu_launches,
    load = gu_load,
    load_key = load_key((self.shape, self.bm, self.fast_nr, self.entry)),
)]
struct MetalMoeGuTx {
    shape: MoeGuShape,
    bm: usize,
    fast_nr: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn gu_needs(bm: usize) -> Needs {
    let ab = 2 * (bm + 64) * MX4_STRIDE * 2;
    let out_b = bm.min(16) * 64 * 4;
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(GU_THREADS, ab.max(out_b) + bm * 8)
    }
}

fn gu_load(k: &MetalMoeGuTx, _: usize) -> Option<Load> {
    let s = k.shape;
    let dims = [s.rows, s.n, s.k, s.count, s.repeat];
    let mut load = moe_grouped_load(
        dims,
        [k.bm, GU_BN, MX4_BK, GU_THREADS, 1],
        (2.0, 1024.0),
        k.form,
    );
    load.trip.tensor_flops = (2 * k.bm * 64 * MX4_BK / GU_THREADS) as f64;
    load.trip.shared = (k.bm * MX4_BK / 2 / GU_THREADS) as f64;
    Some(load)
}

fn gu_args(s: MoeGuShape, step: &Step) -> Vec<Arg> {
    let lim = f32::from_bits(s.lim_bits);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.out(),
    ];
    args.extend(
        [
            s.rows, s.n, s.k, s.count, s.stride, s.off_g, s.off_u, s.repeat,
        ]
        .map(Arg::count),
    );
    args.push(Arg::value(&lim));
    args
}

fn gu_launches(k: &MetalMoeGuTx, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let mut args = gu_args(s, step);
    args.push(Arg::count(k.fast_nr));
    vec![Launch {
        args,
        shape: Shape::grid((s.n.div_ceil(GU_BN), tiles), GU_THREADS),
    }]
}

fn grp_accepts(k: &MetalMoeGrp, input: usize, form: &dyn Stored) -> bool {
    if k.gu_off.is_some() {
        matches!((input, form.name()), (0 | 3, "f32") | (1 | 2, "mxfp4"))
    } else {
        matches!((input, form.name()), (0 | 2, "f32") | (1, "mxfp4"))
    }
}

fn grp_load(k: &MetalMoeGrp, _: usize) -> Option<Load> {
    let s = k.shape;
    let (cols, scale) = if k.gu_off.is_some() {
        (GU_GRP_COLS, 2.0)
    } else {
        (GRP_COLS, 1.0)
    };
    let dims = [s.rows, s.n, s.k, s.count, s.repeat];
    let mut load = moe_grouped_load(
        dims,
        [GRP_BM, cols, 256, THREADS, 1],
        (scale, 512.0),
        k.form,
    );
    // Decode reuse trims unique reads below Poisson.
    load.reads[0] *= 0.85;
    Some(load)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.gu_off.is_some() { "moe_metal_gu_grp_mxfp4" } else { "moe_metal_grp_mxfp4" },
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = if self.gu_off.is_some() { 2 } else { 1 } * self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = grp_accepts,
    emits = form.name() == "f32",
    needs = Needs::metal(THREADS, GRP_SMEM),
    order = Order::PerConfig,
    source = Source::metal(
        grp_source(),
        if self.gu_off.is_some() { "pm_mxfp4_gu_grp" } else { "pm_mxfp4_grp" },
    ),
    launches = grp_launches,
    load = grp_load,
    load_key = load_key((self.shape, self.gu_off)),
)]
struct MetalMoeGrp {
    shape: MoeTxShape,
    gu_off: Option<usize>,
    form: &'static dyn Stored,
}

fn grp_launches(k: &MetalMoeGrp, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let tiles = max_tiles(s.rows, s.count, GRP_BM);
    if let Some(off_u) = k.gu_off {
        let gu = MoeGuShape {
            rows: s.rows,
            n: s.n,
            k: s.k,
            count: s.count,
            stride: s.stride,
            off_g: s.offset,
            off_u,
            repeat: s.repeat,
            first: s.first,
            lim_bits: s.cap_bits,
        };
        return vec![Launch {
            args: gu_args(gu, step),
            shape: Shape::grid((s.n.div_ceil(GU_GRP_COLS), tiles), THREADS),
        }];
    }
    let shape = Shape::grid((s.n.div_ceil(GRP_COLS), tiles), THREADS);
    vec![Launch {
        args: s.args(step),
        shape,
    }]
}

/// Grouped `MetalPickGroup` + Metal 4 `matmul2d` drafts for MXFP4.
fn tensor_way(
    s: MoeTxShape,
    form: &'static dyn Stored,
    reads: &[Read],
    tune: MoeKnobs<'_>,
    g17: bool,
    units: usize,
) -> Vec<Draft> {
    if !grouped_ok(s.rows, s.count, g17, true, tune) {
        return Vec::new();
    }
    let bm = pick_bm(s.rows, s.count, s.n, 8, 64, tune);
    let (bn, threads, base_entry) = match bm {
        8 => (64, 128, "pm_mxfp4_tx8"),
        16 => (64, 128, "pm_mxfp4_tx16"),
        32 => (64, 128, "pm_mxfp4_tx32"),
        _ => (128, 256, "pm_mxfp4_tx64"),
    };
    let splits = tx_splits(s, bm, bn, g17, units, tune);
    let tx_shape = if splits > 1 {
        MoeTxShape { post: 0, ..s }
    } else {
        s
    };
    let fast_nr = if bm <= 32 { tune.tx.tx_fast_nr() } else { 0 };
    let entry = if fast_nr > 0 {
        match bm {
            8 => "pm_mx4_tx8_f",
            16 => "pm_mx4_tx16_f",
            _ => "pm_mx4_tx32_f",
        }
    } else {
        base_entry
    };
    let tx = MetalMoeTx {
        shape: tx_shape,
        bm,
        bn,
        threads,
        splits,
        fast_nr,
        form,
        entry,
    };
    let mut drafts = vec![
        group_draft(s.rows, s.count, s.first, bm, reads[2]).choice(0),
        Draft::new(
            tx,
            [reads[0], reads[1], Read::Draft(0)],
            splits * s.rows * s.n,
        )
        .choice(0),
    ];
    if splits > 1 {
        drafts.push(
            reduce_mode_draft(
                [s.rows, s.n, splits],
                Read::Draft(1),
                (s.post, f32::from_bits(s.cap_bits)),
                0,
                false,
            )
            .choice(0),
        );
    }
    drafts
}

/// Grouped fused gate+up MXFP4 + SwiGLU Metal 4 drafts.
fn gu_tensor_way(
    s: MoeGuShape,
    form: &'static dyn Stored,
    reads: [Read; 4],
    tune: MoeKnobs<'_>,
    g17: bool,
) -> Option<Vec<Draft>> {
    if tune.tx.gu_fuse(|| usize::from(g17)) == 0 || !grouped_ok(s.rows, s.count, g17, false, tune) {
        return None;
    }
    let bm = pick_bm(s.rows, s.count, s.n, 8, 32, tune);
    let fast_nr = tune.tx.tx_fast_nr();
    let entry = match (bm, fast_nr > 0) {
        (8, false) => "pm_mxfp4_gu_tx8",
        (16, false) => "pm_mxfp4_gu_tx16",
        (_, false) => "pm_mxfp4_gu_tx32",
        (8, true) => "pm_mx4_gu8_f",
        (16, true) => "pm_mx4_gu16_f",
        (_, true) => "pm_mx4_gu32_f",
    };
    let kernel = MetalMoeGuTx {
        shape: s,
        bm,
        fast_nr,
        form,
        entry,
    };
    Some(vec![
        group_draft(s.rows, s.count, s.first, bm, reads[3]).choice(0),
        Draft::new(
            kernel,
            [reads[0], reads[1], reads[2], Read::Draft(0)],
            s.rows * s.n,
        )
        .choice(0),
    ])
}

/// Grouped zero-SMEM streaming drafts for sparse MXFP4 rows.
fn grp_way(
    s: MoeTxShape,
    form: &'static dyn Stored,
    reads: &[Read],
    tune: MoeKnobs<'_>,
    g17: bool,
) -> Vec<Draft> {
    if !grp_ok(s.rows, s.count, g17, true, tune) {
        return Vec::new();
    }
    let grp = MetalMoeGrp {
        shape: s,
        gu_off: None,
        form,
    };
    vec![
        group_draft(s.rows, s.count, s.first, GRP_BM, reads[2]).choice(0),
        Draft::new(grp, [reads[0], reads[1], Read::Draft(0)], s.rows * s.n).choice(0),
    ]
}

/// Grouped fused gate+up MXFP4 + SwiGLU zero-SMEM streaming drafts.
fn gu_grp_way(
    s: MoeGuShape,
    form: &'static dyn Stored,
    reads: [Read; 4],
    tune: MoeKnobs<'_>,
    g17: bool,
) -> Option<Vec<Draft>> {
    if tune.tx.gu_fuse(|| usize::from(g17)) == 0 || !grp_ok(s.rows, s.count, g17, false, tune) {
        return None;
    }
    let shape = MoeTxShape {
        rows: s.rows,
        n: s.n,
        k: s.k,
        count: s.count,
        stride: s.stride,
        offset: s.off_g,
        repeat: s.repeat,
        first: s.first,
        post: 0,
        cap_bits: s.lim_bits,
    };
    let grp = MetalMoeGrp {
        shape,
        gu_off: Some(s.off_u),
        form,
    };
    Some(vec![
        group_draft(s.rows, s.count, s.first, GRP_BM, reads[3]).choice(0),
        Draft::new(
            grp,
            [reads[0], reads[1], reads[2], Read::Draft(0)],
            s.rows * s.n,
        )
        .choice(0),
    ])
}

/// Peels symmetric `clamp(x, -lim, lim)` in either order.
fn peel_up_clamp(tree: &Tree, node: T, lim: f32) -> Option<T> {
    let n1 = tree.node(node);
    let (hi_first, mid) = match n1.term {
        Term::Stage(Stage::Max(lo)) if (lo + lim).abs() <= 1e-6 => (true, *n1.args.first()?),
        Term::Stage(Stage::Min(hi)) if (hi - lim).abs() <= 1e-6 => (false, *n1.args.first()?),
        _ => return None,
    };
    if tree.root(mid) || n1.form.name() != "f32" {
        return None;
    }
    let mnode = tree.node(mid);
    let ok = match (hi_first, &mnode.term) {
        (true, Term::Stage(Stage::Min(hi))) => (*hi - lim).abs() <= 1e-6,
        (false, Term::Stage(Stage::Max(lo))) => (*lo + lim).abs() <= 1e-6,
        _ => false,
    };
    (ok && mnode.form.name() == "f32")
        .then(|| mnode.args.first().copied())
        .flatten()
}

/// Matches `(silu_arg, other)` as picked MXFP4 pair.
fn try_swiglu_pair(
    tree: &Tree,
    silu_node: T,
    up_side: T,
) -> Option<(MoeGuShape, &'static dyn Stored, [Read; 4])> {
    let snode = tree.node(silu_node);
    if silu_node == up_side
        || tree.root(silu_node)
        || tree.root(up_side)
        || snode.term != Term::Stage(Stage::Act(Act::Silu))
        || snode.form.name() != "f32"
        || tree.node(up_side).form.name() != "f32"
    {
        return None;
    }
    let g_in = *snode.args.first()?;
    if tree.root(g_in) {
        return None;
    }
    let (gate_mat, up_mat, lim) = match tree.node(g_in).term {
        Term::Stage(Stage::Min(hi)) if hi > 0.0 && tree.node(g_in).form.name() == "f32" => (
            *tree.node(g_in).args.first()?,
            peel_up_clamp(tree, up_side, hi)?,
            hi,
        ),
        _ => (g_in, up_side, 0.0f32),
    };
    if tree.root(gate_mat)
        || tree.root(up_mat)
        || tree.compute_at(gate_mat) != Compute::Bf16
        || tree.compute_at(up_mat) != Compute::Bf16
    {
        return None;
    }
    let (gs, us) = (tree.site::<Matmul>(gate_mat)?, tree.site::<Matmul>(up_mat)?);
    let (gp, up) = (gs.picked?, us.picked?);
    let same = gs.form.name() == "mxfp4"
        && us.form.name() == "mxfp4"
        && gs.x == us.x
        && gp.ids == up.ids
        && (gs.m, gs.n, gs.k) == (us.m, us.n, us.k)
        && (gp.count, gp.stride, gp.repeat, gp.first) == (up.count, up.stride, up.repeat, up.first)
        && gs.m > 0
        && gs.n > 0
        && gs.k > 0
        && gs.k.is_multiple_of(BLOCK)
        && [gs.x, gate_mat, up_mat]
            .into_iter()
            .all(|n| tree.node(n).form.name() == "f32");
    if !same {
        return None;
    }
    let shape = MoeGuShape {
        rows: gs.m,
        n: gs.n,
        k: gs.k,
        count: gp.count,
        stride: gp.stride,
        off_g: gp.offset,
        off_u: up.offset,
        repeat: gp.repeat,
        first: gp.first.unwrap_or(0),
        lim_bits: lim.to_bits(),
    };
    let reads = [
        Read::Node(gs.x),
        Read::Node(gs.w),
        Read::Node(us.w),
        Read::Node(gp.ids),
    ];
    Some((shape, gs.form, reads))
}

/// Matches picked MXFP4 `silu(gate) * up` with optional clamp.
fn match_swiglu_moe(tree: &Tree, at: T) -> Option<(MoeGuShape, &'static dyn Stored, [Read; 4])> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let (&a, &b) = (node.args.first()?, node.args.get(1)?);
    try_swiglu_pair(tree, a, b).or_else(|| try_swiglu_pair(tree, b, a))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    let g17 = is_g17_plus(&tree.chip);
    if let Some((shape, form, reads)) = match_swiglu_moe(tree, at) {
        let tune = MoeKnobs::at(tree, shape.rows / shape.repeat.max(1));
        if let Some(drafts) = gu_grp_way(shape, form, reads, tune, g17)
            .or_else(|| gu_tensor_way(shape, form, reads, tune, g17))
        {
            return Some(drafts);
        }
    }
    let (mat, post, cap) = match_relu2(tree, at).unwrap_or((at, 0, 0.0));
    let site: Matmul = tree.site(mat)?;
    let Picked {
        count,
        stride,
        offset,
        repeat,
        first,
        ..
    } = site.picked?;
    if site.form.name() != "mxfp4"
        || site.m == 0
        || site.n == 0
        || site.k == 0
        || !site.k.is_multiple_of(BLOCK)
        || tree.node(site.x).form.name() != "f32"
        || tree.node(mat).form.name() != "f32"
    {
        return None;
    }
    let shape = MoeTxShape {
        rows: site.m,
        n: site.n,
        k: site.k,
        count,
        stride,
        offset,
        repeat,
        first: first.unwrap_or(0),
        post,
        cap_bits: cap.to_bits(),
    };
    let reads = site.reads();
    let tune = MoeKnobs::at(tree, site.m / repeat.max(1));
    let grp = grp_way(shape, site.form, &reads, tune, g17);
    if !grp.is_empty() {
        return Some(grp);
    }
    if tree.compute_at(mat) == Compute::Bf16 {
        let tx = tensor_way(shape, site.form, &reads, tune, g17, tree.units);
        if !tx.is_empty() {
            return Some(tx);
        }
    }
    None
}

tessera_lower::rule!("moe_mxfp4_metal", propose, lacks = LACKS);
