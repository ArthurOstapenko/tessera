//! Exact BF16 head argmax over an INT4 screen, on CUDA.

mod global;

use tessera_graph::{Act, Op, Order, Role, Stage as GStage};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key, sites,
};
use tessera_mem::screen::{RECORD, RECORD_BYTES, SCREEN, dot_slack, err_step};

const LANES: usize = 32;
/// Plain BF16 heads this narrow may sum across warps.
pub(super) const NARROW: usize = 1024;
/// Elements one warp pass covers, eight per lane.
const PASS: usize = 8 * LANES;
/// Vocab rows per block in small scalar screens.
const S_BN: usize = 64;
/// Vocab rows per N-tile in MMA screens.
const MMA_BN: usize = 64;
/// Vocab rows per block in `dh_rescore`.
const RESCORE_TILE: usize = 128;
/// Warps per block in `dh_rescore`.
const RESCORE_WARPS: usize = 4;
/// Input rows per y-block in `dh_rescore`.
const RESCORE_MASK: usize = 128;

pub(super) mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_lower::kernel_base! {
        kernel "dualhead";
        abstract {}
        concrete {
            warps: DH_WARPS = 8, knob 1..=32;
            rows: DH_ROWS = 8, knob 1..=32;
            tile: DH_TILE = 256, knob 32..=65536;
            unroll: DH_UNROLL = 4, knob 1..=32;
            vrows: DH_VROWS = 4, knob 1..=32;
            fin_warps: DH_FIN_WARPS = 8, knob 1..=32;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["warps", "rows", "tile", "unroll", "vrows", "fin_warps"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::propose(tree, at, port)
    }
}

tessera_lower::knob_table! {
    kernel "dualhead" as Share;
    // Expected candidate share per input row, per mille.
    cand = 2, knob 0..=1000;
    // Minimum BF16 rows for tensor-core screening.
    mma_rows = 2, knob 1..=4294967295;
    mma_rows = 4, chip "sm_121";
    // Gather seeded floors across equal TP ranks before rescoring.
    global_floor = 0, knob 0..=1;
}

tessera_lower::kernel_module! {
    file = "dualhead.cu",
    base = base,
    rule = "cuda_screened_head",
    over = [],
}

/// The screen's kernel: plans holding it pick through the screen.
pub const SCREEN_KERNEL: &str = "cuda_dh_screen";
/// Split `(a, b)` screen kernel for exact device sampling.
pub const SCREEN_AB_KERNEL: &str = "cuda_dh_screen_ab";
/// The exact-top-1 floor seed kernel.
pub const SEED_KERNEL: &str = "cuda_dh_seed";

/// Compact F16-ceil bound words, 16-byte aligned for pairs.
pub(super) fn bounds_u32(rows: usize, n: usize) -> usize {
    (rows * n).div_ceil(2).next_multiple_of(4)
}

/// Tightens a certified floor with one exact BF16 logit.
pub fn seed_floor_exact(lb_floor: f32, exact_top1: f32) -> f32 {
    if lb_floor.is_finite() && exact_top1.is_finite() {
        lb_floor.max(exact_top1)
    } else {
        lb_floor
    }
}

/// Merges rank floors, falling back on non-finite values.
pub fn merge_global_floor(rank_floors: &[f32]) -> f32 {
    let Some((&first, rest)) = rank_floors.split_first() else {
        return f32::NEG_INFINITY;
    };
    if !first.is_finite() {
        return f32::NEG_INFINITY;
    }
    let mut best = first;
    for &f in rest {
        if !f.is_finite() {
            return f32::NEG_INFINITY;
        }
        best = best.max(f);
    }
    best
}

/// Whether `upper` must be rescored against `floor`.
pub fn rescore_needed(upper: f32, floor: f32) -> bool {
    !upper.is_finite() || !floor.is_finite() || upper >= floor
}

/// One stage of the screened head.
#[derive(Clone, Copy, Debug, Hash, PartialEq)]
pub(super) enum Stage {
    /// Best INT4 pairs when set, else only INT4 logits.
    Screen(bool),
    /// Split INT4 logits and bounds, keeping BF16 rows bound.
    ScreenAb,
    /// Exact BF16 floor from each row's best INT4 pick.
    Seed,
    /// Folds tile pairs: from floors and output mode.
    Fold(bool, u8),
    /// Folds gathered rank pairs into global token id.
    FoldGlobal,
    Rescore,
}

/// Monotone post-matmul scaling and optional clamped `Tanh` softcap.
#[derive(Clone, Copy, Debug, Hash, PartialEq)]
struct Post {
    s0: u32,
    s1: u32,
    tanh: bool,
    s2: u32,
}

impl Post {
    fn none() -> Self {
        let one = 1.0f32.to_bits();
        Self {
            s0: one,
            s1: one,
            tanh: false,
            s2: one,
        }
    }

    fn args(self) -> [Arg; 4] {
        [
            Arg::value(&f32::from_bits(self.s0)),
            Arg::value(&f32::from_bits(self.s1)),
            Arg::count(usize::from(self.tanh)),
            Arg::value(&f32::from_bits(self.s2)),
        ]
    }
}

/// A stage at the sizes every stage shares.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Kernel)]
#[launch(
    name = self.name(),
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    order = Order::PerConfig,
    accepts = self.accepts(input, form),
    emits = form.name() == if matches!(self.stage, Stage::Screen(false) | Stage::ScreenAb) {
        "f32"
    } else {
        "u32"
    },
    needs = self.needs(),
    source = self.source(),
    launches = head_launches,
    load = Some(self.load()),
    load_key = load_key(self),
    pdl,
    unproven,
)]
pub(super) struct Head {
    pub(super) stage: Stage,
    pub(super) rows: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) first: usize,
    pub(super) whole: usize,
    pub(super) ranks: usize,
    pub(super) pad: usize,
    pub(super) floor_ranks: usize,
    x_bf16: bool,
    mr: u8,
    pub(super) exact: bool,
    early: bool,
    post: Post,
    /// Expected candidate share per row, per mille.
    share: usize,
    tune: base::Tune,
}

impl Head {
    pub(super) fn at(self, stage: Stage) -> Self {
        Self { stage, ..self }
    }

    fn tiles(&self) -> usize {
        self.n.div_ceil(self.tune.tile())
    }

    pub(super) fn rescore_tiles(&self) -> usize {
        self.n.div_ceil(RESCORE_TILE)
    }

    fn small_scalar(&self) -> bool {
        self.mr == 0 && self.rows <= 4 && self.tune.warps() == 8
    }

    fn use_small_scalar(&self) -> bool {
        self.small_scalar() && matches!(self.stage, Stage::Screen(_) | Stage::ScreenAb)
    }

    pub(super) fn screen_tiles(&self) -> usize {
        if self.mr > 0 {
            self.n.div_ceil(MMA_BN)
        } else if self.small_scalar() {
            self.n.div_ceil(S_BN)
        } else {
            self.tiles()
        }
    }

    fn threads(&self) -> usize {
        match self.stage {
            Stage::Seed | Stage::Fold(..) | Stage::FoldGlobal => self.tune.fin_warps() * LANES,
            Stage::Rescore => RESCORE_WARPS * LANES,
            _ => self.tune.warps() * LANES,
        }
    }

    fn name(&self) -> &'static str {
        match self.stage {
            Stage::Screen(_) => SCREEN_KERNEL,
            Stage::ScreenAb => SCREEN_AB_KERNEL,
            Stage::Seed => SEED_KERNEL,
            Stage::Fold(..) | Stage::FoldGlobal => "cuda_dh_fold",
            Stage::Rescore => "cuda_dh_rescore",
        }
    }

    fn use_mma(&self) -> bool {
        self.mr > 0 && matches!(self.stage, Stage::Screen(_) | Stage::ScreenAb)
    }

    fn bm(&self) -> usize {
        if self.use_mma() {
            usize::from(self.mr) * 16
        } else if matches!(self.stage, Stage::Rescore) {
            RESCORE_MASK
        } else if matches!(self.stage, Stage::Screen(_) | Stage::ScreenAb) {
            LANES
        } else {
            1
        }
    }

    fn y_blocks(&self) -> usize {
        match self.stage {
            Stage::Screen(_) | Stage::ScreenAb | Stage::Rescore => self.rows.div_ceil(self.bm()),
            Stage::Seed | Stage::Fold(..) | Stage::FoldGlobal => 1,
        }
    }

    fn entry(&self) -> &'static str {
        if self.use_mma() {
            match (self.stage, self.mr) {
                (Stage::Screen(_), 1) => "dh_screen_mma",
                (Stage::Screen(_), 2) => "dh_screen_mma2",
                (Stage::Screen(_), 4) => "dh_screen_mma4",
                (Stage::Screen(_), 6) => "dh_screen_mma6",
                (Stage::Screen(_), 8) => "dh_screen_mma8",
                (Stage::ScreenAb, 1) => "dh_screen_ab_mma",
                (Stage::ScreenAb, 2) => "dh_screen_ab_mma2",
                (Stage::ScreenAb, 4) => "dh_screen_ab_mma4",
                (Stage::ScreenAb, 6) => "dh_screen_ab_mma6",
                (Stage::ScreenAb, 8) => "dh_screen_ab_mma8",
                _ => unreachable!(),
            }
        } else if self.use_small_scalar() {
            match (self.stage, self.rows) {
                (Stage::Screen(_), 1) => "dh_screen_s1",
                (Stage::Screen(_), 2) => "dh_screen_s2",
                (Stage::Screen(_), _) => "dh_screen_s4",
                (Stage::ScreenAb, 1) => "dh_screen_ab_s1",
                (Stage::ScreenAb, 2) => "dh_screen_ab_s2",
                (Stage::ScreenAb, _) => "dh_screen_ab_s4",
                _ => unreachable!(),
            }
        } else {
            &self.name()["cuda_".len()..]
        }
    }

    fn source(&self) -> Source {
        let src = PORT.source((self.tune, Some(("DH_ONLY", self.only()))), self.entry());
        if self.early && matches!(self.stage, Stage::Screen(_) | Stage::ScreenAb) {
            tessera_device::with_cuda_define(src, "DH_EARLY_PDL", 1)
        } else {
            src
        }
    }

    fn only(&self) -> usize {
        let ab = usize::from(matches!(self.stage, Stage::ScreenAb)) * 5;
        match self.stage {
            Stage::Screen(_) | Stage::ScreenAb if self.use_mma() => match self.mr {
                1 => 5 + ab,
                2 => 6 + ab,
                4 => 7 + ab,
                6 => 8 + ab,
                8 => 9 + ab,
                _ => unreachable!(),
            },
            Stage::Screen(_) | Stage::ScreenAb if self.use_small_scalar() => match self.rows {
                1 => 2,
                2 => 3,
                _ => 4,
            },
            Stage::Screen(_) | Stage::ScreenAb => 1,
            Stage::Rescore => 15,
            Stage::Seed => 16,
            Stage::Fold(..) | Stage::FoldGlobal => 17,
        }
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match (self.stage, input) {
            (Stage::Fold(..), 0)
            | (Stage::FoldGlobal, 0)
            | (Stage::Seed, 2)
            | (Stage::Rescore, 2 | 3) => form.name() == "u32",
            (Stage::Fold(..) | Stage::FoldGlobal, _) => false,
            (_, 0) => form_bf16(form) == Some(self.x_bf16),
            (Stage::Screen(_) | Stage::ScreenAb, 1) => form.name() == SCREEN,
            (Stage::ScreenAb, 2) | (Stage::Seed | Stage::Rescore, 1) => {
                form.name() == BF16_FORM.name()
            }
            _ => false,
        }
    }

    fn needs(&self) -> Needs {
        let split_ab = matches!(self.stage, Stage::ScreenAb);
        let norms = match self.stage {
            Stage::Screen(_) | Stage::ScreenAb if !self.use_mma() => {
                self.rows.min(self.bm()) * (self.k / 32) * 2
            }
            _ => 0,
        };
        let static_smem = if self.use_mma() {
            mma_static(usize::from(self.mr), split_ab)
        } else if self.use_small_scalar() {
            let mr_s = match self.rows {
                1 => 1,
                2 => 2,
                _ => 4,
            };
            self.tune.warps() * 152 * 4 + (mr_s * (self.tune.warps() * 2 + 1)) * 4
        } else if matches!(self.stage, Stage::Rescore) {
            (RESCORE_WARPS * RESCORE_MASK * 2 + RESCORE_MASK) * 4
        } else {
            0
        };
        Needs {
            dynamic_shared: norms,
            bf16_tile: self.use_mma(),
            ..PORT.module.needs(static_smem, self.threads())
        }
    }

    /// Row groups' rescore work and BF16 passes, as expected values.
    fn rescored(&self) -> (f64, f64) {
        let rate = self.share as f64 / (1000.0 * self.floor_ranks.max(1) as f64);
        let keep = 1.0 - rate;
        let hit = |(count, rows): (usize, usize)| {
            let any = 1.0 - keep.powi(rows as i32);
            (count as f64 * rows as f64 * rate, count as f64 * any)
        };
        let groups = [
            (self.rows / RESCORE_MASK, RESCORE_MASK),
            (1, self.rows % RESCORE_MASK),
        ];
        let [a, b] = groups.map(hit);
        (a.0 + b.0, a.1 + b.1)
    }

    /// Bytes and ops per stage, fitted to GB10 launch times.
    fn load(&self) -> Load {
        let (rows, n, k) = (self.rows as f64, self.n as f64, self.k as f64);
        let x = rows * k * if self.x_bf16 { 2.0 } else { 4.0 };
        let x_loads = if self.x_bf16 { 1.0 } else { 2.0 };
        let (rtiles, stiles) = (self.rescore_tiles(), self.screen_tiles());
        let vrows = if self.use_small_scalar() {
            1.0
        } else {
            self.tune.vrows() as f64
        };
        let tile_w = if self.use_small_scalar() {
            S_BN
        } else {
            self.tune.tile()
        };
        let warp_rows = (tile_w / self.tune.warps()) as f64;
        let compact = matches!(self.stage, Stage::Screen(true) | Stage::Rescore);
        let bounds = (if compact { 2.0 } else { 4.0 }) * rows * n;
        let (pairs, spairs) = (8.0 * rows * rtiles as f64, 8.0 * rows * stiles as f64);
        let (chunks, (work, passes)) = ((self.k / PASS) as f64, self.rescored());
        let records = n * k * RECORD_BYTES as f64 / RECORD as f64;
        let (group, unroll) = (self.tune.rows() as f64, self.tune.unroll() as f64);
        let yb = self.y_blocks();
        let sweeps = if self.use_small_scalar() {
            1.0
        } else {
            ((self.rows / LANES) * LANES.div_ceil(self.tune.rows())
                + (self.rows % LANES).div_ceil(self.tune.rows())) as f64
        };
        let shared = rows.min(group);
        let screen_load = |written| {
            if self.use_mma() {
                let groups_k = (self.k / 32) as f64;
                let nr = f64::from(self.mr);
                let x_pass = (nr / 2.0).max(1.0);
                (
                    stiles * yb,
                    vec![x, records * yb as f64],
                    written,
                    groups_k,
                    Ops {
                        bf16_flops: 256.0 * nr,
                        float: 8.0 * nr + 16.0 * x_pass + 4.0,
                        int: 8.0 + 3.5 * x_pass,
                        decode: 4.0,
                        special: 0.5 * x_pass,
                        loads: 1.1,
                        shared: 2.0 * nr + 0.5 * x_pass,
                        held: match self.mr {
                            1 => 72.0,
                            2 => 76.0,
                            4 => 114.0,
                            6 => 124.0,
                            _ => 180.0,
                        },
                        ..Ops::default()
                    },
                )
            } else {
                let held = if self.use_small_scalar() {
                    match self.rows {
                        1 => 48.0,
                        2 => 64.0,
                        _ => 84.0,
                    }
                } else {
                    2.0 * vrows * group + 3.0 * vrows * unroll + 96.0
                };
                (
                    stiles * yb,
                    vec![x, records * sweeps],
                    written,
                    warp_rows / vrows * chunks * (rows / yb as f64),
                    Ops {
                        float: 10.0 * vrows,
                        loads: x_loads + vrows / shared,
                        held,
                        ..Ops::default()
                    },
                )
            }
        };
        let (groups, reads, written, trips, trip) = match self.stage {
            Stage::Screen(floors) => screen_load(bounds + if floors { spairs } else { 0.0 }),
            Stage::ScreenAb => screen_load(2.0 * bounds + spairs),
            Stage::Seed => (
                self.rows,
                vec![x, 2.0 * rows * k, spairs],
                4.0 * rows,
                chunks.max(1.0),
                Ops {
                    float: 8.0,
                    loads: x_loads / 2.0 + 1.0,
                    held: 4.0 * unroll + 32.0,
                    ..Ops::default()
                },
            ),
            Stage::Fold(true, 2) => (self.rows, vec![spairs], 8.0 * rows, 1.0, Ops::default()),
            Stage::Fold(true, _) => (self.rows, vec![spairs], 4.0 * rows, 1.0, Ops::default()),
            Stage::Fold(false, 2) => (self.rows, vec![pairs], 8.0 * rows, 1.0, Ops::default()),
            Stage::Fold(false, _) => (self.rows, vec![pairs], 4.0 * rows, 1.0, Ops::default()),
            Stage::FoldGlobal => (
                self.rows,
                vec![8.0 * rows * self.ranks as f64],
                4.0 * rows,
                1.0,
                Ops::default(),
            ),
            Stage::Rescore => (
                rtiles * yb,
                vec![x, bounds, 2.0 * n * k * passes],
                pairs,
                (RESCORE_TILE / RESCORE_WARPS) as f64 * chunks * (work / yb as f64),
                Ops {
                    float: 8.0,
                    loads: x_loads / 2.0 + 1.0 / rows.min(4.0),
                    held: 80.0,
                    ..Ops::default()
                },
            ),
        };
        let needs = self.needs();
        Load {
            threads: groups * self.threads(),
            group: self.threads(),
            trips: trips.max(1.0),
            trip: Ops {
                width: 16.0,
                fresh: 1.0,
                ..trip
            },
            reads,
            written,
            flight: 16.0 * unroll,
            group_bytes: (needs.group_bytes + needs.dynamic_shared) as f64,
        }
    }
}

fn head_launches(h: &Head, s: &Step) -> Vec<Launch> {
    let counts = |v: &[usize]| v.iter().map(|&c| Arg::count(c)).collect::<Vec<_>>();
    let sizes = counts(&[h.rows, h.n, h.k, usize::from(h.x_bf16)]);
    let (args, grid) = match h.stage {
        Stage::Screen(pairs) => {
            let on = f32::from(u8::from(h.exact));
            let mut a = vec![s.read(0), s.read(1), s.out()];
            a.extend(sizes);
            a.extend([
                Arg::value(&(on * err_step())),
                Arg::value(&(on * dot_slack(h.k))),
            ]);
            a.push(Arg::count(usize::from(pairs)));
            a.extend(h.post.args());
            (a, (h.screen_tiles(), h.y_blocks()))
        }
        Stage::ScreenAb => {
            let mut a = vec![s.read(0), s.read(1), s.read(2), s.out()];
            a.extend(sizes);
            a.extend([Arg::value(&err_step()), Arg::value(&dot_slack(h.k))]);
            a.push(Arg::count(1));
            (a, (h.screen_tiles(), h.y_blocks()))
        }
        Stage::Seed => {
            let mut a = vec![s.read(0), s.read(1), s.read(2), s.out()];
            a.extend(sizes);
            a.extend(counts(&[h.screen_tiles(), 1]));
            a.extend(h.post.args());
            (a, (h.rows, 1))
        }
        Stage::Fold(floors, mode) => {
            let mut a = vec![s.read(0), s.out()];
            a.extend(counts(&[
                h.rows,
                h.n,
                if floors {
                    h.screen_tiles()
                } else {
                    h.rescore_tiles()
                },
                usize::from(floors),
                usize::from(mode),
                h.first,
                h.whole,
            ]));
            (a, (h.rows, 1))
        }
        Stage::FoldGlobal => {
            let mut a = vec![s.read(0), s.out()];
            a.extend(counts(&[h.rows, h.whole, h.ranks, 0, 0, 0, h.pad]));
            (a, (h.rows, 1))
        }
        Stage::Rescore => {
            let mut a = vec![s.read(0), s.read(1), s.read(2), s.read(3), s.out()];
            a.extend(sizes);
            a.extend(h.post.args());
            a.push(Arg::count(h.floor_ranks));
            (a, (h.rescore_tiles(), h.y_blocks()))
        }
    };
    let shape = Shape::grid(grid, h.threads());
    vec![Launch { args, shape }]
}

/// Static shared bytes for MMA screen with `mr` row blocks.
fn mma_static(mr: usize, split_ab: bool) -> usize {
    let bm = mr * 16;
    let st = 2 * bm * 32 * 4;
    let ep = (if split_ab { 2 } else { 1 } * 16 * 68 + 8 * 16 * 2) * 4;
    st.max(ep) + (2 * bm * 2 + bm) * 4
}

/// Picks the MMA row multiplier minimizing weight passes within `group_bytes`.
fn pick_mr(rows: usize, group_bytes: usize) -> Option<u8> {
    let mut best: Option<(usize, u8)> = None;
    for mr in [1u8, 2, 4, 6, 8] {
        let bm = usize::from(mr) * 16;
        if mma_static(usize::from(mr), true) > group_bytes {
            continue;
        }
        let yb = rows.div_ceil(bm);
        if best.is_none_or(|(by, _)| yb < by) {
            best = Some((yb, mr));
        }
    }
    best.map(|(_, mr)| mr)
}

/// Matmul `mat` over screened BF16 rows: input, rows, records, sizes.
pub(super) fn screened(tree: &Tree, mat: T, port: &'static base::Port) -> Option<([T; 3], Head)> {
    let (x, w) = (tree.node(mat).args[0], tree.node(mat).args[1]);
    let records = tree.screen(w)?;
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let rows = tree.elements(x) / k.max(1);
    let fits = |v: usize| u32::try_from(v).is_ok();
    if k == 0
        || !k.is_multiple_of(PASS)
        || rows == 0
        || !fits(rows)
        || !fits(n)
        || !fits(k)
        || rows.checked_mul(n).is_none()
        || rows.checked_mul(k).is_none()
    {
        return None;
    }
    let tgt = target(tree, rows);
    let tune = port.tune(&tree.knobs, &tgt);
    let knobs = Share::at(&tree.knobs, tgt);
    let share = knobs.cand();
    let mr = if x_bf16
        && rows >= knobs.mma_rows()
        && tune.warps() == 8
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80)
    {
        pick_mr(rows, tree.group_bytes).unwrap_or(0)
    } else {
        0
    };
    // MTP drafts read tapped rows and skip the exact rescore.
    let exact = !matches!(tree.g.nodes[tree.node(x).from.0 as usize].op, Op::Input { entry, port }
        if tree.g.entries[entry as usize].inputs[port as usize].role == Role::Taps);
    let stage = Stage::Screen(true);
    let head = Head {
        stage,
        rows,
        n,
        k,
        first: 0,
        whole: n,
        ranks: 1,
        pad: n,
        floor_ranks: 1,
        x_bf16,
        mr,
        exact,
        early: tree.weighed(records),
        post: Post::none(),
        share,
        tune,
    };
    Some(([x, w, records], head))
}

/// Positive finite `Scale` stage at `t`, when unshared and f32.
fn scale_of(tree: &Tree, t: T) -> Option<(T, f32)> {
    if tree.root(t) || tree.node(t).form.name() != "f32" {
        return None;
    }
    match tree.node(t).term {
        Term::Stage(GStage::Scale(s)) if s > 0.0 && s.is_finite() => {
            Some((tree.node(t).args[0], s))
        }
        _ => None,
    }
}

/// Peels pre-scales, optional `Tanh`, and optional post-scale.
fn peel_post(tree: &Tree, cur: T) -> (T, Post) {
    let one = 1.0f32.to_bits();
    let is_tanh = |t: T| {
        !tree.root(t)
            && tree.node(t).form.name() == "f32"
            && tree.node(t).term == Term::Stage(GStage::Act(Act::Tanh))
    };
    let pre_scales = |t: T| match scale_of(tree, t) {
        Some((p1, b)) => match scale_of(tree, p1) {
            Some((p0, a)) => (p0, a.to_bits(), b.to_bits()),
            None => (p1, b.to_bits(), one),
        },
        None => (t, one, one),
    };
    if let Some((prev, s2)) = scale_of(tree, cur) {
        if is_tanh(prev) {
            let (mat, s0, s1) = pre_scales(tree.node(prev).args[0]);
            return (
                mat,
                Post {
                    s0,
                    s1,
                    tanh: true,
                    s2: s2.to_bits(),
                },
            );
        }
        let (mat, s0, s1) = match scale_of(tree, prev) {
            Some((p0, a)) => (p0, a.to_bits(), s2.to_bits()),
            None => (prev, s2.to_bits(), one),
        };
        return (
            mat,
            Post {
                s0,
                s1,
                tanh: false,
                s2: one,
            },
        );
    }
    if is_tanh(cur) {
        let (mat, s0, s1) = pre_scales(tree.node(cur).args[0]);
        return (
            mat,
            Post {
                s0,
                s1,
                tanh: true,
                s2: one,
            },
        );
    }
    (cur, Post::none())
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    if tree.node(at).term == Term::Op(Op::Matmul) {
        let ([x, w, records], h) = screened(tree, at, port)?;
        if tree.node(at).form.name() != "f32" || h.n <= NARROW {
            return None;
        }
        if !h.exact {
            // Draft logits come from the INT4 records.
            let h = h.at(Stage::Screen(false));
            return Some(Ok(vec![Draft::new(h, [x, records], h.rows * h.n)]));
        }
        if tree.screen_node() == Some(at) {
            let len = h.rows * (2 * h.n + 2 * h.screen_tiles() + h.k);
            let h = h.at(Stage::ScreenAb);
            return Some(Ok(vec![Draft::new(h, [x, records, w], len)]));
        }
        return None;
    }
    if let Some(res) = global::propose_global(tree, at, port) {
        return Some(res);
    }
    let sites::Top {
        x,
        rows,
        width,
        k: top_k,
        first,
        whole,
    } = tree.site(at)?;
    let (mat, post) = peel_post(tree, x);
    // BF16 logits would round ties that the f32 rescore separates.
    let f32 = tree.node(mat).form.name() == "f32";
    if top_k != 1 || tree.root(mat) || tree.node(mat).term != Term::Op(Op::Matmul) || !f32 {
        return None;
    }
    let ([x, w, records], mut h) = screened(tree, mat, port)?;
    h.post = post;
    if h.rows != rows
        || h.n != width
        || first.checked_add(width).is_none_or(|end| end > whole)
        || u32::try_from(first).is_err()
        || u32::try_from(whole).is_err()
    {
        return Some(Err(format!(
            "{rows} rows of {width} (offset {first} in {whole}) out of range"
        )));
    }
    // The rescore sums in the wide GEMV order.
    if h.n <= NARROW {
        return Some(Err(format!("a head of {width} may decode narrow")));
    }
    // Generic TopK keeps each rank's local floor.
    h.first = first;
    h.whole = whole;
    h.pad = whole;
    h.floor_ranks = 1;
    let (rtiles, stiles) = (h.rescore_tiles(), h.screen_tiles());
    let screen = Draft::new(h, [x, records], bounds_u32(rows, h.n) + 2 * rows * stiles);
    let guess = Draft::new(h.at(Stage::Fold(true, 0)), [Read::Draft(0)], rows);
    if !h.exact {
        return Some(Ok(vec![screen, guess]));
    }
    let seed = Draft::new(
        h.at(Stage::Seed),
        [Read::Node(x), Read::Node(w), Read::Draft(0)],
        rows,
    );
    let reads = [Read::Node(x), Read::Node(w), Read::Draft(0), Read::Draft(1)];
    Some(Ok(vec![
        screen,
        seed,
        Draft::new(h.at(Stage::Rescore), reads, 2 * rows * rtiles),
        Draft::new(h.at(Stage::Fold(false, 0)), [Read::Draft(2)], rows),
    ]))
}

/// Whether a plain float form is BF16.
fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// The plan target for `rows` on the tree's chip.
pub(super) fn target<'a>(tree: &'a Tree<'_>, rows: usize) -> Target<'a> {
    Target {
        rows: rows as u64,
        chip: &tree.chip,
    }
}
