//! Metal tile-streaming trellis matmul for decode and prefill.

use crate::trellis_picked_sk::{PickedTrellisMetal, SplitConfig, split_k_picked, split_way};
use crate::trellis_tensor::{
    DENSE_SMEM, ROWS as TX_ROWS, TX_THREADS, dense_source, pick_turn_draft, tensor_way,
};
use tessera_graph::Order;
use tessera_linear::Dense;
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, Unscaled, group_launch, group_load};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{MUL1_F16_BOOK, parse_form, parse_form_half, parse_mix_form};

pub(crate) const BLOCK: usize = 128;
pub(crate) const THREADS: usize = 256;
pub(crate) const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("trellis_metal.metal"),
    "\n",
    include_str!("trellis_metal_picked.metal")
);
pub(crate) const DEC_SMEM: usize = 4 * 128 * 2;
const PF16_SMEM: usize = (16 * 132 + 8 * 16 * 18) * 2;
const PF32_SMEM: usize = (32 * 132 + 8 * 16 * 18) * 2;
const PF64_SMEM: usize = (64 * 132 + 8 * 16 * 18) * 2;
const MAX_GROUP_EXPERTS: usize = 1024;
const GROUP_SMEM: usize = (2 * (MAX_GROUP_EXPERTS + 1) + 18) * 4;
const GRP_BM: usize = 4;
const GRP_SMEM: usize = 8 * BLOCK * 2 + GRP_BM * 4;
pub(crate) const GUESS: f64 = 2.0e-11;
/// The pmul1x-f16 book, decoded as integers and scaled once.
const PMUL1X_F16: u32 = 3;

/// `parse_form`'s forms plus whole-width 2-, 3- and 4-bit pmul1x-f16.
fn metal_form(name: &str) -> Option<(u32, u32)> {
    parse_form(name).or_else(|| match parse_form_half(name)? {
        (k2 @ (4 | 6 | 8), PMUL1X_F16) => Some((k2 / 2, PMUL1X_F16)),
        _ => None,
    })
}

/// Books with dedicated rotated kernels.
fn fast_book(book: u32) -> bool {
    matches!(book, 0 | 1 | 2 | PMUL1X_F16 | 4)
}

tessera_registry::knob_table! {
    kernel "trellis_metal" as TrellisTune;
    splits, knob 1..=16, unset;
    split_max_rows = 8, knob 1..=8;
    split_goal = 80, knob 1..=1024;
    split_cap = 8, knob 1..=16;
    mid_rows = 16, knob 8..=64;
    pf32_max_rows = 32, knob 16..=2048;
}

tessera_registry::knob_table! {
    kernel "picked_trellis_metal" as PickedTune;
    group_min_rows = 16, knob 1..=512;
    pf_min_rows = 64, knob 1..=2048;
    pf_density = 2, knob 1..=32;
    pf_bm32_per_expert = 16, knob 1..=1024;
    pf_bm64_per_expert = 32, knob 1..=1024;
    dec_splits, knob 1..=16, unset;
    dec_split_goal = 128, knob 1..=1024;
    dec_split_min_k = 1024, knob 256..=8192;
    dec_split_cap = 8, knob 1..=16;
}

fn split_k(tune: TrellisTune<'_>, m: usize, n: usize, k: usize) -> usize {
    let ibs = k / BLOCK;
    if m > tune.split_max_rows() || ibs <= 1 {
        return 1;
    }
    if let Some(s) = tune.splits() {
        return s.min(ibs);
    }
    let goal = tune.split_goal();
    let cap = tune.split_cap();
    goal.div_ceil(n / BLOCK).clamp(1, cap).min(ibs)
}

pub(crate) fn fixed(entry: &'static str) -> Source {
    tessera_lower::Source::metal(SOURCE, entry)
}

fn tile_rows(m: usize, mid_rows: usize, pf32_max_rows: usize) -> usize {
    if m <= 8 {
        m
    } else if m <= mid_rows {
        16
    } else if m <= pf32_max_rows {
        32
    } else {
        64
    }
}

macro_rules! k3 {
    ($p:literal, $s:literal) => {
        [
            concat!("tm_", $p, "k2_", $s),
            concat!("tm_", $p, "k3_", $s),
            concat!("tm_", $p, "k4_", $s),
        ]
    };
}
macro_rules! dense_d {
    ($p:literal, $($s:literal),+) => { [$(k3!($p, $s)),+] };
}
macro_rules! dense_pf {
    ($s:literal) => {
        [k3!("", $s), k3!("mul1_", $s), k3!("pmcgx_", $s)]
    };
}
const DENSE_D: [[[&str; 3]; 8]; 3] = [
    [
        k3!("", "d1"),
        k3!("mcg_", "d2"),
        k3!("mcg_", "d3"),
        k3!("mcg_", "d4"),
        k3!("mcg_", "d5"),
        k3!("mcg_", "d6"),
        k3!("mcg_", "d7"),
        k3!("mcg_", "d8"),
    ],
    dense_d!("mul1_", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"),
    dense_d!("pmcgx_", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"),
];
const DENSE_D_GEN: [&str; 8] = [
    "tm_gen_d1",
    "tm_gen_d2",
    "tm_gen_d3",
    "tm_gen_d4",
    "tm_gen_d5",
    "tm_gen_d6",
    "tm_gen_d7",
    "tm_gen_d8",
];
const DENSE_PF: [[[&str; 3]; 3]; 3] = [dense_pf!("pf16"), dense_pf!("pf32"), dense_pf!("pf64")];

fn entry(t: &TrellisMetal) -> &'static str {
    let m = t.shape[0];
    let ki = t.bits.checked_sub(2).filter(|&i| i < 3).map(|i| i as usize);
    if m <= 8 {
        if let Some(k) = ki.filter(|_| t.book <= 2) {
            return DENSE_D[t.book as usize][m - 1][k];
        }
        return DENSE_D_GEN[m - 1];
    }
    let tier = if m <= t.mid_rows {
        0
    } else if m <= t.pf32_max_rows {
        1
    } else {
        2
    };
    match ki {
        Some(k) if t.book <= 2 => DENSE_PF[tier][t.book as usize][k],
        _ => ["tm_gen_pf16", "tm_gen_pf32", "tm_gen_pf64"][tier],
    }
}

fn smem_bytes(m: usize, book: u32, mid_rows: usize, pf32_max_rows: usize) -> usize {
    if m <= 8 {
        m.min(4) * 128 * 4 + usize::from(book == 1 && m == 8) * 2048
    } else if m <= mid_rows {
        PF16_SMEM
    } else if m <= pf32_max_rows {
        PF32_SMEM
    } else {
        PF64_SMEM
    }
}

fn metal_needs(t: &TrellisMetal) -> Needs {
    if t.tx {
        return Needs {
            tensor_ops: true,
            ..Needs::metal(TX_THREADS, DENSE_SMEM)
        };
    }
    let m = t.shape[0];
    Needs {
        tile: m > 8,
        ..Needs::metal(THREADS, smem_bytes(m, t.book, t.mid_rows, t.pf32_max_rows))
    }
}

fn dense_name(t: &TrellisMetal) -> &'static str {
    let base = match (t.tx, t.turned_in || t.turned_out) {
        (true, true) => "trellis_turned_tx",
        (true, false) => "trellis_metal_tx",
        (false, true) => "trellis_turned",
        (false, false) => "trellis_metal",
    };
    t.form.suffixed(base)
}

/// Dense Metal trellis matmul for decode, MMA, and tensor-op prefill.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = dense_name(self),
    sizes = [self.shape[0], self.shape[1], self.shape[2]],
    work = self.shape[0] * self.shape[1] * self.shape[2],
    guess = GUESS,
    accepts = accepts,
    emits = crate::f32_only,
    needs = metal_needs(self),
    order = Order::PerConfig,
    source = if self.tx { dense_source(self.book) } else { fixed(entry(self)) },
    launches = launches,
    load = load,
    load_key = dense_load_key(self),
)]
struct TrellisMetal {
    shape: [usize; 3],
    splits: usize,
    mid_rows: usize,
    pf32_max_rows: usize,
    bits: u32,
    book: u32,
    turned_in: bool,
    turned_out: bool,
    scale_out: bool,
    half_in: bool,
    tx: bool,
    form: &'static dyn Stored,
}

fn dense_load_key(t: &TrellisMetal) -> u64 {
    tessera_lower::load_key((
        t.shape,
        [t.splits, t.mid_rows, t.pf32_max_rows],
        [t.bits, t.book],
        [t.turned_in, t.turned_out, t.scale_out, t.half_in, t.tx],
        t.form.name(),
    ))
}

fn accepts(k: &TrellisMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.form.name(),
        _ => form.name() == "f32",
    }
}

fn load(t: &TrellisMetal, _: usize) -> Option<Load> {
    let [m, n, k] = t.shape;
    let bm = if t.tx {
        TX_ROWS
    } else {
        tile_rows(m, t.mid_rows, t.pf32_max_rows)
    };
    let th = if t.tx { TX_THREADS } else { THREADS };
    let down = m.div_ceil(bm);
    let groups = (n / BLOCK) * t.splits * down;
    let x_bytes = if t.tx {
        2 * down * TX_ROWS * k
    } else if m <= 8 || t.half_in {
        2 * m * k
    } else {
        4 * m * k
    };
    let mut reads = vec![t.form.bytes(n * k) as f64, x_bytes as f64];
    if t.turned_in {
        reads.push((4 * k) as f64);
    }
    if t.scale_out && t.splits == 1 {
        reads.push((4 * n) as f64);
    }
    let smem = if t.tx {
        DENSE_SMEM
    } else {
        smem_bytes(m, t.book, t.mid_rows, t.pf32_max_rows)
    };
    let mut load = Load {
        threads: groups * th,
        group: th,
        trips: (k / BLOCK).div_ceil(t.splits) as f64,
        reads,
        written: (4 * t.splits * m * n) as f64,
        flight: 1024.0,
        group_bytes: smem as f64,
        ..Load::default()
    };
    if m > 8 {
        let flops = 2.0 * (down * bm * n * k) as f64 / (load.threads as f64 * load.trips);
        if t.tx {
            load.trip.tensor_flops = flops;
        } else {
            load.trip.bf16_flops = flops;
        }
    }
    Some(load)
}

fn launches(t: &TrellisMetal, step: &Step) -> Vec<Launch> {
    let [m, n, k] = t.shape;
    let bm = if t.tx {
        TX_ROWS
    } else {
        tile_rows(m, t.mid_rows, t.pf32_max_rows)
    };
    let shape = Shape::Grid {
        across: (n / BLOCK) * t.splits,
        down: m.div_ceil(bm),
        threads: if t.tx { TX_THREADS } else { THREADS },
    };
    let suh = if t.turned_in {
        step.read(2)
    } else {
        step.read(0)
    };
    let svh = if t.scale_out && t.splits == 1 {
        step.read(if t.turned_in { 3 } else { 2 })
    } else {
        step.read(0)
    };
    let turned_mask = usize::from(t.turned_in)
        | (usize::from(t.turned_out && t.splits == 1) << 1)
        | (usize::from(t.scale_out && t.splits == 1) << 2)
        | (usize::from(t.half_in) << 3);
    let args = vec![
        step.read(0),
        step.read(1),
        suh,
        svh,
        step.out(),
        Arg::count(m),
        Arg::count(n),
        Arg::count(k),
        Arg::count(t.splits),
        Arg::value(&t.bits),
        Arg::value(&t.book),
        Arg::count(turned_mask),
    ];
    vec![Launch { args, shape }]
}

/// Hoisted half4 input transform for decode and prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.swiz { "trellis_turn_in_swiz" } else { "trellis_turn_in" },
    sizes = [self.shape[0], self.shape[1]],
    work = self.shape[0] * self.shape[1],
    guess = GUESS,
    accepts = f32_accepts,
    emits = crate::f32_only,
    needs = Needs::metal(turn_in_threads(self.shape[0], self.swiz), 0),
    order = Order::PerConfig,
    source = fixed(if self.swiz { "tm_turn_in_swiz" } else { "tm_turn_in_pf" }),
    launches = turn_in_launches,
    load = turn_in_load,
    load_key = tessera_lower::load_key((self.shape, self.turned, self.swiz, self.pad)),
)]
struct MetalTurnIn {
    shape: [usize; 2],
    turned: bool,
    swiz: bool,
    pad: bool,
}

fn f32_accepts<K>(_: &K, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn turn_in_threads(m: usize, swiz: bool) -> usize {
    if swiz {
        (m * 32).clamp(32, THREADS)
    } else {
        THREADS
    }
}

fn turn_in_load(t: &MetalTurnIn, _: usize) -> Option<Load> {
    let [m, k] = t.shape;
    let m_out = if t.pad {
        m.next_multiple_of(TX_ROWS)
    } else {
        m
    };
    let th = turn_in_threads(m, t.swiz);
    let groups = (k / BLOCK) * m_out.div_ceil(8);
    let mut reads = vec![(4 * m * k) as f64];
    if t.turned {
        reads.push((4 * k) as f64);
    }
    Some(Load {
        threads: groups * th,
        group: th,
        trips: 1.0,
        reads,
        written: (2 * m_out * k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn turn_in_launches(t: &MetalTurnIn, step: &Step) -> Vec<Launch> {
    let [m, k] = t.shape;
    let m_out = if t.pad {
        m.next_multiple_of(TX_ROWS)
    } else {
        m
    };
    let suh = if t.turned { step.read(1) } else { step.read(0) };
    let flags = usize::from(t.turned) | (usize::from(t.pad) << 1);
    vec![Launch {
        args: vec![
            step.read(0),
            suh,
            step.out(),
            Arg::count(m),
            Arg::count(k),
            Arg::count(flags),
        ],
        shape: Shape::Grid {
            across: k / BLOCK,
            down: m_out.div_ceil(8),
            threads: turn_in_threads(m, t.swiz),
        },
    }]
}

/// Deterministic split-K reduction and optional output rotation on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_reduce",
    sizes = [self.shape[0], self.shape[1], self.splits],
    work = self.shape[0] * self.shape[1] * self.splits,
    guess = GUESS,
    accepts = f32_accepts,
    emits = crate::f32_only,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_reduce"),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tessera_lower::load_key((self.shape, self.splits, self.turned, self.scaled)),
)]
struct MetalReduce {
    shape: [usize; 2],
    splits: usize,
    turned: bool,
    scaled: bool,
}

fn reduce_load(r: &MetalReduce, _: usize) -> Option<Load> {
    let [m, n] = r.shape;
    let mut reads = vec![(4 * r.splits * m * n) as f64];
    if r.scaled {
        reads.push((4 * n) as f64);
    }
    Some(Load {
        threads: (n / BLOCK) * THREADS,
        group: THREADS,
        trips: r.splits as f64,
        reads,
        written: (4 * m * n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &MetalReduce, step: &Step) -> Vec<Launch> {
    let [m, n] = r.shape;
    let shape = Shape::Grid {
        across: n / BLOCK,
        down: 1,
        threads: THREADS,
    };
    let svh = if r.scaled { step.read(1) } else { step.read(0) };
    let mask = usize::from(r.turned) | (usize::from(r.scaled) << 1);
    let args = vec![
        step.read(0),
        svh,
        step.out(),
        Arg::count(m),
        Arg::count(n),
        Arg::count(r.splits),
        Arg::count(mask),
    ];
    vec![Launch { args, shape }]
}

fn build_drafts(t: TrellisMetal, [x, w]: [T; 2], [suh, svh]: [Option<T>; 2]) -> Vec<Draft> {
    let [m, n, k] = t.shape;
    let splits = t.splits;
    let in_reads: Vec<Read> = [Some(x), suh]
        .into_iter()
        .flatten()
        .map(Read::Node)
        .collect();
    let m_reads: Vec<Read> = [Read::Draft(0), Read::Node(w)]
        .into_iter()
        .chain(svh.map(Read::Node))
        .collect();
    if m <= 8 || (splits == 1 && m > t.mid_rows) {
        let swiz = m <= 8;
        let turn_in = MetalTurnIn {
            shape: [m, k],
            turned: suh.is_some(),
            swiz,
            pad: false,
        };
        let d0 = Draft::new(turn_in, in_reads.clone(), (m * k) / 2);
        if swiz && splits > 1 {
            let matmul = TrellisMetal {
                turned_in: false,
                turned_out: false,
                scale_out: false,
                half_in: false,
                ..t
            };
            let r_reads = [Read::Draft(1)].into_iter().chain(svh.map(Read::Node));
            let red = MetalReduce {
                shape: [m, n],
                splits,
                turned: t.turned_out,
                scaled: svh.is_some(),
            };
            return vec![
                d0,
                Draft::new(matmul, [Read::Draft(0), Read::Node(w)], splits * m * n),
                Draft::new(red, r_reads, m * n),
            ];
        }
        let matmul = TrellisMetal {
            turned_in: false,
            turned_out: t.turned_out,
            scale_out: svh.is_some(),
            half_in: !swiz,
            ..t
        };
        let mut out = vec![d0, Draft::new(matmul.clone(), m_reads.clone(), m * n)];
        if !swiz && m > t.pf32_max_rows && m >= TX_ROWS && i32::try_from(TX_ROWS * k).is_ok() {
            let m_pad = m.next_multiple_of(TX_ROWS);
            let pad_turn = MetalTurnIn {
                pad: true,
                ..turn_in
            };
            out.push(Draft::new(pad_turn, in_reads, (m_pad * k) / 2).choice(1));
            out.push(Draft::new(TrellisMetal { tx: true, ..matmul }, m_reads, m * n).choice(1));
        }
        return out;
    }
    let reads = [Some(x), Some(w), suh, svh]
        .into_iter()
        .flatten()
        .map(Read::Node);
    vec![Draft::new(t, reads, m * n)]
}

fn dense_drafts(
    tree: &Tree,
    shape: [usize; 3],
    (bits, book): (u32, u32),
    form: &'static dyn Stored,
    xw: [T; 2],
    turn: [Option<T>; 2],
) -> Vec<Draft> {
    let [m, n, k] = shape;
    let tune = TrellisTune::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    let kernel = TrellisMetal {
        shape,
        splits: split_k(tune, m, n, k),
        mid_rows: tune.mid_rows(),
        pf32_max_rows: tune.pf32_max_rows(),
        bits,
        book,
        turned_in: turn[0].is_some(),
        turned_out: turn[0].is_some(),
        scale_out: turn[1].is_some(),
        half_in: false,
        tx: false,
        form,
    };
    build_drafts(kernel, xw, turn)
}

fn drafts(d: &Dense, tree: &Tree) -> Vec<Draft> {
    let turn = d.turn.map_or([None, None], |[u, v]| [Some(u), Some(v)]);
    dense_drafts(
        tree,
        [d.m, d.n, d.k],
        (d.bits, d.book),
        d.form,
        [d.x, d.w],
        turn,
    )
}

/// Matches `Hadamard(Matmul(Hadamard(Mul(x, suh)), w))` without trailing `svh`.
fn eval_unscaled_rotated(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let Unscaled { x, w, suh, block } = tree.site::<Unscaled>(at)?;
    let form = tree.node(w).form;
    if block != BLOCK as u32 || !form.name().starts_with("trellis") {
        return None;
    }
    if tree.node(at).form.name() != "f32" {
        return Some(Err(format!("output form {}", tree.node(at).form.name())));
    }
    let Some((bits, book)) = metal_form(form.name()) else {
        return Some(Err(format!("unsupported trellis form {}", form.name())));
    };
    let [n, k] = tree.node(w).shape[..] else {
        return Some(Err("trellis weight is not 2D".into()));
    };
    if !tree.leaf(w) {
        return Some(Err("trellis weight is not a direct leaf".into()));
    }
    if !n.is_multiple_of(BLOCK) || !k.is_multiple_of(BLOCK) {
        return Some(Err(format!("shape {n}x{k} must divide by {BLOCK}")));
    }
    if tree.node(x).form.name() != "f32" {
        return Some(Err(format!("input form {}", tree.node(x).form.name())));
    }
    let m = tree.elements(x) / k;
    if m == 0 {
        return Some(Err("m=0".into()));
    }
    if tree.elements(suh) != k || tree.node(suh).form.name() != "f32" {
        return Some(Err("rotation scale mismatch".into()));
    }
    Some(Ok(dense_drafts(
        tree,
        [m, n, k],
        (bits, book),
        form,
        [x, w],
        [Some(suh), None],
    )))
}

fn eval_metal(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if let Some(res) = Dense::find_half(tree, at, BLOCK, false) {
        return Some(res.and_then(|d| {
            // Half widths and mul1-f16 have no Metal decoder.
            if d.k2 % 2 == 1 || d.k2 > 8 || d.book == MUL1_F16_BOOK {
                return Err(format!("unsupported trellis form {}", d.form.name()));
            }
            Ok(drafts(&d, tree))
        }));
    }
    eval_unscaled_rotated(tree, at)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    eval_metal(tree, at)?.ok()
}

fn why(tree: &Tree, at: T) -> Option<String> {
    eval_metal(tree, at)?.err()
}

tessera_lower::rule!("trellis_metal", propose, why = why, lacks = LACKS);

/// Groups routed row indices by expert into work tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_group",
    sizes = [self.rows, self.count, self.bm],
    work = self.rows + self.count,
    guess = GUESS,
    accepts = pick_group_accepts,
    emits = crate::f32_only,
    needs = Needs::metal(THREADS, GROUP_SMEM),
    order = Order::PerConfig,
    source = fixed("tm_pick_group"),
    launches = pick_group_launches,
    load = pick_group_load,
)]
pub(crate) struct MetalPickGroup {
    pub(crate) rows: usize,
    pub(crate) count: usize,
    pub(crate) first: usize,
    pub(crate) bm: usize,
}

fn pick_group_accepts(_: &MetalPickGroup, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

pub(crate) fn max_pick_tiles(rows: usize, count: usize, bm: usize) -> usize {
    rows.min(rows / bm + count + 1)
}

fn pick_group_load(g: &MetalPickGroup, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(g.rows, g.count, g.bm);
    Some(group_load(g.rows, tiles, THREADS, GROUP_SMEM))
}

fn pick_group_launches(g: &MetalPickGroup, step: &Step) -> Vec<Launch> {
    group_launch(step, [g.rows, g.count, g.first, g.bm], THREADS)
}

/// Grouped decode (`bm = 4`) and MMA prefill on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(picked_grouped_name(self)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = picked_pf_accepts,
    emits = crate::f32_only,
    needs = picked_pf_needs(self),
    order = Order::PerConfig,
    source = fixed(picked_pf_entry(self)),
    launches = picked_pf_launches,
    load = picked_pf_load,
)]
struct PickedTrellisPfMetal {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
    turned_at: Option<usize>,
}

fn picked_grouped_name(p: &PickedTrellisPfMetal) -> &'static str {
    match (p.bm == GRP_BM, p.site.turned) {
        (true, true) => "picked_metal_grp_t",
        (true, false) => "picked_metal_grp",
        (false, true) => "picked_metal_pf_t",
        (false, false) => "picked_metal_pf",
    }
}

fn picked_pf_accepts(p: &PickedTrellisPfMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => form.name() == "f32",
        i if Some(i) == p.turned_at => form.name() == "f32",
        _ => p.site.accepts(input, form),
    }
}

fn picked_pf_fast(p: &PickedTrellisPfMetal) -> bool {
    fast_book(p.book) && p.site.turned
}

fn picked_pf_entry(p: &PickedTrellisPfMetal) -> &'static str {
    macro_rules! book_row {
        ($k:literal) => {
            [
                concat!("tm_", $k, "_mcg_t"),
                concat!("tm_", $k, "_mul1_t"),
                concat!("tm_", $k, "_pmcgx_t"),
                concat!("tm_", $k, "_pmul1xf16_t"),
                concat!("tm_", $k, "_pmul1x_t"),
            ]
        };
    }
    const ROWS: [[&str; 5]; 4] = [
        book_row!("pickgrp"),
        book_row!("pickmix_pf16"),
        book_row!("pickmix_pf32"),
        book_row!("pickmix_pf64"),
    ];
    let tier = match p.bm {
        GRP_BM => 0,
        16 => 1,
        64 => 3,
        _ => 2,
    };
    if p.site.turned && fast_book(p.book) {
        return ROWS[tier][p.book as usize];
    }
    match p.bm {
        GRP_BM => "tm_pickgrp_gen",
        16 => "tm_pick_pf16_gen",
        _ => "tm_pick_pf32_gen",
    }
}

fn picked_pf_smem(p: &PickedTrellisPfMetal) -> usize {
    if p.bm == GRP_BM {
        GRP_SMEM
    } else if picked_pf_fast(p) {
        (p.bm * 136 + 8 * 16 * 20) * 2 + p.bm * 4
    } else {
        (p.bm * 132 + 8 * 16 * 20) * 4 + p.bm * 4
    }
}

fn picked_pf_needs(p: &PickedTrellisPfMetal) -> Needs {
    Needs {
        tile: p.bm != GRP_BM,
        ..Needs::metal(THREADS, picked_pf_smem(p))
    }
}

fn picked_pf_load(p: &PickedTrellisPfMetal, _: usize) -> Option<Load> {
    let s = p.site;
    let tiles = max_pick_tiles(s.rows, s.count, p.bm);
    let active = if p.bm == GRP_BM {
        let c = s.count.max(1) as f64;
        (c * (1.0 - (1.0 - 1.0 / c).powi(s.rows as i32)))
            .ceil()
            .max(1.0) as usize
    } else {
        s.count * s.rows.div_ceil(s.count.max(1)).div_ceil(p.bm)
    };
    let groups = (s.n / BLOCK) * tiles;
    let out = s.rows * s.n;
    let x_bytes = if p.turned_at.is_some() {
        2 * tiles * p.bm * s.k
    } else {
        4 * (s.rows / s.repeat) * s.k
    };
    let mut reads = vec![
        s.form.bytes(active * s.n * s.k) as f64,
        x_bytes as f64,
        (4 * (1 + 3 * tiles + s.rows)) as f64,
    ];
    if s.turned {
        if p.turned_at.is_none() {
            reads.push((4 * active * s.k) as f64);
        }
        reads.push((4 * active * s.n) as f64);
    }
    match s.post {
        1 => reads.push((4 * s.n) as f64),
        2 => reads.push((4 * out) as f64),
        _ => {}
    }
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK) as f64,
        reads,
        written: (4 * out) as f64,
        flight: if p.bm == GRP_BM { 512.0 } else { 1024.0 },
        group_bytes: picked_pf_smem(p) as f64,
        ..Load::default()
    };
    // Last tile rounds rows to 8 (16 for pf64).
    let step = match (picked_pf_fast(p), p.bm) {
        (true, 64) => 16,
        (true, _) => 8,
        (false, bm) => bm,
    };
    let flops = crate::trellis_tensor::mma_flops(&s, p.bm, step, &load);
    match (p.bm == GRP_BM, picked_pf_fast(p)) {
        (true, _) => {}
        (false, true) => load.trip.bf16_flops = flops,
        (false, false) => load.trip.tile_flops = flops,
    }
    Some(load)
}

fn picked_pf_launches(p: &PickedTrellisPfMetal, step: &Step) -> Vec<Launch> {
    let tiles = max_pick_tiles(p.site.rows, p.site.count, p.bm);
    let nblk = p.site.n / BLOCK;
    let (across, down) = if p.bm == GRP_BM || p.bm == 64 {
        (tiles, nblk)
    } else {
        (nblk, tiles)
    };
    let shape = Shape::Grid {
        across,
        down,
        threads: THREADS,
    };
    let mut args = p.site.args(step, p.bits, p.book);
    if let Some(at) = p.turned_at {
        args.push(step.read(at));
    }
    vec![Launch { args, shape }]
}

/// Matches rotated or plain picked trellis matmuls of either kind.
fn propose_picked(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    if site.any_bf16() || !matches!(site.post, 0 | 1 | 2 | 5) {
        return None;
    }
    let name = site.form.name();
    let mixed = parse_mix_form(name).map(|book| (0, book));
    let (bits, book) = metal_form(name).or(mixed)?;
    let tune = PickedTune::at(&tree.knobs, tessera_lower::plan_target(tree, site.rows));
    if site.count <= MAX_GROUP_EXPERTS && site.rows >= tune.group_min_rows() {
        let pf_min = tune.pf_min_rows();
        let pf_density = tune.pf_density();
        let bm32_per = tune.pf_bm32_per_expert();
        let bm64_per = tune.pf_bm64_per_expert();
        let prefill = site.rows >= pf_min && site.rows >= site.count.saturating_mul(pf_density);
        let fast_pf = prefill && fast_book(book) && site.turned;
        let bm = if !prefill {
            GRP_BM
        } else if fast_pf && site.rows > site.count.saturating_mul(bm64_per) {
            64
        } else if site.rows > site.count.saturating_mul(bm32_per) {
            32
        } else {
            16
        };
        let tiles = max_pick_tiles(site.rows, site.count, bm);
        let meta_len = 1 + 3 * tiles + site.rows;
        let group = MetalPickGroup {
            rows: site.rows,
            count: site.count,
            first: site.first,
            bm,
        };
        let mut grouped_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        let node_reads = grouped_reads.clone();
        grouped_reads[2] = Read::Draft(0);
        let mut drafts = vec![Draft::new(group, [Read::Node(reads[2])], meta_len)];
        let turned_at = fast_pf.then(|| {
            drafts.push(pick_turn_draft(site, &node_reads, bm));
            grouped_reads.push(Read::Draft(1));
            grouped_reads.len() - 1
        });
        let grouped = PickedTrellisPfMetal {
            site,
            bits,
            book,
            bm,
            turned_at,
        };
        drafts.push(Draft::new(grouped, grouped_reads, site.rows * site.n));
        if fast_pf {
            drafts.extend(tensor_way(site, &node_reads, (bits, book)));
        }
        return Some(drafts);
    }
    if site.turned && fast_book(book) {
        let cfg = SplitConfig {
            splits: tune.dec_splits(),
            goal: tune.dec_split_goal(),
            min_k: tune.dec_split_min_k(),
            cap: tune.dec_split_cap(),
        };
        let splits = split_k_picked(cfg, site.rows, site.n, site.k);
        if splits > 1 {
            return Some(split_way(site, &reads, (bits, book), splits));
        }
    }
    let kernel = PickedTrellisMetal { site, bits, book };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

tessera_lower::rule!("picked_trellis_metal", propose_picked, lacks = LACKS);
