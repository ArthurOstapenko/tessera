//! A greedy bf16 head through its q8_0 twin, picked exactly.

use tessera_graph::{DimExpr, Op, PathSeg, TWIN, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, U32_FORM};
use tessera_lower::{
    Arg, Draft, GUESS, Home, Kernel, Launch, Load, Read, Shape, Step, T, Term, Tree, load_key,
    plan_target, sites,
};

/// q8_0 packer code error per scale: half step, f16 rounding.
pub(crate) const SLACK: f32 = 0.5625;
/// Code error where f16 rounds a small scale down.
pub(crate) const FLOOR: f32 = 1.0 / 262_144.0;
/// Relative error of a sum of at most `DEPTH` roundings.
pub(crate) const GAMMA: f32 = 1.0 / 4096.0;
/// The most roundings one sum may take under `GAMMA`.
pub(crate) const DEPTH: usize = 4095;
/// Bound per block scale: code error and both sums' error.
const PER_SCALE: f32 = SLACK + GAMMA * (256.0 + SLACK);
/// Smallest normal f32: one flushed step's most error.
const FLUSH: f32 = f32::MIN_POSITIVE;
/// Bound per unit of `|x|`: low scales, and flushed weights.
const PER_SUM: f32 = FLOOR * (1.0 + GAMMA) + FLUSH;
/// Bound per block scale: flushed activations under `|W|`.
const PER_BLOCK: f32 = FLUSH * 8192.0;

const LANES: usize = 32;
/// LM heads only, as `lmhead`: narrow GEMVs keep their kernels.
const MIN_WIDTH: usize = 8192;
/// Elements under one q8_0 scale.
const BLOCK: usize = 32;
/// Bytes of one q8_0 block: an f16 scale, then codes.
const BLOCK_BYTES: usize = 34;
/// Elements in eight blocks: 272 bytes, or 17 loads.
const SPAN: usize = 256;
const SPAN_BYTES: usize = SPAN / BLOCK * BLOCK_BYTES;
// The launches in order: block sums, bounds, then the pick.
const ABSUM: usize = 0;
const BOUND: usize = 1;
const PICK: usize = 2;

mod base {
    use super::*;

    tessera_lower::kernel_base! {
        abstract {
            // Kernel names: block sums, bounds, then the pick.
            names: [&'static str; 3],
            entries: [&'static str; 3],
        }
        concrete {
            // A group holds at most 1024 threads.
            warps: SCREEN_WARPS = 8, knob 1..=32;
            // 32 lanes bound eight blocks of each head row.
            head: SCREEN_HEAD = 4, knob 1..=4;
            // Most activation rows. Each lane keeps sums for each.
            rows: SCREEN_ROWS = 8, knob 1..=32;
            pick_warps: SCREEN_PICK_WARPS = 8, knob 1..=32;
        }
    }

    /// The site test, launch shapes and loads read each value.
    const fn required(_: &Port) -> &'static [&'static str] {
        &["warps", "head", "rows", "pick_warps"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::screened(tree, at, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "screen.cu",
    base = base,
    rule = "cuda_screened_head",
    names = ["cuda_screen_absum", "cuda_screen_bound", "cuda_screen_pick"],
    entries = ["tessera_screen_absum", "tessera_screen_bound", "tessera_screen_pick"],
}

/// One launch of the screened head.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.port.names[self.stage],
    sizes = self.dims(),
    work = self.work(),
    guess = GUESS * 0.1,
    needs = self.port.module.needs(self.group_bytes(), self.threads()),
    accepts = screen_accepts,
    emits = screen_emits,
    source = self.port.source(self.tune, self.port.entries[self.stage]),
    launches = screen_launches,
    load = screen_load,
    load_key = load_key((self.stage, self.rows, self.width, self.k, self.tune)),
)]
struct Screen {
    port: &'static base::Port,
    tune: base::Tune,
    stage: usize,
    rows: usize,
    width: usize,
    k: usize,
    first: usize,
    whole: usize,
}

impl Screen {
    fn threads(&self) -> usize {
        let warps = match self.stage {
            PICK => self.tune.pick_warps(),
            _ => self.tune.warps(),
        };
        warps * LANES
    }

    /// Head rows in one group.
    fn tile(&self) -> usize {
        self.tune.warps() * self.tune.head()
    }

    /// Staged spans, or each warp's best value and id.
    fn group_bytes(&self) -> usize {
        match self.stage {
            ABSUM => 0,
            BOUND => self.tile() * SPAN_BYTES,
            _ => self.tune.pick_warps() * 8 + 12,
        }
    }

    fn dims(&self) -> Vec<usize> {
        match self.stage {
            ABSUM => vec![self.rows, self.k],
            _ => vec![self.rows, self.width, self.k],
        }
    }

    fn work(&self) -> usize {
        match self.stage {
            ABSUM => self.rows * self.k,
            BOUND => self.rows * self.width * self.k,
            _ => self.rows * (self.width + self.k),
        }
    }
}

fn screen_accepts(k: &Screen, input: usize, form: &dyn Stored) -> bool {
    let want = match (k.stage, input) {
        (BOUND, 1) => "q8_0",
        (PICK, 1) => BF16_FORM.name(),
        _ => F32_FORM.name(),
    };
    form.name() == want
}

fn screen_emits(k: &Screen, form: &dyn Stored) -> bool {
    let want = if k.stage == PICK { U32_FORM } else { F32_FORM };
    form.name() == want.name()
}

fn screen_launches(k: &Screen, s: &Step) -> Vec<Launch> {
    let (rows, width, kk) = (k.rows, k.width, k.k);
    let (mut args, counts, across) = match k.stage {
        ABSUM => {
            let across = (rows * kk / BLOCK).div_ceil(k.threads());
            (vec![s.read(0), s.out()], vec![rows, kk], across)
        }
        BOUND => {
            let args = vec![s.read(0), s.read(1), s.read(2), s.out()];
            (args, vec![rows, width, kk], width.div_ceil(k.tile()))
        }
        _ => {
            let args = vec![s.read(0), s.read(1), s.read(2), s.out_at(1), s.out()];
            (args, vec![rows, width, kk, k.first, k.whole], rows)
        }
    };
    args.extend(counts.into_iter().map(Arg::count));
    if k.stage == BOUND {
        // Each step may flush: products, sums and the bound.
        let per_row = FLUSH * (2 * kk + 128) as f32;
        args.extend([PER_SCALE, PER_SUM, PER_BLOCK, per_row].map(|v| Arg::value(&v)));
    }
    let shape = Shape::Grid {
        across,
        down: 1,
        threads: k.threads(),
    };
    vec![Launch { args, shape }]
}

fn screen_load(k: &Screen, _: usize) -> Option<Load> {
    let (rows, width, kk) = (k.rows, k.width, k.k);
    let (blocks, threads) = (kk / BLOCK, k.threads());
    let (groups, trips, reads, written, flight) = match k.stage {
        ABSUM => {
            let groups = (rows * blocks).div_ceil(threads);
            (groups, BLOCK, vec![rows * kk * 4], rows * blocks * 4, 4)
        }
        BOUND => {
            let twin = width * blocks * BLOCK_BYTES;
            let reads = vec![rows * kk * 4, twin, rows * blocks * 4];
            let loads = (SPAN_BYTES / 16 * k.tune.head()).div_ceil(LANES);
            let groups = width.div_ceil(k.tile());
            (groups, blocks, reads, rows * width * 8, 16 * loads)
        }
        _ => {
            // About one exact head row per activation row.
            let reads = vec![rows * kk * 4, rows * kk * 2, rows * width * 8];
            let trips = (2 * width).div_ceil(threads) + kk / SPAN;
            (rows, trips, reads, rows * 4, 8)
        }
    };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: trips as f64,
        reads: reads.into_iter().map(|b| b as f64).collect(),
        written: written as f64,
        flight: flight as f64,
        group_bytes: k.group_bytes() as f64,
        ..Load::default()
    })
}

/// `t` past an unshared leading slice, if one is there.
fn unsliced(tree: &Tree, t: T) -> T {
    let node = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &node.term else {
        return t;
    };
    let last = node.shape.len().saturating_sub(1) as u32;
    if *axis == last && *start == DimExpr::Const(0) && !tree.root(t) {
        node.args[0]
    } else {
        t
    }
}

/// The q8_0 twin of `w`, shaped and split alike.
fn twin_of(tree: &Tree, w: T) -> Option<T> {
    let Term::Leaf(Home::Weight(head)) = tree.node(w).term else {
        return None;
    };
    let weights = &tree.g.weights;
    let mut path = weights[head as usize].path.clone();
    path.push(PathSeg::Field(TWIN.into()));
    for t in (0..tree.len() as u32).map(T) {
        let node = tree.node(t);
        let Term::Leaf(Home::Weight(at)) = node.term else {
            continue;
        };
        let alike = node.shape == tree.node(w).shape && tree.share(t) == tree.share(w);
        if alike && node.form.name() == "q8_0" && weights[at as usize].path == path {
            return Some(t);
        }
    }
    None
}

/// The screened greedy head at `at`, given a twin.
fn screened(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let top: sites::Top = tree.site(at)?;
    let tune = port.tune(&tree.knobs, &plan_target(tree, top.rows));
    let plain = |t: T| tree.node(t).form.name() == F32_FORM.name();
    let fits = (1..=tune.rows()).contains(&top.rows) && top.width >= MIN_WIDTH;
    if top.k != 1 || !fits || !plain(top.x) {
        return None;
    }
    let mat = unsliced(tree, top.x);
    let node = tree.node(mat);
    if tree.root(mat) || node.term != Term::Op(Op::Matmul) || !plain(mat) {
        return None;
    }
    let [x_in, w] = node.args[..] else {
        return None;
    };
    let head = tree.node(w);
    let [n, k] = head.shape[..] else {
        return None;
    };
    if !tree.leaf(w) || head.form.name() != BF16_FORM.name() || n < top.width {
        return None;
    }
    // A sum: a chain over blocks, then a five-step butterfly.
    let depth = k / BLOCK + LANES.ilog2() as usize;
    let spans = k > 0 && k.is_multiple_of(SPAN) && depth <= DEPTH;
    if !spans || !plain(x_in) || tree.elements(x_in) != top.rows * k {
        return None;
    }
    let twin = twin_of(tree, w)?;
    let (rows, width) = (top.rows, top.width);
    let stage = |stage| Screen {
        port,
        tune,
        stage,
        rows,
        width,
        k,
        first: top.first,
        whole: top.whole,
    };
    let bound = [Read::Node(x_in), Read::Node(twin), Read::Draft(0)];
    let pick = [Read::Node(x_in), Read::Node(w), Read::Draft(1)];
    Some(vec![
        Draft::new(stage(ABSUM), [x_in], rows * k / BLOCK),
        Draft::new(stage(BOUND), bound, rows * width * 2),
        Draft::new(stage(PICK), pick, rows).scratch(rows * width),
    ])
}
