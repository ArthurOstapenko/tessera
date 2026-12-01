//! Fused ROCm BF16 lm_head, softcap and argmax rule.

use crate::argmax::PORT;
use tessera_device::{Backend, needs, rocm_rule};
use tessera_graph::{Act, DimExpr, Op, Stage, View};
use tessera_kernels::argmax::u32_out;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Knobs, Launch, Load, Read, Shape, Source, Step, T, Term, Tree,
    load_key, sites,
};

const PART_THREADS: usize = 128;
const PART_COLS: usize = 64;
const PART_SMEM: usize = 256;
const FIN_THREADS: usize = 256;
const FIN_SMEM: usize = 64;
/// Rows a part block holds, as `LM_ROWS` in the kernel.
const MAX_ROWS: usize = 8;
const MIN_WIDTH: usize = 8192;

/// The argmax file text for `entry`, with its defines.
fn source(entry: &'static str) -> Source {
    PORT.source(PORT.tune(&Knobs::default(), &Target::NONE), entry)
}

/// Stage 1: fused BF16 matmul, softcap and per-chunk argmax.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_lmhead_part",
    sizes = [self.rows, self.width, self.k, self.parts],
    work = self.rows * self.width * self.k,
    guess = GUESS * 0.1,
    needs = needs(Backend::Rocm, PART_SMEM, PART_THREADS),
    accepts = accepts_part,
    emits = u32_out,
    source = source("rocm_lmhead_part"),
    launches = part_launches,
    load = part_load,
    load_key = load_key((self.rows, self.width, self.k, self.x_bf16, self.cap_bits)),
)]
struct LmheadPart {
    rows: usize,
    width: usize,
    k: usize,
    parts: usize,
    x_bf16: bool,
    cap_bits: u32,
}

fn accepts_part(k: &LmheadPart, input: usize, form: &dyn Stored) -> bool {
    let want = match (input, k.x_bf16) {
        (0, false) => F32_FORM.name(),
        (0, true) | (1, _) => BF16_FORM.name(),
        _ => return false,
    };
    form.name() == want
}

fn part_launches(k: &LmheadPart, s: &Step) -> Vec<Launch> {
    let cap = f32::from_bits(k.cap_bits);
    let args = vec![
        s.read(0),
        s.read(1),
        s.out(),
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::count(k.k),
        Arg::count(k.parts),
        Arg::count(usize::from(k.x_bf16)),
        Arg::value(&cap),
    ];
    let shape = Shape::Grid {
        across: k.parts,
        down: 1,
        threads: PART_THREADS,
    };
    vec![Launch { args, shape }]
}

fn part_load(k: &LmheadPart, _: usize) -> Option<Load> {
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    Some(Load {
        threads: k.parts * PART_THREADS,
        group: PART_THREADS,
        trips: (k.k / 8).div_ceil(32) as f64 * (PART_COLS / 4) as f64,
        reads: vec![(k.rows * k.k * x_elem) as f64, (k.width * k.k * 2) as f64],
        written: (k.rows * k.parts * 8) as f64,
        flight: PART_THREADS as f64,
        group_bytes: PART_SMEM as f64,
        ..Load::default()
    })
}

/// Stage 2: reduces chunk peaks to token IDs.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_lmhead_fin",
    sizes = [self.rows, self.width, self.parts],
    work = self.rows * self.parts,
    guess = GUESS * 0.1,
    needs = needs(Backend::Rocm, FIN_SMEM, FIN_THREADS),
    accepts = accepts_fin,
    emits = u32_out,
    source = source("rocm_lmhead_fin"),
    launches = fin_launches,
    load = fin_load,
    load_key = load_key((self.rows, self.parts)),
)]
struct LmheadFin {
    rows: usize,
    width: usize,
    parts: usize,
    first: usize,
    whole: usize,
}

fn accepts_fin(_: &LmheadFin, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == "u32"
}

fn fin_launches(k: &LmheadFin, s: &Step) -> Vec<Launch> {
    let counts = [k.rows, k.width, k.parts, k.first, k.whole];
    let shape = Shape::Grid {
        across: k.rows,
        down: 1,
        threads: FIN_THREADS,
    };
    vec![Launch::plain(s, &counts, shape)]
}

fn fin_load(k: &LmheadFin, _: usize) -> Option<Load> {
    Some(Load {
        threads: k.rows * FIN_THREADS,
        group: FIN_THREADS,
        trips: k.parts.div_ceil(FIN_THREADS) as f64,
        reads: vec![(k.rows * k.parts * 8) as f64],
        written: (k.rows * 4) as f64,
        flight: FIN_THREADS as f64,
        group_bytes: FIN_SMEM as f64,
        ..Load::default()
    })
}

/// The scale stage at `t` and its factor, when unshared.
fn scale_of(tree: &Tree, t: T) -> Option<(T, f32)> {
    if tree.root(t) {
        return None;
    }
    match tree.node(t).term {
        Term::Stage(Stage::Scale(s)) => Some((tree.node(t).args[0], s)),
        _ => None,
    }
}

/// Peels an optional `cap * tanh(x / cap)` softcap. Zero means none.
fn peel_softcap(tree: &Tree, t: T) -> (T, f32) {
    let Some((th, cap)) = scale_of(tree, t).filter(|&(_, c)| c > 0.0) else {
        return (t, 0.0);
    };
    if tree.root(th) || tree.node(th).term != Term::Stage(Stage::Act(Act::Tanh)) {
        return (t, 0.0);
    }
    match scale_of(tree, tree.node(th).args[0]) {
        Some((x, inv)) if (cap * inv - 1.0).abs() <= 1e-4 => (x, cap),
        _ => (t, 0.0),
    }
}

/// Peels an optional leading `[0..width]` slice on the last axis.
fn peel_slice(tree: &Tree, t: T, width: usize) -> T {
    if tree.root(t) {
        return t;
    }
    let node = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &node.term else {
        return t;
    };
    let last = node.shape.len().saturating_sub(1);
    if *axis as usize == last && *start == DimExpr::Const(0) && node.shape[last] == width {
        node.args[0]
    } else {
        t
    }
}

fn check_lmhead(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k: top_k,
        first,
        whole,
    } = tree.site(at)?;
    if top_k != 1 || rows == 0 || rows > MAX_ROWS || width < MIN_WIDTH {
        return None;
    }
    let (capped, cap) = peel_softcap(tree, x);
    let mat = peel_slice(tree, capped, width);
    if tree.root(mat) || tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x_in, w) = (tree.node(mat).args[0], tree.node(mat).args[1]);
    if !tree.leaf(w) || tree.node(w).form.name() != BF16_FORM.name() {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n < width || k == 0 || !k.is_multiple_of(8) || tree.elements(x_in) != rows * k {
        return None;
    }
    let x_bf16 = match tree.node(x_in).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let parts = width.div_ceil(PART_COLS);
    let part = LmheadPart {
        rows,
        width,
        k,
        parts,
        x_bf16,
        cap_bits: cap.to_bits(),
    };
    let fin = LmheadFin {
        rows,
        width,
        parts,
        first,
        whole,
    };
    Some(Ok(vec![
        Draft::new(part, [x_in, w], rows * parts * 2),
        Draft::new(fin, [Read::Draft(0)], rows),
    ]))
}

rocm_rule!("rocm_lmhead_argmax", check = check_lmhead);
