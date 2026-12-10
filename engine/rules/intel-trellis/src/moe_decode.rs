//! Picked EXLR8 trellis MoE decode.

use tessera_graph::{Op, Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

use crate::prefill::{PickedPlan, WT_MAX_K2, picked_drafts};
use crate::tune::PickedPrefillTune;
use crate::{BLOCK, DOWN_ENTRY, FC1_ENTRY, INTEL_LACKS, THREADS, down_meta, fc1_meta, parse_book};
use tessera_mem::trellis::parse_mix_half;

/// Half-width and book of a picked form, mix or plain.
fn chain_book(form: &str) -> Option<(u32, u32, bool)> {
    if let Some((k2, book)) = parse_book(form) {
        return Some((k2, book, false));
    }
    let book = parse_mix_half(form)?;
    Some((WT_MAX_K2, book, true))
}

/// `x` is stored as bf16.
pub(crate) const X_BF16: u32 = 1 << 0;
/// `up` saturates through a tanh softcap.
pub(crate) const UP_CAP: u32 = 1 << 1;
/// `up` output is stored as bf16.
pub(crate) const UP_BF16: u32 = 1 << 2;
/// `gate` saturates through a tanh softcap.
pub(crate) const GATE_CAP: u32 = 1 << 3;
/// The SwiGLU product is stored as bf16.
pub(crate) const INNER_BF16: u32 = 1 << 4;
/// `up` saturates through a clamp.
pub(crate) const UP_CLAMP: u32 = 1 << 5;
/// `gate` saturates through a clamp.
pub(crate) const GATE_CLAMP: u32 = 1 << 6;
/// The down projection output is stored as bf16.
pub(crate) const DOWN_BF16: u32 = 1 << 0;
/// The Mix weights are stored as bf16.
pub(crate) const WEIGHT_BF16: u32 = 1 << 1;
/// The Mix output is stored as bf16.
pub(crate) const OUT_BF16: u32 = 1 << 2;

/// Flags read by the gate and up kernel.
pub(crate) fn fc1_flags(
    x_bf16: bool,
    mid_bf16: bool,
    up_post: u32,
    up_bf16: bool,
    gate_post: u32,
) -> u32 {
    let mut flags = 0;
    if x_bf16 {
        flags |= X_BF16;
    }
    if mid_bf16 {
        flags |= INNER_BF16;
    }
    if up_bf16 {
        flags |= UP_BF16;
    }
    flags
        | match up_post {
            3 => UP_CAP,
            6 => UP_CLAMP,
            _ => 0,
        }
        | match gate_post {
            4 => GATE_CAP,
            7 => GATE_CLAMP,
            _ => 0,
        }
}

/// Flags read by the down kernel.
pub(crate) fn down_flags(y_bf16: bool, w_bf16: bool, out_bf16: bool) -> u32 {
    let mut flags = 0;
    if y_bf16 {
        flags |= DOWN_BF16;
    }
    if w_bf16 {
        flags |= WEIGHT_BF16;
    }
    if out_bf16 {
        flags |= OUT_BF16;
    }
    flags
}

/// A picked chain: gate, up, then down.
struct Chain {
    x: T,
    ids: T,
    w: T,
    rows: usize,
    k_top: usize,
    out_dim: usize,
    total_rows: usize,
    down: Coded,
    down_reads: Vec<T>,
    dk2: u32,
    dbook: u32,
    dbits: u32,
    gate: Coded,
    gate_reads: Vec<T>,
    gk2: u32,
    gbook: u32,
    gbits: u32,
    gate_cap: f32,
    up: Coded,
    up_reads: Vec<T>,
    uk2: u32,
    ubook: u32,
    ubits: u32,
    up_cap: f32,
}

/// Routing fields a chain shares across its projections.
#[derive(PartialEq, Eq)]
struct Site {
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    first: usize,
    repeat: usize,
}

fn site(k: &Coded) -> Site {
    Site {
        rows: k.rows,
        n: k.n,
        k: k.k,
        count: k.count,
        first: k.first,
        repeat: k.repeat,
    }
}

/// The Mix at `at` and its picked down projection.
fn mix_dims(tree: &Tree, at: T) -> Option<(T, T, usize, usize, usize)> {
    let Term::Op(Op::Mix(axis)) = tree.node(at).term else {
        return None;
    };
    let &[down, w] = tree.node(at).args.as_slice() else {
        return None;
    };
    let ax = axis as usize;
    let shape = &tree.node(down).shape;
    if shape.len() != ax + 2 {
        return None;
    }
    let k_top = shape[ax];
    let rows = shape[..ax].iter().product::<usize>();
    Some((down, w, k_top, rows, shape[ax + 1]))
}

fn named(tree: &Tree, t: T) -> Option<bool> {
    match tree.node(t).form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// The chain under the Mix at `at`.
fn chain_at(tree: &Tree, at: T) -> Option<Chain> {
    let (down_at, w, k_top, rows, out_dim) = mix_dims(tree, at)?;
    let total_rows = rows * k_top;
    if tree.root(down_at)
        || k_top < 2
        || tree.elements(w) != total_rows
        || tree.elements(at) != rows * out_dim
        || named(tree, at).is_none()
        || named(tree, w).is_none()
    {
        return None;
    }
    let (down, down_reads) = Coded::find_capped(tree, down_at, BLOCK)?;
    let down_ok = down.turned
        && down.post == 0
        && site(&down)
            == Site {
                rows: total_rows,
                n: out_dim,
                k: down.k,
                count: down.count,
                first: down.first,
                repeat: 1,
            };
    if !down_ok {
        return None;
    }
    let (gate, gate_reads) = Coded::find_capped(tree, down_reads[0], BLOCK)?;
    let gate_ok = gate.turned
        && matches!(gate.post, 2 | 4 | 7)
        && site(&gate)
            == Site {
                rows: total_rows,
                n: down.k,
                k: gate.k,
                count: down.count,
                first: down.first,
                repeat: gate.repeat,
            }
        && gate_reads[2] == down_reads[2];
    if !gate_ok {
        return None;
    }
    let (up, up_reads) = Coded::find_capped(tree, *gate_reads.get(5)?, BLOCK)?;
    let up_ok = up.turned
        && matches!(up.post, 0 | 3 | 6)
        && site(&up)
            == Site {
                rows: total_rows,
                n: gate.n,
                k: gate.k,
                count: gate.count,
                first: gate.first,
                repeat: gate.repeat,
            }
        && up_reads[0] == gate_reads[0]
        && up_reads[2] == gate_reads[2];
    if !up_ok || matches!(tree.node(gate_reads[0]).term, Term::Stage(Stage::Mul)) {
        return None;
    }
    let (dk2, dbook, dmix) = chain_book(down.form.name())?;
    let (gk2, gbook, gmix) = chain_book(gate.form.name())?;
    let (uk2, ubook, umix) = chain_book(up.form.name())?;
    Some(Chain {
        x: gate_reads[0],
        ids: down_reads[2],
        w,
        rows,
        k_top,
        out_dim,
        total_rows,
        down,
        down_reads,
        dk2,
        dbook,
        dbits: if dmix { 0 } else { dk2 },
        gate,
        gate_reads,
        gk2,
        gbook,
        gbits: if gmix { 0 } else { gk2 },
        gate_cap: gate.cap,
        up,
        up_reads,
        uk2,
        ubook,
        ubits: if umix { 0 } else { uk2 },
        up_cap: up.cap,
    })
}

/// Gate, up and the SwiGLU product, one column per work-item.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    work = 2 * self.total_rows * self.hidden * self.ffn,
    sizes = [self.total_rows, self.hidden, self.ffn],
    guess = 1.0e-12,
    // One row per slot.
    name = FC1_ENTRY,
    emits = tessera_device::f32_only,
    accepts = fc1_accepts,
    needs = fc1_needs(self),
    order = Order::PerConfig,
    source = fc1_source(self),
    launches = fc1_launches,
    shape = fc1_shape(self),
    load = fc1_load,
    load_key = load_key((self.total_rows, self.hidden, self.ffn, self.count, self.repeat, self.flags, self.gate_form.name(), self.up_form.name())),
)]
struct DecFc1 {
    total_rows: usize,
    hidden: usize,
    ffn: usize,
    count: usize,
    first: usize,
    repeat: usize,
    scale_firsts: [usize; 5],
    gk2: u32,
    gbook: u32,
    uk2: u32,
    ubook: u32,
    flags: u32,
    up_cap: f32,
    gate_cap: f32,
    gate_form: &'static dyn Stored,
    up_form: &'static dyn Stored,
}

fn tile_shape(cols: usize, rows: usize) -> Shape {
    Shape::grid((cols / BLOCK, rows), THREADS)
}

fn decode_needs() -> Needs {
    Needs {
        group_bytes: 2 * BLOCK * 4,
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn fc1_shape(k: &DecFc1) -> Shape {
    tile_shape(k.ffn, k.total_rows)
}

fn fc1_source(k: &DecFc1) -> Source {
    Source::only(
        Backend::Intel,
        fc1_meta(k.gk2, k.gbook, k.uk2, k.ubook),
        FC1_ENTRY,
    )
}

fn fc1_needs(_: &DecFc1) -> Needs {
    let mut needs = decode_needs();
    needs.group_bytes = 3 * BLOCK * 4;
    needs
}

fn fc1_accepts(k: &DecFc1, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts((k.flags & X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == k.gate_form.name(),
        5 => form.name() == k.up_form.name(),
        3 | 4 | 6 | 7 | 8 => form.name() == "f32",
        _ => false,
    }
}

fn fc1_launches(k: &DecFc1, step: &Step) -> Vec<Launch> {
    let sc = |i: usize, w: usize| Arg::at(step.reads[i], k.scale_firsts[i] * w);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            sc(3, k.hidden),
            sc(4, k.ffn),
            step.read(5),
            sc(6, k.hidden),
            sc(7, k.ffn),
            sc(8, k.ffn),
            step.out(),
            Arg::count(k.hidden),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.first),
            Arg::count(k.repeat),
            Arg::value(&k.flags),
            Arg::value(&k.up_cap),
            Arg::value(&k.gate_cap),
        ],
        shape: fc1_shape(k),
    }]
}

fn fc1_load(k: &DecFc1, _: usize) -> Option<Load> {
    let rows = k.total_rows / k.repeat;
    let xe = if (k.flags & X_BF16) != 0 { 2 } else { 4 };
    Some(Load {
        threads: (k.ffn / BLOCK) * k.total_rows * THREADS,
        group: THREADS,
        trips: (k.hidden / BLOCK) as f64,
        reads: vec![
            k.gate_form.bytes(k.total_rows * k.hidden * k.ffn) as f64,
            k.up_form.bytes(k.total_rows * k.hidden * k.ffn) as f64,
            (xe * rows * k.hidden) as f64,
            (4 * k.total_rows) as f64,
            (4 * k.total_rows * k.hidden) as f64,
            (8 * k.total_rows * k.ffn) as f64,
        ],
        written: (4 * k.total_rows * k.ffn) as f64,
        flight: 8.0,
        group_bytes: (3 * BLOCK * 4) as f64,
        ..Load::default()
    })
}

/// Down projection, rotations and the Mix sum over slots.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    guess = 1.0e-12,
    // One token per column block.
    work = self.total_rows * self.out_dim * self.ffn,
    sizes = [self.rows, self.out_dim, self.ffn],
    name = DOWN_ENTRY,
    needs = down_needs(self),
    accepts = down_accepts,
    emits = down_emits,
    order = Order::PerConfig,
    source = down_source(self),
    launches = down_launches,
    shape = down_shape(self),
    load = down_load,
    load_key = load_key((self.rows, self.total_rows, self.out_dim, self.ffn, self.k_top, self.flags, self.form.name())),
)]
struct DecDown {
    rows: usize,
    total_rows: usize,
    out_dim: usize,
    ffn: usize,
    count: usize,
    first: usize,
    sv_first: usize,
    k_top: usize,
    dk2: u32,
    dbook: u32,
    flags: u32,
    form: &'static dyn Stored,
}

fn down_shape(k: &DecDown) -> Shape {
    tile_shape(k.out_dim, k.rows)
}

fn down_source(k: &DecDown) -> Source {
    Source::only(Backend::Intel, down_meta(k.dk2, k.dbook), DOWN_ENTRY)
}

fn down_needs(_: &DecDown) -> Needs {
    decode_needs()
}

fn down_accepts(k: &DecDown, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 3 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.form.name(),
        4 => x_accepts((k.flags & WEIGHT_BF16) != 0, form),
        _ => false,
    }
}

fn down_emits(k: &DecDown, form: &dyn Stored) -> bool {
    form.name()
        == if (k.flags & OUT_BF16) != 0 {
            "bf16"
        } else {
            "f32"
        }
}

fn down_launches(k: &DecDown, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.sv_first * k.out_dim),
            step.read(4),
            step.out(),
            Arg::count(k.out_dim),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.first),
            Arg::count(k.k_top),
            Arg::value(&k.flags),
        ],
        shape: down_shape(k),
    }]
}

fn down_load(k: &DecDown, _: usize) -> Option<Load> {
    Some(Load {
        threads: (k.out_dim / BLOCK) * k.rows * THREADS,
        group: THREADS,
        trips: (k.ffn / BLOCK) as f64,
        reads: vec![
            (4 * k.total_rows * k.ffn) as f64,
            k.form.bytes(k.total_rows * k.ffn * k.out_dim) as f64,
            (4 * k.total_rows * k.out_dim) as f64,
            (4 * k.total_rows) as f64,
        ],
        written: ((if (k.flags & OUT_BF16) != 0 { 2 } else { 4 }) * k.rows * k.out_dim) as f64,
        flight: 8.0,
        group_bytes: (2 * BLOCK * 4) as f64,
        ..Load::default()
    })
}

fn propose_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let c = chain_at(tree, at)?;
    if c.rows >= PickedPrefillTune::of(&tree.knobs).pre_min_rows() {
        return None;
    }
    let fc1 = DecFc1 {
        total_rows: c.total_rows,
        hidden: c.gate.k,
        ffn: c.gate.n,
        count: c.down.count,
        first: c.down.first,
        repeat: c.gate.repeat,
        scale_firsts: [
            c.gate.su_first,
            c.gate.sv_first,
            c.up.su_first,
            c.up.sv_first,
            c.down.su_first,
        ],
        gk2: c.gk2,
        gbook: c.gbook,
        uk2: c.uk2,
        ubook: c.ubook,
        flags: fc1_flags(
            c.gate.x_bf16,
            c.down.x_bf16,
            c.up.post,
            c.gate.o_bf16,
            c.gate.post,
        ),
        up_cap: c.up.cap,
        gate_cap: c.gate.cap,
        gate_form: c.gate.form,
        up_form: c.up.form,
    };
    let down = DecDown {
        rows: c.rows,
        total_rows: c.total_rows,
        out_dim: c.out_dim,
        ffn: c.down.k,
        count: c.down.count,
        first: c.down.first,
        sv_first: c.down.sv_first,
        k_top: c.k_top,
        dk2: c.dk2,
        dbook: c.dbook,
        flags: down_flags(c.down.y_bf16, named(tree, c.w)?, named(tree, at)?),
        form: c.down.form,
    };
    let fc1_reads = vec![
        Read::Node(c.x),
        Read::Node(c.ids),
        Read::Node(c.gate_reads[1]),
        Read::Node(c.gate_reads[3]),
        Read::Node(c.gate_reads[4]),
        Read::Node(c.up_reads[1]),
        Read::Node(c.up_reads[3]),
        Read::Node(c.up_reads[4]),
        Read::Node(c.down_reads[3]),
    ];
    let down_reads = vec![
        Read::Draft(0),
        Read::Node(c.ids),
        Read::Node(c.down_reads[1]),
        Read::Node(c.down_reads[4]),
        Read::Node(c.w),
    ];
    let mid = c.total_rows * c.gate.n;
    let out = c.rows * c.out_dim;
    Some(vec![
        Draft::new(fc1, fc1_reads, mid),
        Draft::new(down, down_reads, out),
    ])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_trellis_decode", propose_decode);

/// Prefill chain: two-slot prep, DPAS up and gate, rotated down.
fn propose_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tune = PickedPrefillTune::of(&tree.knobs);
    let c = chain_at(tree, at)?;
    if c.rows < tune.pre_min_rows().max(128) {
        return None;
    }
    if !matches!(c.gate.post, 2 | 4 | 7) || !matches!(c.up.post, 0 | 3 | 6) {
        return None;
    }
    let hidden = c.gate.k;
    let plan = PickedPlan {
        total_rows: c.total_rows,
        rows: c.rows,
        hidden,
        ffn: c.gate.n,
        out_dim: c.out_dim,
        count: c.down.count,
        first: c.down.first,
        repeat: c.gate.repeat,
        su_firsts: [c.up.su_first, c.gate.su_first, c.down.su_first],
        sv_firsts: [c.up.sv_first, c.gate.sv_first, c.down.sv_first],
        k_top: c.k_top,
        x_bf16: c.gate.x_bf16,
        out_bf16: named(tree, at)?,
        w_bf16: named(tree, c.w)?,
        gk2: c.gk2,
        gbook: c.gbook,
        gbits: c.gbits,
        gate_cap: c.gate_cap,
        uk2: c.uk2,
        ubook: c.ubook,
        ubits: c.ubits,
        up_cap: c.up_cap,
        gate_post: c.gate.post,
        up_post: c.up.post,
        dk2: c.dk2,
        dbook: c.dbook,
        dbits: c.dbits,
        gate_form: c.gate.form,
        up_form: c.up.form,
        down_form: c.down.form,
        y_form: tree.node(at).form,
        w_form: tree.node(c.w).form,
        reads: vec![
            c.ids,
            c.x,
            c.up_reads[3],
            c.gate_reads[3],
            c.up_reads[1],
            c.up_reads[4],
            c.gate_reads[1],
            c.gate_reads[4],
            c.down_reads[3],
            c.down_reads[1],
            c.down_reads[4],
            c.w,
        ],
    };
    Some(picked_drafts(&plan))
}

tessera_device::device_rule!(INTEL_LACKS, "intel_picked_trellis_prefill", propose_prefill);
