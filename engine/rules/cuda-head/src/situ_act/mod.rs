//! Fused CUDA elementwise SiTU activation rule.

use tessera_device::cuda_rule;
use tessera_graph::{Act, Order, Stage};
use tessera_linear::io::cuda_needs;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const SRC: &str = include_str!("kernel.cu");
const ACT_THREADS: usize = 256;
const ALL_BF16: u32 = 1 | 2 | 256;

tessera_device::device_module!(act_module, act_module_with = Cuda("situ_act.kernel", SRC));

tessera_lower::knob_table! {
    kernel "situ_act_cuda" as ActTune;
    enable = 1, knob 0..=1;
    fast_tanh = 0, knob 0..=1;
    fast_tanh = 1, rows 1..=256;
    fast_tanh = 1, chip "sm_120";
}

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn elem_bytes(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "situ_act_cuda",
    sizes = [self.rows, self.cols, self.io_flags as usize],
    work = self.len(),
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = Needs { group_threads: ACT_THREADS, ..cuda_needs(0) },
    accepts = act_accepts,
    emits = form_bf16(form) == Some((self.io_flags & 2) != 0),
    source = act_source(self),
    launches = act_launches,
    shape = Shape::grid((self.len().div_ceil(self.block_elems()), 1), ACT_THREADS),
    load = act_load,
    load_key = load_key((
        self.rows,
        self.cols,
        self.io_flags,
        self.g_inv.to_bits(),
        self.g_half.to_bits(),
        self.u_inv.to_bits(),
        self.u_cap.to_bits(),
        self.fast_tanh,
    )),
    row_slice = (rows, 1, 1, 3, 0, 0),
    pdl,
)]
struct SituActCuda {
    rows: usize,
    cols: usize,
    /// Bits: 0=gate, 1=y, 4=half, 5=split, 6=cap, 8=up bf16.
    io_flags: u32,
    g_inv: f32,
    g_half: f32,
    u_inv: f32,
    u_cap: f32,
    fast_tanh: bool,
}

impl SituActCuda {
    fn len(self) -> usize {
        self.rows * self.cols
    }

    fn all_bf16(self) -> bool {
        (self.io_flags & ALL_BF16) == ALL_BF16
    }

    fn block_elems(self) -> usize {
        ACT_THREADS * if self.all_bf16() { 8 } else { 4 }
    }
}

fn act_accepts(k: &SituActCuda, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some((k.io_flags & 1) != 0),
        1 => form_bf16(form) == Some((k.io_flags & 256) != 0),
        _ => false,
    }
}

fn act_source(k: &SituActCuda) -> Source {
    let entry = if k.all_bf16() {
        "situ_act_bf16"
    } else {
        "situ_act_gen"
    };
    let fast_tanh = k.fast_tanh && k.all_bf16();
    act_module_with(entry, [("SITU_FAST_TANH", usize::from(fast_tanh))])
}

fn act_load(k: &SituActCuda, _: usize) -> Option<Load> {
    let len = k.len();
    let gb = elem_bytes((k.io_flags & 1) != 0) * len;
    let ub = elem_bytes((k.io_flags & 256) != 0) * len;
    let yb = elem_bytes((k.io_flags & 2) != 0) * len;
    let per = if k.all_bf16() { 8.0 } else { 4.0 };
    let tanhs = if k.u_cap > 0.0 { 3.0 } else { 2.0 };
    Some(Load {
        threads: len.div_ceil(k.block_elems()) * ACT_THREADS,
        group: ACT_THREADS,
        trips: 1.0,
        trip: Ops {
            float: per * (6.0 + 4.0 * tanhs),
            loads: 2.0,
            width: if k.all_bf16() { 16.0 } else { 8.0 },
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![gb as f64, ub as f64],
        written: yb as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn act_launches(k: &SituActCuda, step: &Step) -> Vec<Launch> {
    vec![Launch {
        shape: Shape::grid((k.len().div_ceil(k.block_elems()), 1), ACT_THREADS),
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.len()),
            Arg::value(&k.g_inv),
            Arg::value(&k.g_half),
            Arg::value(&k.u_inv),
            Arg::value(&k.u_cap),
            Arg::value(&k.io_flags),
        ],
    }]
}

fn paired(inv: f32, out: f32, want: f32) -> bool {
    out > 0.0 && out.is_finite() && inv.is_finite() && (inv * out - want).abs() <= 1e-5
}

/// Matches `scale(out) <- tanh <- scale(inv) <- src`.
fn match_cap(tree: &Tree, at: T, want: f32) -> Option<(T, f32, f32)> {
    let Term::Stage(Stage::Scale(out)) = tree.node(at).term else {
        return None;
    };
    let &[inv_t] = tree.inner(tree.node(at).args[0], &Term::Stage(Stage::Act(Act::Tanh)))? else {
        return None;
    };
    if tree.root(inv_t) {
        return None;
    }
    let Term::Stage(Stage::Scale(inv)) = tree.node(inv_t).term else {
        return None;
    };
    paired(inv, out, want).then(|| (tree.node(inv_t).args[0], inv, out))
}

struct GateAct {
    gate: T,
    g_inv: f32,
    g_half: f32,
    split: bool,
    half_bf16: bool,
}

fn match_half(tree: &Tree, half: T) -> Option<(T, f32, f32, bool)> {
    let Term::Stage(Stage::Scale(s)) = tree.node(half).term else {
        return None;
    };
    let prev = tree.node(half).args[0];
    if (s - 0.5).abs() <= 1e-6
        && !tree.root(prev)
        && let Some((gate, inv, full)) = match_cap(tree, prev, 1.0)
    {
        return Some((gate, inv, full, true));
    }
    let (gate, inv, out) = match_cap(tree, half, 0.5)?;
    Some((gate, inv, out, false))
}

fn match_gate(tree: &Tree, at: T) -> Option<GateAct> {
    let &[a, b] = tree.inner(at, &Term::Stage(Stage::Add))? else {
        return None;
    };
    let mul = Term::Stage(Stage::Mul);
    let tanh = Term::Stage(Stage::Act(Act::Tanh));
    for (half, swung) in [(a, b), (b, a)] {
        if !tree.joins_square(half) {
            continue;
        }
        let Some(&[m0, m1]) = tree.inner(swung, &mul) else {
            continue;
        };
        for (h_arg, t_arg) in [(m0, m1), (m1, m0)] {
            if h_arg != half {
                continue;
            }
            let Some(&[half_in]) = tree.inner(t_arg, &tanh) else {
                continue;
            };
            if tree.root(half_in) {
                continue;
            }
            let Term::Stage(Stage::Scale(s)) = tree.node(half_in).term else {
                continue;
            };
            if (s - 0.5).abs() > 1e-6 {
                continue;
            }
            let gate = tree.node(half_in).args[0];
            let Some((g2, g_inv, g_half, split)) = match_half(tree, half) else {
                continue;
            };
            if g2 != gate {
                continue;
            }
            let half_bf16 = form_bf16(tree.node(half).form)?;
            return Some(GateAct {
                gate,
                g_inv,
                g_half,
                split,
                half_bf16,
            });
        }
    }
    None
}

fn match_up(tree: &Tree, at: T) -> Option<(T, f32, f32, bool)> {
    if !tree.root(at)
        && let Some((up, u_inv, u_cap)) = match_cap(tree, at, 1.0)
    {
        let cap_bf16 = form_bf16(tree.node(at).form)?;
        return Some((up, u_inv, u_cap, cap_bf16));
    }
    Some((at, 0.0, 0.0, false))
}

fn propose_act(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    let y_bf16 = form_bf16(writable(node.form))?;
    let len = tree.elements(at);
    let cols = *node.shape.last()?;
    if len == 0 || cols == 0 || !len.is_multiple_of(cols) {
        return None;
    }
    let rows = len / cols;
    let tgt = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let tune = ActTune::at(&tree.knobs, tgt);
    if tune.enable() == 0 {
        return None;
    }
    let fast_tanh = tune.fast_tanh() != 0;
    u32::try_from(len).ok()?;
    for (g_t, u_t) in [(a, b), (b, a)] {
        let Some(g) = match_gate(tree, g_t) else {
            continue;
        };
        let Some((up, u_inv, u_cap, cap_bf16)) = match_up(tree, u_t) else {
            continue;
        };
        let (gn, un) = (tree.node(g.gate), tree.node(up));
        if gn.shape != node.shape || un.shape != node.shape {
            continue;
        }
        let Some(gate_bf16) = form_bf16(plain(gn.form)) else {
            continue;
        };
        let Some(up_bf16) = form_bf16(plain(un.form)) else {
            continue;
        };
        let io_flags = u32::from(gate_bf16)
            | (u32::from(y_bf16) << 1)
            | (u32::from(g.half_bf16) << 4)
            | (u32::from(g.split) << 5)
            | (u32::from(cap_bf16) << 6)
            | (u32::from(up_bf16) << 8);
        let kernel = SituActCuda {
            rows,
            cols,
            io_flags,
            g_inv: g.g_inv,
            g_half: g.g_half,
            u_inv,
            u_cap,
            fast_tanh,
        };
        u32::try_from(len.div_ceil(kernel.block_elems())).ok()?;
        return Some(vec![Draft::new(kernel, [g.gate, up], len)]);
    }
    None
}

cuda_rule!("situ_act_cuda", propose_act);
