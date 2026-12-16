//! Zero-im2col CUDA narrow 3x3 near convolution rule.

use tessera_device::cuda_rule;
use tessera_graph::{Op, Order, Stage};
use tessera_linear::io::cuda_needs;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::sites::Near;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const SRC: &str = include_str!("kernel.cu");
const NN_THREADS: usize = 256;
const NN_WARPS: usize = 8;
const NN_OUT_ROWS: usize = 64;
const MAX_NARROW: usize = 16;
const MAX_W_ELEMS: usize = 8192;
const MAX_K_IN: usize = 144;

tessera_device::device_module!(nn_module = Cuda("near_narrow.kernel", SRC));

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

/// Zero-im2col narrow 3x3 convolution with optional bias.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.narrow_out { "near_narrow_out" } else { "near_narrow_in" },
    sizes = [self.rows, self.cout, self.cin, self.taps],
    work = self.rows * self.cout * self.cin * self.taps,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    needs = Needs {
        group_threads: NN_THREADS,
        dynamic_shared: self.smem(),
        ..cuda_needs(0)
    },
    accepts = nn_accepts,
    emits = form_bf16(form) == Some((self.flags & 4) != 0),
    source = nn_source(self),
    launches = nn_launches,
    shape = Shape::grid((self.rows.div_ceil(self.rows_per_block()), 1), NN_THREADS),
    load = nn_load,
    load_key = load_key((
        self.narrow_out,
        self.rows,
        self.pixels,
        self.in_pixels,
        self.cin,
        self.cout,
        self.taps,
        self.flags,
    )),
)]
struct NearNarrow {
    narrow_out: bool,
    rows: usize,
    pixels: usize,
    in_pixels: usize,
    cin: usize,
    cout: usize,
    taps: usize,
    /// Bits: 0=x_bf16, 1=w_bf16, 2=y_bf16, 3=has_bias, 4=b_bf16.
    flags: u32,
}

impl NearNarrow {
    fn rows_per_block(self) -> usize {
        if self.narrow_out {
            NN_OUT_ROWS
        } else {
            NN_WARPS
        }
    }

    fn smem(self) -> usize {
        let k = self.taps * self.cin;
        let w = self.cout * k;
        // Narrow outputs pad one word per eight weights.
        let extra = if self.narrow_out { w / 8 } else { NN_WARPS * k };
        (w + extra) * 4
    }
}

fn nn_accepts(k: &NearNarrow, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some((k.flags & 1) != 0),
        1 => form_bf16(form) == Some((k.flags & 2) != 0),
        2 => !form.narrow(),
        3 if (k.flags & 8) != 0 => form_bf16(form) == Some((k.flags & 16) != 0),
        _ => false,
    }
}

fn nn_source(k: &NearNarrow) -> Source {
    let entry = if k.narrow_out {
        "near_narrow_out"
    } else {
        "near_narrow_in"
    };
    Source::cuda(nn_module(), entry)
}

fn nn_launches(k: &NearNarrow, step: &Step) -> Vec<Launch> {
    let bias = if (k.flags & 8) != 0 {
        step.read(3)
    } else {
        step.read(0)
    };
    vec![Launch {
        shape: Shape::grid((k.rows.div_ceil(k.rows_per_block()), 1), NN_THREADS),
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            bias,
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.pixels),
            Arg::count(k.in_pixels),
            Arg::count(k.cin),
            Arg::count(k.cout),
            Arg::count(k.taps),
            Arg::value(&k.flags),
        ],
    }]
}

fn nn_load(k: &NearNarrow, _: usize) -> Option<Load> {
    let groups = k.rows.div_ceil(k.rows_per_block());
    let k_dim = k.taps * k.cin;
    let x_bytes = elem_bytes((k.flags & 1) != 0) * (k.rows / k.pixels) * k.in_pixels * k.cin;
    let w_bytes = elem_bytes((k.flags & 2) != 0) * k.cout * k_dim;
    let id_bytes = 4 * k.pixels * k.taps;
    let y_bytes = elem_bytes((k.flags & 4) != 0) * k.rows * k.cout;
    let (trips, float_ops) = if k.narrow_out {
        ((k.taps * k.cin.div_ceil(32)) as f64, 2.0 * k.cout as f64)
    } else {
        ((k.cout.div_ceil(32) * k_dim) as f64, 2.0)
    };
    Some(Load {
        threads: groups * NN_THREADS,
        group: NN_THREADS,
        trips,
        trip: Ops {
            float: float_ops,
            loads: 1.0,
            width: 4.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![x_bytes as f64, w_bytes as f64, id_bytes as f64],
        written: y_bytes as f64,
        flight: 512.0,
        group_bytes: k.smem() as f64,
    })
}

/// Peels optional trailing bias vector addition.
fn peel_bias(tree: &Tree, at: T) -> (T, Option<T>) {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || node.args.len() != 2 {
        return (at, None);
    }
    let (a, b) = (node.args[0], node.args[1]);
    let is_vec = |t: T| {
        let s = &tree.node(t).shape;
        s.len() == 1 && s[0] == *node.shape.last().unwrap_or(&0)
    };
    if tree.node(a).term == Term::Op(Op::Matmul) && !tree.root(a) && is_vec(b) {
        return (a, Some(b));
    }
    if tree.node(b).term == Term::Op(Op::Matmul) && !tree.root(b) && is_vec(a) {
        return (b, Some(a));
    }
    (at, None)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !opted_in(tree) {
        return None;
    }
    let (mat, bias) = peel_bias(tree, at);
    let mnode = tree.node(mat);
    if mnode.term != Term::Op(Op::Matmul) || mnode.args.len() != 2 {
        return None;
    }
    let (flat, w) = (mnode.args[0], mnode.args[1]);
    let near: Near = tree.site(flat)?;
    let x_bf16 = form_bf16(plain(tree.node(near.src).form))?;
    let w_bf16 = form_bf16(plain(tree.node(w).form))?;
    let y_bf16 = form_bf16(writable(tree.node(at).form))?;
    let b_bf16 = match bias {
        Some(b) => form_bf16(plain(tree.node(b).form))?,
        None => false,
    };
    let len = tree.elements(at);
    let src_per_batch = near.in_pixels.checked_mul(near.cin)?;
    if src_per_batch == 0 || !tree.elements(near.src).is_multiple_of(src_per_batch) {
        return None;
    }
    let batch = tree.elements(near.src) / src_per_batch;
    let rows = batch * near.pixels;
    if rows == 0 || len == 0 || !len.is_multiple_of(rows) {
        return None;
    }
    let cout = len / rows;
    let k = near.taps * near.cin;
    if cout * k > MAX_W_ELEMS {
        return None;
    }
    let narrow_out = if cout <= MAX_NARROW {
        true
    } else if near.cin <= MAX_NARROW && k <= MAX_K_IN {
        false
    } else {
        return None;
    };
    let rpb = if narrow_out { NN_OUT_ROWS } else { NN_WARPS };
    for v in [
        rows,
        near.pixels,
        near.in_pixels,
        near.cin,
        cout,
        near.taps,
        near.pixels * near.taps,
        rows.div_ceil(rpb),
    ] {
        u32::try_from(v).ok()?;
    }
    let flags = u32::from(x_bf16)
        | (u32::from(w_bf16) << 1)
        | (u32::from(y_bf16) << 2)
        | (u32::from(bias.is_some()) << 3)
        | (u32::from(b_bf16) << 4);
    let kernel = NearNarrow {
        narrow_out,
        rows,
        pixels: near.pixels,
        in_pixels: near.in_pixels,
        cin: near.cin,
        cout,
        taps: near.taps,
        flags,
    };
    let mut reads = vec![near.src, w, near.ids];
    if let Some(b) = bias {
        reads.push(b);
    }
    Some(vec![Draft::new(kernel, reads, len)])
}

opt_in!("near_narrow_cuda");

cuda_rule!("near_narrow_cuda", propose);
