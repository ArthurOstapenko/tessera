//! Add a low-rank projection directly to its base result.

use super::{Tune, adapter};
use tessera_cuda_linear::{match_matmul, plain_bf16};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::writable;
use tessera_lower::module::Target;
use tessera_lower::{
    Compute, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, Tree, load_key,
};

tessera_device::device_module!(
    expand_module,
    expand_source = Cuda("lora_expand.kernel", include_str!("expand.cu"))
);

/// Threads per block.
const THREADS: usize = 128;

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_lora_expand",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    accepts = match input {
        0 => x_accepts(self.x, form),
        1 => form.name() == "bf16",
        2 => x_accepts(self.base, form),
        _ => false
    },
    emits = x_accepts(self.output, form),
    order = Order::PerConfig,
    needs = Needs { mxfp8_tile: true, ..needs(Backend::Cuda, 0, THREADS) },
    source = expand_source(
        "lora_expand",
        io_defs([("LORA_EXPAND_THREADS", THREADS)], self.x, self.output, self.base),
    ),
    launches = launch,
    shape = Shape::grid((self.n/64, self.m.div_ceil(64)), THREADS),
    load = traffic,
    load_key = load_key((self.m, self.n, self.k, self.x, self.base, self.output)),
    unproven,
)]
struct Expand {
    m: usize,
    n: usize,
    k: usize,
    x: bool,
    base: bool,
    output: bool,
}

fn launch(k: &Expand, step: &Step) -> Vec<Launch> {
    vec![Launch::plain(
        step,
        &[k.m, k.n, k.k],
        k.shape().expect("a grid"),
    )]
}

fn traffic(k: &Expand, _: usize) -> Option<Load> {
    let out = k.m * k.n;
    Some(Load {
        threads: k.m.div_ceil(64) * (k.n / 64) * THREADS,
        group: THREADS,
        trips: (k.k / 16) as f64,
        trip: Ops {
            bf16_flops: 1024.,
            loads: 20.,
            width: 4.,
            held: 60.,
            fresh: 1.,
            ..Default::default()
        },
        reads: vec![
            (k.m * k.k * (4 >> usize::from(k.x))) as f64,
            (k.n * k.k * 2) as f64,
            (out * (4 >> usize::from(k.base))) as f64,
        ],
        written: (out * (4 >> usize::from(k.output))) as f64,
        flight: 512.,
        ..Load::default()
    })
}

fn branch(tree: &Tree, at: T, term: T, base: T) -> Option<Vec<Draft>> {
    if tree.root(term) {
        return None;
    }
    let node = tree.node(term);
    let mat = if node.term == Term::Stage(Stage::Scale(1.0)) {
        node.args[0]
    } else {
        term
    };
    if tree.root(mat) || tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let s = match_matmul(tree, mat, "bf16", 16)?;
    if s.m == 0
        || s.n == 0
        || !s.n.is_multiple_of(64)
        || adapter(tree, s.w_t, "b").is_none()
        || tree.node(at).shape != tree.node(base).shape
        || tree.node(mat).shape != tree.node(at).shape
    {
        return None;
    }
    let target = Target {
        rows: s.m as u64,
        chip: &tree.chip,
    };
    if Tune::at(&tree.knobs, target).expand() == 0 {
        return None;
    }
    u16::try_from(s.m.div_ceil(64)).ok()?;
    u32::try_from(s.n).ok()?;
    u32::try_from(s.k).ok()?;
    let kernel = Expand {
        m: s.m,
        n: s.n,
        k: s.k,
        x: s.x_bf16,
        base: plain_bf16(tree.node(base).form)?,
        output: plain_bf16(writable(tree.node(at).form))?,
    };
    Some(vec![Draft::new(kernel, [s.x_t, s.w_t, base], s.m * s.n)])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a, b] = node.args[..] else { return None };
    branch(tree, at, a, b).or_else(|| branch(tree, at, b, a))
}

cuda_rule!("cuda_lora_expand", propose);
