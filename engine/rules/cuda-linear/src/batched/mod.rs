//! Coalesced warp-dot batched matmul rule on CUDA.

use crate::plain_bf16;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Shape, Step, T, Term, Tree, load_key, plan_target,
};

const GROUP: usize = 32;
const STEP: usize = 128;
const MAX_MT: usize = 4;
const MAX_GRID_X: usize = i32::MAX as usize;
const MAX_GRID_Y: usize = u16::MAX as usize;

const SRC: &str = include_str!("batched.cu");

tessera_device::device_module!(
    batched_source,
    batched_source_with = Cuda("batched.kernel", SRC, &[])
);

tessera_registry::knob_table! {
    kernel "cuda_batched" as BatchedTune;
    warps = 4, knob 1..=16;
    cols = 4, knob 1..=8;
    min_blocks = 4, knob 1..=16;
    max_mt = 4, knob 1..=4;
}

const DOT_ENTRIES: [&str; 3] = [
    "cuda_batched_dot_m1",
    "cuda_batched_dot_m2",
    "cuda_batched_dot_m4",
];

fn dot_mt(m: usize, max_mt: usize) -> usize {
    if m >= 4 && max_mt >= 4 {
        4
    } else if m >= 2 && max_mt >= 2 {
        2
    } else {
        1
    }
}

fn dot_entry(mt: usize) -> &'static str {
    match mt {
        1 => DOT_ENTRIES[0],
        2 => DOT_ENTRIES[1],
        _ => DOT_ENTRIES[2],
    }
}

fn flag_bf16(flags: u8, bit: u8) -> bool {
    (flags & (1 << bit)) != 0
}

fn flag_bytes(flags: u8, bit: u8, elems: usize) -> f64 {
    (if flag_bf16(flags, bit) { 2 } else { 4 } * elems) as f64
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_batched",
    sizes = [self.batches, self.m, self.n, self.k],
    work = self.batches * self.m * self.n * self.k,
    accepts = bm_accepts,
    emits = bm_emits,
    needs = needs(Backend::Cuda, 0, self.threads()),
    order = Order::PerConfig,
    source = batched_source_with(dot_entry(self.mt), self.defs()),
    launches = bm_launches,
    load = bm_load,
    load_key = load_key((
        self.batches,
        self.m,
        self.n,
        self.k,
        self.x_div,
        self.mt,
        self.flags,
        self.warps,
        self.cols,
        self.min_blocks,
    )),
    unproven,
)]
struct CudaBatched {
    batches: usize,
    m: usize,
    n: usize,
    k: usize,
    x_div: usize,
    mt: usize,
    flags: u8,
    warps: usize,
    cols: usize,
    min_blocks: usize,
}

impl CudaBatched {
    fn threads(self) -> usize {
        self.warps * GROUP
    }

    fn grid(self) -> (usize, usize) {
        let rtiles = self.m.div_ceil(self.mt);
        let ctiles = self.n.div_ceil(self.warps * self.cols);
        (self.batches * rtiles, ctiles)
    }

    fn defs(self) -> Vec<(&'static str, usize)> {
        let mut out = Vec::new();
        if self.warps != 4 {
            out.push(("BM_WARPS", self.warps));
        }
        if self.cols != 4 {
            out.push(("BM_COLS", self.cols));
        }
        if self.min_blocks != 4 {
            out.push(("BM_MIN_BLK", self.min_blocks));
        }
        out
    }
}

fn bm_accepts(k: &CudaBatched, i: usize, f: &dyn Stored) -> bool {
    matches!(i, 0 | 1) && plain_bf16(f) == Some(flag_bf16(k.flags, i as u8))
}

fn bm_emits(k: &CudaBatched, f: &dyn Stored) -> bool {
    plain_bf16(f) == Some(flag_bf16(k.flags, 2))
}

fn bm_launches(k: &CudaBatched, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::count(k.x_div),
        Arg::count(k.batches),
        Arg::count(usize::from(k.flags)),
    ];
    vec![Launch {
        args,
        shape: Shape::grid(k.grid(), k.threads()),
    }]
}

fn bm_load(k: &CudaBatched, _: usize) -> Option<Load> {
    let (gx, gy) = k.grid();
    let threads = k.threads();
    let x_rows = (k.batches * k.m) / k.x_div.max(1);
    Some(Load {
        threads: gx.saturating_mul(gy).saturating_mul(threads),
        group: threads,
        trips: k.k.div_ceil(STEP) as f64,
        reads: vec![
            flag_bytes(k.flags, 0, x_rows.saturating_mul(k.k)),
            flag_bytes(
                k.flags,
                1,
                k.batches.saturating_mul(k.n).saturating_mul(k.k),
            ),
        ],
        written: flag_bytes(
            k.flags,
            2,
            k.batches.saturating_mul(k.m).saturating_mul(k.n),
        ),
        flight: 512.0,
        ..Load::default()
    })
}

fn propose_batched(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, w] = node.args[..] else {
        return None;
    };
    let wn = tree.node(w);
    let picked = matches!(wn.term, Term::Op(Op::Select(_))) && !tree.appends(wn.args[0]);
    if picked || wn.shape.len() < 3 {
        return None;
    }
    let [.., n, k] = wn.shape[..] else {
        return None;
    };
    if n == 0 || k == 0 {
        return None;
    }
    let len = tree.elements(at);
    let x_rows = tree.elements(x) / k;
    let batches = tree.elements(w) / (n * k);
    let rows = len / n;
    if batches == 0 || x_rows == 0 || !rows.is_multiple_of(batches) || !rows.is_multiple_of(x_rows)
    {
        return None;
    }
    let m = rows / batches;
    let x_div = rows / x_rows;
    if m == 0
        || u32::try_from(m.saturating_add(MAX_MT)).is_err()
        || u32::try_from(n).is_err()
        || u32::try_from(k.saturating_add(2 * STEP)).is_err()
        || u32::try_from(x_div).is_err()
        || u32::try_from(batches).is_err()
    {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    let w_bf16 = plain_bf16(wn.form)?;
    let y_bf16 = plain_bf16(node.form)?;
    let flags = u8::from(x_bf16) | (u8::from(w_bf16) << 1) | (u8::from(y_bf16) << 2);

    let tune = BatchedTune::at(&tree.knobs, plan_target(tree, m));
    let mt = dot_mt(m, tune.max_mt());
    let kernel = CudaBatched {
        batches,
        m,
        n,
        k,
        x_div,
        mt,
        flags,
        warps: tune.warps(),
        cols: tune.cols(),
        min_blocks: tune.min_blocks(),
    };
    let (gx, gy) = kernel.grid();
    if gx == 0 || gy == 0 || gx > MAX_GRID_X || gy > MAX_GRID_Y {
        return None;
    }
    Some(vec![Draft::new(kernel, [x, w], len)])
}

cuda_rule!("cuda_batched", propose_batched);
