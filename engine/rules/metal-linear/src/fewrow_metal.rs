//! Few-row Metal matmul on F32 simdgroup matrices, depth split.

use crate::post::Post;
use tessera_graph::Order;
use tessera_linear::Product;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::names;
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree,
    plan_target,
};

tessera_lower::knob_table! {
    kernel "fewrow_metal";
    min_rows, knob 8..=32, dynamic;
    cols_log2 = COLS_LOG2, knob 4..=5;
    splits_log2, knob 2..=3, dynamic;
    sk_goal = 0, knob 0..=512;
    sk_goal = 240, chip "applegpu_g17d";
    sk_max_n = 512, knob 32..=4096;
    sk_min_k = 1024, knob 256..=16384;
}

const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("dense.metal"),
    "\n",
    include_str!("fewrow_metal.metal")
);
/// Default schedule constants (`lanes_metal` wins below `MIN_ROWS`).
const MIN_ROWS: usize = 8;
const DEPTH: usize = 32;
const MAX_ROWS: usize = DEPTH;
/// Log2 of the group's output columns and depth splits.
const COLS_LOG2: usize = 4;
const SPLITS_LOG2: usize = 3;
const LANES: usize = 32;
const SK_MAX_SPLITS: usize = 64;
const SK_MAX_FLOATS: usize = 2_097_152;
const REDUCE_THREADS: usize = 32;
const NO_POST: Post = Post {
    code: 0,
    s0: 1.0f32.to_bits(),
    s1: 1.0f32.to_bits(),
};

macro_rules! tile_entries {
    ($m:literal) => {
        [
            names!(["fewrow_metal_" $m "_16_4"] "" "_p"),
            names!(["fewrow_metal_" $m "_16_8"] "" "_p"),
            names!(["fewrow_metal_" $m "_32_4"] "" "_p"),
            names!(["fewrow_metal_" $m "_32_8"] "" "_p"),
        ]
    };
}
const ENTRIES: [[[&str; 2]; 4]; 4] = [
    tile_entries!(8),
    tile_entries!(16),
    tile_entries!(24),
    tile_entries!(32),
];

/// A few F32 rows times BF16 weights, F32 sums.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("fewrow_metal"),
    sizes = self.product.sizes(), work = self.product.work(), guess = GUESS,
    accepts = self.product.accepts(input, form), emits = self.product.emits(form),
    needs = fewrow_needs(self), order = Order::PerConfig,
    source = fewrow_source(self), launches = fewrow_launches, load = fewrow_load,
    load_key = self.product.key_with((self.cols, self.splits, self.grid_splits, self.post)),
)]
struct FewRowMetal {
    product: Product,
    cols: usize,
    splits: usize,
    grid_splits: usize,
    post: Post,
}

impl FewRowMetal {
    fn tile_rows(&self) -> usize {
        self.product.m.next_multiple_of(8)
    }
}

fn fewrow_source(f: &FewRowMetal) -> Source {
    let entry = ENTRIES[f.tile_rows() / 8 - 1][f.cols / 32 * 2 + f.splits / 8]
        [usize::from(f.post.code != 0)];
    Source::metal(SOURCE, entry)
}

fn fewrow_needs(f: &FewRowMetal) -> Needs {
    Needs {
        tile: true,
        ..Needs::metal(f.splits * LANES, 4 * f.splits * f.cols * DEPTH)
    }
}

fn fewrow_load(f: &FewRowMetal, _: usize) -> Option<Load> {
    let Product { m, n, k, form, .. } = f.product;
    let (rows, cols, group) = (f.tile_rows(), f.cols, f.splits * LANES);
    let widened = cols * DEPTH / LANES;
    let mut reads = f.product.read_bytes();
    if f.grid_splits > 1 {
        reads.truncate(2);
    }
    let mut load = Load {
        threads: n.div_ceil(cols) * f.grid_splits * group,
        group,
        trips: k.div_ceil(f.splits * f.grid_splits * DEPTH) as f64,
        reads,
        written: (4 * f.grid_splits * m * n) as f64,
        flight: form.bytes(widened) as f64,
        ..Load::default()
    };
    load.trip.loads = (widened / 4 + rows * DEPTH / LANES / 2) as f64;
    (load.trip.width, load.trip.fresh) = (8.0, 1.0);
    (load.trip.stores, load.trip.int) = (widened as f64, (2 * widened) as f64);
    load.trip.shared = (cols * DEPTH / LANES) as f64;
    load.trip.tile_flops = (2 * rows * cols * DEPTH / LANES) as f64;
    load.trip.held = (rows * cols / LANES + (rows + cols) * 8 / LANES) as f64;
    Some(load)
}

fn fewrow_launches(f: &FewRowMetal, step: &Step) -> Vec<Launch> {
    let Product { m, n, k, .. } = f.product;
    let shape = Shape::grid((n.div_ceil(f.cols), f.grid_splits), f.splits * LANES);
    f.post.launch(step, &[m, n, k], shape)
}

/// Deterministic split-K reduction with optional dense post-op.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fewrow_metal_reduce",
    sizes = [self.m, self.n, self.splits], work = self.m * self.n * self.splits, guess = GUESS,
    accepts = form.name() == F32_FORM.name(), emits = form.name() == F32_FORM.name(),
    needs = Needs::metal(REDUCE_THREADS, 0), order = Order::PerConfig,
    source = Source::metal(SOURCE, "fewrow_metal_reduce"),
    launches = reduce_launches, load = reduce_load,
    load_key = tessera_lower::load_key((self.m, self.n, self.splits, self.post)),
)]
struct FewRowReduce {
    m: usize,
    n: usize,
    splits: usize,
    post: Post,
}

fn reduce_load(r: &FewRowReduce, _: usize) -> Option<Load> {
    let total = r.m * r.n;
    let mut reads = vec![(4 * r.splits * total) as f64];
    if r.post.has_other() {
        reads.push((4 * total) as f64);
    }
    Some(Load {
        threads: total.div_ceil(REDUCE_THREADS) * REDUCE_THREADS,
        group: REDUCE_THREADS,
        trips: r.splits as f64,
        reads,
        written: (4 * total) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &FewRowReduce, step: &Step) -> Vec<Launch> {
    let total = r.m * r.n;
    let (s0, s1) = (f32::from_bits(r.post.s0), f32::from_bits(r.post.s1));
    let other = step.read(usize::from(r.post.has_other()));
    let mut args = vec![step.read(0), other, step.out()];
    args.extend([total, r.splits].map(Arg::count));
    args.extend([Arg::value(&r.post.code), Arg::value(&s0), Arg::value(&s1)]);
    let shape = Shape::grid((total.div_ceil(REDUCE_THREADS), 1), REDUCE_THREADS);
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find(tree, at)?;
    let tune = Tune::at(&tree.knobs, plan_target(tree, product.m));
    let post = Post::from_product(&product, true)?;
    let forms = product.picked.is_none()
        && product.form.name() == BF16_FORM.name()
        && product.x_form.name() == F32_FORM.name()
        && product.out_form.name() == F32_FORM.name();
    let g17 = crate::is_g17_plus(&tree.chip);
    let min_rows = tune.min_rows(|| {
        if g17 && product.n >= 8192 {
            9
        } else {
            MIN_ROWS
        }
    });
    let fits = (min_rows..=MAX_ROWS).contains(&product.m)
        && product.k.is_multiple_of(DEPTH)
        && u32::try_from(product.n).is_ok()
        && u32::try_from(product.k).is_ok();
    if !(forms && fits) {
        return None;
    }
    let (cols, len) = (1 << tune.cols_log2(), product.outputs());
    let (n_tiles, goal) = (product.n.div_ceil(cols), tune.sk_goal());
    let want_sk = goal > 0
        && product.n <= tune.sk_max_n()
        && product.k >= tune.sk_min_k()
        && n_tiles < goal
        && u32::try_from(len).is_ok();
    let splits = 1 << tune.splits_log2(|| if want_sk { 2 } else { SPLITS_LOG2 });
    let grid_splits = if want_sk {
        let cap = ((product.k / DEPTH) / splits).min(SK_MAX_FLOATS / len.max(1));
        goal.div_ceil(n_tiles).min(SK_MAX_SPLITS).min(cap).max(1)
    } else {
        1
    };
    let (m, n) = (product.m, product.n);
    let kernel = FewRowMetal {
        product,
        cols,
        splits,
        grid_splits,
        post: if grid_splits > 1 { NO_POST } else { post },
    };
    if grid_splits == 1 {
        return Some(vec![Draft::new(kernel, reads, len)]);
    }
    let reduce = FewRowReduce {
        m,
        n,
        splits: grid_splits,
        post,
    };
    let mut r_reads = vec![Read::Draft(0)];
    if post.has_other() {
        r_reads.push(reads[2]);
    }
    Some(vec![
        Draft::new(kernel, reads[..2].to_vec(), grid_splits * len).choice(0),
        Draft::new(reduce, r_reads, len).choice(0),
    ])
}

tessera_lower::rule!("fewrow_metal", propose, lacks = LACKS);
