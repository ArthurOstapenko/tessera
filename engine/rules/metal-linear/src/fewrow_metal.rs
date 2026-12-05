//! Few-row Metal matmul on F32 simdgroup matrices, depth split.

use tessera_graph::Order;
use tessera_linear::Product;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::Target;
use tessera_lower::{
    Backend, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree,
};

use crate::tiled_metal::matmul_node;

tessera_lower::knob_table! {
    kernel "fewrow_metal";
    min_rows = MIN_ROWS, knob 9..=32;
    cols = COLS, knob 16..=32;
    splits = SPLITS, knob 4..=8;
}

const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("fewrow_metal.metal");

/// Default least rows. `lanes_metal` wins below this.
const MIN_ROWS: usize = 10;

/// Depth one SIMD group widens per step.
const DEPTH: usize = 32;

/// Partial sums reuse each staged tile, so rows fit `DEPTH`.
const MAX_ROWS: usize = DEPTH;

/// Default columns per group.
const COLS: usize = 16;

/// Default SIMD groups splitting the depth.
const SPLITS: usize = 8;

/// Metal SIMD groups hold 32 threads.
const LANES: usize = 32;

/// Entries by tile rows, columns and splits.
const ENTRIES: [&str; 12] = [
    "fewrow_metal_16_16_4",
    "fewrow_metal_16_16_8",
    "fewrow_metal_16_32_4",
    "fewrow_metal_16_32_8",
    "fewrow_metal_24_16_4",
    "fewrow_metal_24_16_8",
    "fewrow_metal_24_32_4",
    "fewrow_metal_24_32_8",
    "fewrow_metal_32_16_4",
    "fewrow_metal_32_16_8",
    "fewrow_metal_32_32_4",
    "fewrow_metal_32_32_8",
];

/// A few F32 rows times BF16 weights, F32 sums.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("fewrow_metal"),
    sizes = self.product.sizes(),
    work = self.product.work(),
    guess = GUESS,
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = fewrow_needs(self),
    order = Order::PerConfig,
    source = fewrow_source(self),
    launches = fewrow_launches,
    load = fewrow_load,
    load_key = self.product.key_with((self.cols, self.splits)),
)]
struct FewRowMetal {
    product: Product,
    cols: usize,
    splits: usize,
}

impl FewRowMetal {
    /// Rows the text holds, `m` rounded up to eight.
    fn tile_rows(&self) -> usize {
        self.product.m.next_multiple_of(8)
    }
}

fn fewrow_source(f: &FewRowMetal) -> Source {
    let at = (f.tile_rows() / 8 - 2) * 4 + f.cols / 32 * 2 + f.splits / 8;
    Source::metal(SOURCE, ENTRIES[at])
}

fn fewrow_needs(f: &FewRowMetal) -> Needs {
    Needs {
        lanes: LANES,
        group_bytes: 4 * f.splits * f.cols * DEPTH,
        group_threads: f.splits * LANES,
        compiler: true,
        tile: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn fewrow_load(f: &FewRowMetal, _: usize) -> Option<Load> {
    let Product { m, n, k, form, .. } = f.product;
    let (rows, cols, group) = (f.tile_rows(), f.cols, f.splits * LANES);
    // Per lane and step: widening, `x` and tile loads, MMA.
    let widened = cols * DEPTH / LANES;
    let mut load = Load {
        threads: n.div_ceil(cols) * group,
        group,
        trips: k.div_ceil(f.splits * DEPTH) as f64,
        reads: vec![(4 * m * k) as f64, form.bytes(n * k) as f64],
        written: (4 * m * n) as f64,
        flight: form.bytes(widened) as f64,
        group_bytes: (4 * f.splits * cols * DEPTH) as f64,
        ..Load::default()
    };
    load.trip.loads = (widened / 4 + rows * DEPTH / LANES / 2) as f64;
    load.trip.width = 8.0;
    load.trip.fresh = 1.0;
    load.trip.stores = widened as f64;
    load.trip.int = (2 * widened) as f64;
    load.trip.shared = (cols * DEPTH / LANES) as f64;
    load.trip.tile_flops = (2 * rows * cols * DEPTH / LANES) as f64;
    load.trip.held = (rows * cols / LANES + (rows + cols) * 8 / LANES) as f64;
    Some(load)
}

fn fewrow_launches(f: &FewRowMetal, step: &Step) -> Vec<Launch> {
    let Product { m, n, k, .. } = f.product;
    let shape = Shape::Grid {
        across: n.div_ceil(f.cols),
        down: 1,
        threads: f.splits * LANES,
    };
    f.product.launch(step, &[m, n, k], shape)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find(tree, at)?;
    if tree.compute_at(matmul_node(tree, at)?) != Compute::Exact {
        return None;
    }
    let tune = Tune::at(
        &tree.knobs,
        Target {
            rows: product.m as u64,
            chip: &tree.chip,
        },
    );
    let (cols, splits) = (tune.cols(), tune.splits());
    let plain = product.picked.is_none()
        && product.near.is_none()
        && product.other_forms.is_empty()
        && product.after.stages.is_empty()
        && product.after.sum == 0;
    let forms = product.form.name() == BF16_FORM.name()
        && product.x_form.name() == F32_FORM.name()
        && product.out_form.name() == F32_FORM.name();
    let fits = (tune.min_rows()..=MAX_ROWS).contains(&product.m)
        && product.k.is_multiple_of(DEPTH)
        && matches!(cols, 16 | 32)
        && matches!(splits, 4 | 8)
        && u32::try_from(product.n).is_ok()
        && u32::try_from(product.k).is_ok();
    if !(plain && forms && fits) {
        return None;
    }
    let len = product.outputs();
    Some(vec![Draft::new(
        FewRowMetal {
            product,
            cols,
            splits,
        },
        reads,
        len,
    )])
}

tessera_lower::rule!("fewrow_metal", propose, lacks = LACKS);
