//! Metal bf16 matrix-unit matmul with adaptive tiles and fused post-ops.

use tessera_graph::{Act, Order};
use tessera_linear::Product;
use tessera_lower::form::BF16_FORM;
use tessera_lower::kernels::MapStage;
use tessera_lower::{
    Backend, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree,
    sites,
};

const BLOCK_32X32: (usize, usize, usize) = (32, 32, 32);
const BLOCK_64X32: (usize, usize, usize) = (64, 32, 32);
const BLOCK_32X64: (usize, usize, usize) = (32, 64, 32);
const BLOCK_64X64: (usize, usize, usize) = (64, 64, 32);
const THREADS: usize = 128;
/// Staged bf16 elements a row holds, padding included.
const STRIDE: usize = 40;
/// Row blocks in one band when `x` outweighs `w`.
const BAND: usize = 8;
const MIN_ROWS: usize = 32;
const LACKS: &[Backend] = &[Backend::Cuda, Backend::Rocm];
const SOURCE: &str = include_str!("tiled_metal.metal");

/// Tile shape variant for `TiledMetal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TileKind {
    T32x32,
    T64x32,
    T32x64,
    T64x64,
}

impl TileKind {
    fn pick(m: usize, n: usize) -> Self {
        if n <= BLOCK_32X32.1 {
            Self::T32x32
        } else if m >= 512 && n > BLOCK_32X64.1 && n <= 128 {
            Self::T64x32
        } else if m >= BLOCK_64X64.0 && m.div_ceil(BLOCK_64X64.0) * n.div_ceil(BLOCK_64X64.1) >= 64
        {
            Self::T64x64
        } else {
            Self::T32x64
        }
    }

    fn block(self) -> (usize, usize, usize) {
        match self {
            Self::T32x32 => BLOCK_32X32,
            Self::T64x32 => BLOCK_64X32,
            Self::T32x64 => BLOCK_32X64,
            Self::T64x64 => BLOCK_64X64,
        }
    }
}

/// Elementwise post-op fused into `TiledMetal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
enum PostOp {
    None = 0,
    Tanh = 1,
    Sigmoid = 2,
    SigmoidMul = 3,
    TanhMul = 4,
}

impl PostOp {
    fn from_product(product: &Product) -> Option<Self> {
        match (
            product.other_forms.as_slice(),
            product.after.stages.as_slice(),
        ) {
            ([], []) => Some(Self::None),
            ([], [MapStage::Act(Act::Tanh)]) => Some(Self::Tanh),
            ([], [MapStage::Act(Act::Sigmoid)]) => Some(Self::Sigmoid),
            ([other], [MapStage::Act(Act::Sigmoid), MapStage::Mul])
                if other.name() == "f32" && product.after.sum == 0 =>
            {
                Some(Self::SigmoidMul)
            }
            ([other], [MapStage::Act(Act::Tanh), MapStage::Mul])
                if other.name() == "f32" && product.after.sum == 0 =>
            {
                Some(Self::TanhMul)
            }
            _ => None,
        }
    }

    fn has_other(self) -> bool {
        matches!(self, Self::SigmoidMul | Self::TanhMul)
    }
}

/// `x[m, k]` times bf16 `w[n, k]^T`, optional post-op.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("tiled_metal"),
    sizes = self.product.sizes(),
    work = self.product.work(),
    guess = GUESS,
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = needs(self.smem()),
    order = Order::PerConfig,
    source = source(self),
    launches = launches,
    load = load,
    load_key = self.product.key_with((self.post, self.tile)),
)]
struct TiledMetal {
    product: Product,
    post: PostOp,
    tile: TileKind,
}

impl TiledMetal {
    fn block(&self) -> (usize, usize, usize) {
        self.tile.block()
    }

    fn smem(&self) -> usize {
        let (bm, bn, _) = self.block();
        2 * (bm + bn) * STRIDE
    }
}

fn source(t: &TiledMetal) -> Source {
    let entry = match (t.tile, t.post.has_other()) {
        (TileKind::T64x64, true) => "tiled_metal_bf16_64x64_gate",
        (TileKind::T64x64, false) => "tiled_metal_bf16_64x64",
        (TileKind::T32x64, true) => "tiled_metal_bf16_gate",
        (TileKind::T32x64, false) => "tiled_metal_bf16",
        (TileKind::T64x32, true) => "tiled_metal_bf16_64x32_gate",
        (TileKind::T64x32, false) => "tiled_metal_bf16_64x32",
        (TileKind::T32x32, true) => "tiled_metal_bf16_32x32_gate",
        (TileKind::T32x32, false) => "tiled_metal_bf16_32x32",
    };
    Source::metal(SOURCE, entry)
}

fn needs(group_bytes: usize) -> Needs {
    Needs {
        lanes: 32,
        group_bytes,
        group_threads: THREADS,
        tile: true,
        compiler: true,
        msl_bfloat: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn groups(t: &TiledMetal) -> (usize, usize) {
    let (bm, bn, _) = t.block();
    (t.product.m.div_ceil(bm), t.product.n.div_ceil(bn))
}

fn load(t: &TiledMetal, _: usize) -> Option<Load> {
    let Product { m, n, k, .. } = t.product;
    let (gm, gn) = groups(t);
    let (bm, bn, bk) = t.block();
    // `x` stays cached. `w` streams once per band.
    let band = if n >= 2 * m { gm } else { BAND.min(gm) };
    let mut reads = vec![(4 * m * k) as f64];
    reads.extend((0..gm.div_ceil(band)).map(|_| (2 * n * k) as f64));
    if t.post.has_other() {
        reads.push((4 * m * n) as f64);
    }
    let mut load = Load {
        threads: gm * gn * THREADS,
        group: THREADS,
        trips: k.div_ceil(bk) as f64,
        reads,
        written: (4 * m * n) as f64,
        flight: 16.0,
        group_bytes: t.smem() as f64,
        ..Load::default()
    };
    load.trip.bf16_flops = (2 * bm * bn * bk / THREADS) as f64;
    // Staged bf16 pairs fill one float each.
    load.trip.shared = ((bm + bn) * bk / 2 / THREADS) as f64;
    let x_loads = (bm * bk / 4 / THREADS) as f64;
    let w_loads = (bn * bk / 8 / THREADS) as f64;
    load.trip.loads = x_loads + w_loads;
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    load.trip.stores = x_loads + w_loads;
    load.trip.held = (bm * bn / THREADS) as f64;
    Some(load)
}

fn launches(t: &TiledMetal, step: &Step) -> Vec<Launch> {
    let Product { m, n, k, .. } = t.product;
    let (gm, gn) = groups(t);
    let shape = Shape::Grid {
        across: gm * gn,
        down: 1,
        threads: THREADS,
    };
    t.product.launch(step, &[m, n, k, t.post as usize], shape)
}

/// The underlying matmul node for `at`, matching `sites::Finished`.
fn matmul_node(tree: &Tree, at: T) -> Option<T> {
    if tree.site::<sites::Matmul>(at).is_some() {
        return Some(at);
    }
    let chain: sites::Chain = tree.site(at)?;
    if chain.spans.iter().any(Option::is_some) {
        return None;
    }
    chain
        .reads
        .into_iter()
        .find(|&r| !tree.root(r) && tree.site::<sites::Matmul>(r).is_some())
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mm = matmul_node(tree, at)?;
    if tree.compute_at(mm) != Compute::Bf16 {
        return None;
    }
    let (product, reads) = Product::find(tree, at)?;
    let plain = product.picked.is_none() && product.near.is_none();
    let forms = product.x_form.name() == "f32"
        && product.form.name() == BF16_FORM.name()
        && product.out_form.name() == "f32";
    let fits = product.m >= MIN_ROWS && product.k.is_multiple_of(8);
    if !(plain && forms && fits) {
        return None;
    }
    let post = PostOp::from_product(&product)?;
    let tile = TileKind::pick(product.m, product.n);
    let outputs = product.outputs();
    Some(vec![Draft::new(
        TiledMetal {
            product,
            post,
            tile,
        },
        reads,
        outputs,
    )])
}

tessera_lower::rule!("tiled_metal", propose);
