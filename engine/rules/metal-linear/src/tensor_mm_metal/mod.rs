//! Metal 4 tensor-op (`matmul2d`) dense BF16 prefill matmul.

use crate::tiled_metal::matmul_node;
use tessera_graph::{Act, Order};
use tessera_linear::Product;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kernels::MapStage;
use tessera_lower::{
    Arg, Backend, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree,
};

const BLOCK_64X128: (usize, usize, usize) = (64, 128, 64);
const BLOCK_32X64: (usize, usize, usize) = (32, 64, 64);
const THREADS: usize = 128;
const STRIDE: usize = 72;
const OUT_ROWS: usize = 16;
const BAND: usize = 8;
const MIN_ROWS: usize = 64;
const MIN_N: usize = 64;
const MIN_K: usize = 64;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("tensor_mm_metal.metal");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Tile {
    T32x64,
    T64x128,
}

impl Tile {
    fn pick(m: usize, n: usize) -> Self {
        if m >= BLOCK_64X128.0
            && n >= BLOCK_64X128.1
            && m.div_ceil(BLOCK_64X128.0) * n.div_ceil(BLOCK_64X128.1) >= 64
        {
            Self::T64x128
        } else {
            Self::T32x64
        }
    }

    fn block(self) -> (usize, usize, usize) {
        match self {
            Self::T32x64 => BLOCK_32X64,
            Self::T64x128 => BLOCK_64X128,
        }
    }

    fn smem(self, has_other: bool) -> usize {
        let (bm, bn, _) = self.block();
        let a_bytes = 2 * bm * STRIDE;
        if has_other {
            a_bytes.max(4 * OUT_ROWS * bn)
        } else {
            a_bytes
        }
    }
}

/// Elementwise post-op fused into `TensorMmMetal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Post {
    None,
    Tanh,
    Sigmoid,
    SigmoidMul,
    TanhMul,
    ScaleSilu(u32),
}

impl Post {
    fn from_product(product: &Product) -> Option<Self> {
        match (
            product.other_forms.as_slice(),
            product.after.stages.as_slice(),
        ) {
            ([], []) => Some(Self::None),
            ([], [MapStage::Act(Act::Tanh)]) => Some(Self::Tanh),
            ([], [MapStage::Act(Act::Sigmoid)]) => Some(Self::Sigmoid),
            ([], [MapStage::Scale(s), MapStage::Act(Act::Silu)]) => {
                Some(Self::ScaleSilu(s.to_bits()))
            }
            ([], [MapStage::Act(Act::Silu)]) => Some(Self::ScaleSilu(1.0f32.to_bits())),
            ([other], [MapStage::Act(Act::Sigmoid), MapStage::Mul])
                if other.name() == F32_FORM.name() && product.after.sum == 0 =>
            {
                Some(Self::SigmoidMul)
            }
            ([other], [MapStage::Act(Act::Tanh), MapStage::Mul])
                if other.name() == F32_FORM.name() && product.after.sum == 0 =>
            {
                Some(Self::TanhMul)
            }
            _ => None,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Tanh => 1,
            Self::Sigmoid => 2,
            Self::SigmoidMul => 3,
            Self::TanhMul => 4,
            Self::ScaleSilu(_) => 5,
        }
    }

    fn scale(self) -> f32 {
        match self {
            Self::ScaleSilu(bits) => f32::from_bits(bits),
            _ => 1.0,
        }
    }

    fn has_other(self) -> bool {
        matches!(self, Self::SigmoidMul | Self::TanhMul)
    }
}

/// `x[m, k]` times bf16 `w[n, k]^T` via MSL 4.0 `matmul2d`.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("tensor_mm_metal"),
    sizes = self.product.sizes(),
    work = self.product.work(),
    guess = GUESS,
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = needs(self.tile.smem(self.post.has_other())),
    order = Order::PerConfig,
    source = source(self),
    launches = launches,
    load = load,
    load_key = self.product.key_with((self.post, self.tile)),
)]
struct TensorMmMetal {
    product: Product,
    post: Post,
    tile: Tile,
}

fn source(k: &TensorMmMetal) -> Source {
    let entry = match (k.tile, k.post.has_other()) {
        (Tile::T64x128, true) => "tmm_bf16_64x128_gate",
        (Tile::T64x128, false) => "tmm_bf16_64x128",
        (Tile::T32x64, true) => "tmm_bf16_32x64_gate",
        (Tile::T32x64, false) => "tmm_bf16_32x64",
    };
    Source::metal(SOURCE, entry)
}

fn needs(group_bytes: usize) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(THREADS, group_bytes)
    }
}

fn load(t: &TensorMmMetal, _: usize) -> Option<Load> {
    let Product { m, n, k, .. } = t.product;
    let (bm, bn, bk) = t.tile.block();
    let (gm, gn) = (m.div_ceil(bm), n.div_ceil(bn));
    let band = if n >= 2 * m { gm } else { BAND.min(gm) };
    let mut reads = vec![(4 * m * k) as f64];
    reads.extend((0..gm.div_ceil(band)).map(|_| (2 * n * k) as f64));
    if t.post.has_other() {
        reads.push((4 * m * n) as f64);
    }
    let x_loads = (bm * bk) as f64 / (4 * THREADS) as f64;
    let w_loads = (bn * bk) as f64 / (8 * THREADS) as f64;
    let mut load = Load {
        threads: gm * gn * THREADS,
        group: THREADS,
        trips: k.div_ceil(bk) as f64,
        reads,
        written: (4 * m * n) as f64,
        flight: ((x_loads + w_loads) * 16.0).max(64.0),
        group_bytes: t.tile.smem(t.post.has_other()) as f64,
        ..Load::default()
    };
    load.trip.tensor_flops = (2 * bm * bn * bk / THREADS) as f64;
    load.trip.shared = (bm * bk / 2 / THREADS) as f64;
    load.trip.loads = x_loads + w_loads;
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    load.trip.stores = x_loads;
    load.trip.held = (bm * bn / THREADS) as f64;
    Some(load)
}

fn launches(t: &TensorMmMetal, step: &Step) -> Vec<Launch> {
    let Product { m, n, k, .. } = t.product;
    let (bm, bn, _) = t.tile.block();
    let shape = Shape::Grid {
        across: m.div_ceil(bm) * n.div_ceil(bn),
        down: 1,
        threads: THREADS,
    };
    let mut args = vec![step.read(0), step.read(1)];
    if t.post.has_other() {
        args.push(step.read(2));
    }
    args.push(step.out());
    args.push(Arg::count(m));
    args.push(Arg::count(n));
    args.push(Arg::count(k));
    args.push(Arg::value(&t.post.code()));
    args.push(Arg::value(&t.post.scale()));
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find(tree, at)?;
    let plain = product.picked.is_none() && product.near.is_none();
    if !plain
        || product.x_form.name() != F32_FORM.name()
        || product.out_form.name() != F32_FORM.name()
        || product.form.name() != BF16_FORM.name()
    {
        return None;
    }
    if product.m < MIN_ROWS
        || product.n < MIN_N
        || product.k < MIN_K
        || !product.k.is_multiple_of(8)
    {
        return None;
    }
    let mm = matmul_node(tree, at)?;
    if tree.compute_at(mm) != Compute::Bf16 {
        return None;
    }
    let tile = Tile::pick(product.m, product.n);
    let (_, bn, _) = tile.block();
    // Tensor strides within one tile are 32-bit signed.
    if i32::try_from(bn.saturating_mul(product.k)).is_err()
        || i32::try_from(product.m.min(BLOCK_64X128.0).saturating_mul(product.n)).is_err()
    {
        return None;
    }
    let post = Post::from_product(&product)?;
    let outputs = product.outputs();
    Some(vec![Draft::new(
        TensorMmMetal {
            product,
            post,
            tile,
        },
        reads,
        outputs,
    )])
}

tessera_lower::rule!("tensor_mm_metal", propose, lacks = LACKS);
