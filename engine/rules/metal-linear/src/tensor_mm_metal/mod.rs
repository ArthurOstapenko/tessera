//! Metal 4 tensor-op (`matmul2d`) dense BF16 prefill matmul.

use crate::post::Post;
use crate::tiled_metal::matmul_node;
use tessera_graph::Order;
use tessera_linear::Product;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Backend, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Tree, sites,
};

const BLOCK_64X128: (usize, usize, usize) = (64, 128, 64);
const BLOCK_64X64: (usize, usize, usize) = (64, 64, 64);
const BLOCK_32X64: (usize, usize, usize) = (32, 64, 64);
const THREADS_2SG: usize = 64;
const THREADS_4SG: usize = 128;
const CAST_THREADS: usize = 128;
const CAST_PASSES: usize = 8;
const CAST_GROUP_ELEMS: usize = CAST_THREADS * CAST_PASSES * 4;
const BAND: usize = 8;
const MIN_ROWS: usize = 64;
const MIN_N: usize = 16;
const MIN_K: usize = 64;
/// Native BF16 vs trellis tensor rate (62.4/100 TF/s).
const NATIVE_TENSOR_SCALE: f64 = 0.62;
/// Mixed F32×BF16 vs native BF16×BF16 `matmul2d` rate ratio (matches `mm_metal`).
const F32X_TENSOR_RATIO: f64 = 1.44;
const F32X_TENSOR_SCALE: f64 = NATIVE_TENSOR_SCALE * F32X_TENSOR_RATIO;
const LACKS: &[Backend] = Backend::Metal.others();

fn hw_tensor_chip(arch: &str) -> bool {
    arch.strip_prefix("applegpu_g")
        .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|d| d.parse::<u32>().ok())
        .is_some_and(|fam| fam >= 17)
}
const SOURCE: &str = concat!(
    include_str!("../dense.metal"),
    "\n",
    include_str!("tensor_mm_metal.metal")
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Tile {
    T32x64,
    T64x64,
    T64x128,
}

impl Tile {
    fn pick(m: usize, n: usize, k: usize, post: Post, f32_x: bool, units: usize) -> Self {
        // Small-K binary epilogues peak on 32x64 sg2.
        if post.has_other() && k <= 512 {
            return Self::T32x64;
        }
        if f32_x {
            if m >= BLOCK_64X128.0
                && n >= BLOCK_64X128.1
                && m.div_ceil(BLOCK_64X128.0) * n.div_ceil(BLOCK_64X128.1) >= 64
            {
                return Self::T64x128;
            }
            if m >= BLOCK_64X64.0
                && n >= BLOCK_64X64.1
                && m.div_ceil(BLOCK_64X64.0) * n.div_ceil(BLOCK_64X64.1) >= 64
            {
                return Self::T64x64;
            }
            return Self::T32x64;
        }
        // Deep-K projections where X re-reads exceed cache benefit from 64x128.
        if k > n
            && n >= 1024
            && m >= BLOCK_64X128.0
            && m.div_ceil(BLOCK_64X128.0) * n.div_ceil(BLOCK_64X128.1) >= 384
        {
            return Self::T64x128;
        }
        let min_64x64 = (units * 12).max(64);
        if m >= BLOCK_64X64.0
            && n >= BLOCK_64X64.1
            && m.div_ceil(BLOCK_64X64.0) * n.div_ceil(BLOCK_64X64.1) >= min_64x64
        {
            Self::T64x64
        } else {
            Self::T32x64
        }
    }

    fn block(self) -> (usize, usize, usize) {
        match self {
            Self::T32x64 => BLOCK_32X64,
            Self::T64x64 => BLOCK_64X64,
            Self::T64x128 => BLOCK_64X128,
        }
    }

    fn threads(self) -> usize {
        match self {
            Self::T32x64 => THREADS_2SG,
            Self::T64x64 | Self::T64x128 => THREADS_4SG,
        }
    }
}

/// Zero-SMEM MSL 4.0 `matmul2d` for `x * w^T`.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("tensor_mm_metal"),
    sizes = self.product.sizes(),
    work = self.product.work(),
    guess = GUESS,
    accepts = (self.raw_bf16 && input == 1 && form.name() == "f32")
        || self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = needs(self),
    order = Order::PerConfig,
    source = source(self),
    launches = launches,
    load = load,
    load_key = self.product.key_with((self.post, self.tile, self.raw_bf16, self.hw_tensor, self.f32_x)),
)]
struct TensorMmMetal {
    product: Product,
    post: Post,
    tile: Tile,
    raw_bf16: bool,
    hw_tensor: bool,
    f32_x: bool,
}

/// Casts F32 activations to packed BF16 for native BF16×BF16 `matmul2d`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tmm_cast_bf16",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS,
    accepts = form.name() == "f32",
    emits = tessera_linear::f32_only,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(CAST_THREADS, 0) },
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "tmm_cast_bf16"),
    launches = cast_launches,
    load = cast_load,
    load_key = tessera_lower::load_key((self.m, self.k, self.shares)),
    shared,
)]
struct TmmCastBf16 {
    m: usize,
    k: usize,
    shares: usize,
}

fn cast_groups(c: &TmmCastBf16) -> usize {
    (c.m * c.k).div_ceil(CAST_GROUP_ELEMS).max(1)
}

fn cast_load(c: &TmmCastBf16, _: usize) -> Option<Load> {
    let total = c.m * c.k;
    let groups = cast_groups(c);
    let shares = c.shares.max(1);
    let share = shares as f64;
    let mut load = Load {
        threads: (groups * CAST_THREADS).div_ceil(shares),
        group: CAST_THREADS,
        trips: CAST_PASSES as f64 / share,
        reads: vec![(4 * total) as f64 / share],
        written: (2 * total) as f64 / share,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn cast_launches(c: &TmmCastBf16, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((cast_groups(c), 1), CAST_THREADS);
    let args = vec![step.read(0), step.out(), Arg::count(c.m * c.k)];
    vec![Launch { args, shape }]
}

fn cast_draft(m: usize, k: usize, shares: usize, x: Read) -> Draft {
    Draft::new(TmmCastBf16 { m, k, shares }, [x], (m * k).div_ceil(2))
}

fn supports_form(form: &dyn Stored, n: usize, k: usize) -> bool {
    match form.name() {
        "bf16" => true,
        "mxfp8" | "mxfp4" | "q8_0" => k.is_multiple_of(32),
        "fp8" => n.checked_mul(k).is_some_and(|e| e.is_multiple_of(4)),
        _ => false,
    }
}

/// Counts `tensor_mm_metal`-eligible matmul consumers sharing `x` with shape `(m, k)`.
fn tmm_x_shares(tree: &Tree, x: Read, m: usize, k: usize) -> usize {
    let Read::Node(xt) = x else {
        return 1;
    };
    let mut count = 0usize;
    for &u in tree.users(xt) {
        let Some(site) = tree.site::<sites::Matmul>(u) else {
            continue;
        };
        if site.x == xt
            && site.picked.is_none()
            && site.m == m
            && site.k == k
            && site.m >= MIN_ROWS
            && site.n >= MIN_N
            && site.k >= MIN_K
            && site.k.is_multiple_of(8)
            && tree.node(u).form.name() == F32_FORM.name()
            && tree.compute_at(u) == Compute::Bf16
            && supports_form(site.form, site.n, site.k)
        {
            count += 1;
        }
    }
    count.max(1)
}

fn strides_fit(tile: Tile, m: usize, n: usize, k: usize) -> bool {
    let (bm, bn, _) = tile.block();
    m >= MIN_ROWS
        && n >= MIN_N
        && k >= MIN_K
        && k.is_multiple_of(8)
        && u32::try_from(m.saturating_mul(k)).is_ok()
        && i32::try_from(bm.max(bn).saturating_mul(k)).is_ok()
        && i32::try_from(m.min(bm).saturating_mul(n)).is_ok()
}

fn source(k: &TensorMmMetal) -> Source {
    let entry = match (k.f32_x, k.tile) {
        (false, Tile::T64x128) => "tmm_bf16_64x128",
        (false, Tile::T64x64) => "tmm_bf16_64x64",
        (false, Tile::T32x64) => "tmm_bf16_32x64",
        (true, Tile::T64x128) => "tmm_f32x_64x128",
        (true, Tile::T64x64) => "tmm_f32x_64x64",
        (true, Tile::T32x64) => "tmm_f32x_32x64",
    };
    Source::metal(SOURCE, entry)
}

fn needs(k: &TensorMmMetal) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(k.tile.threads(), 0)
    }
}

fn load(t: &TensorMmMetal, _: usize) -> Option<Load> {
    let Product { m, n, k, .. } = t.product;
    let (bm, bn, bk) = t.tile.block();
    let threads = t.tile.threads();
    let (gm, gn) = (m.div_ceil(bm), n.div_ceil(bn));
    let band = if n >= 2 * m { gm } else { BAND.min(gm) };
    let x_bytes = if t.f32_x { 4 } else { 2 };
    let mut reads = vec![(x_bytes * m * k) as f64];
    reads.extend((0..gm.div_ceil(band)).map(|_| (2 * n * k) as f64));
    if t.post.has_other() {
        reads.push((4 * m * n) as f64);
    }
    let x_loads = (x_bytes * bm * bk) as f64 / (16 * threads) as f64;
    let w_loads = (2 * bn * bk) as f64 / (16 * threads) as f64;
    let mut load = Load {
        threads: gm * gn * threads,
        group: threads,
        trips: k.div_ceil(bk) as f64,
        reads,
        written: (4 * m * n) as f64,
        flight: 512.0,
        ..Load::default()
    };
    let scale = match (t.hw_tensor, t.f32_x) {
        (true, false) => NATIVE_TENSOR_SCALE,
        (true, true) => F32X_TENSOR_SCALE,
        (false, false) => 1.0,
        (false, true) => F32X_TENSOR_RATIO,
    };
    load.trip.tensor_flops = scale * (2 * bm * bn * bk / threads) as f64;
    load.trip.loads = x_loads + w_loads;
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    load.trip.held = (bm * bn / threads) as f64;
    Some(load)
}

fn launches(t: &TensorMmMetal, step: &Step) -> Vec<Launch> {
    let Product { m, n, k, .. } = t.product;
    let (bm, bn, _) = t.tile.block();
    let shape = Shape::grid((m.div_ceil(bm) * n.div_ceil(bn), 1), t.tile.threads());
    t.post.launch(step, &[m, n, k], shape)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find(tree, at)?;
    if product.picked.is_some()
        || product.x_form.name() != F32_FORM.name()
        || product.out_form.name() != F32_FORM.name()
    {
        return None;
    }
    let mm = matmul_node(tree, at)?;
    if tree.compute_at(mm) != Compute::Bf16 {
        return None;
    }
    let post = Post::from_product(&product, true)?;
    let hw_tensor = hw_tensor_chip(&tree.chip);
    let (m, n, k, outputs) = (product.m, product.n, product.k, product.outputs());
    let is_bf16 = product.form.name() == BF16_FORM.name();
    let deq_w = if is_bf16 {
        None
    } else {
        Some(crate::mm_metal::dequant_draft(
            product.form,
            n,
            k,
            reads[1],
        )?)
    };
    let bf_product = if is_bf16 {
        product
    } else {
        Product {
            form: BF16_FORM,
            ..product
        }
    };
    let x_node = reads[0];
    let shares = tmm_x_shares(tree, x_node, m, k);
    let mut drafts = Vec::with_capacity(5);
    let mut choice = 0usize;

    let tile_bf = Tile::pick(m, n, k, post, false, tree.units);
    if strides_fit(tile_bf, m, n, k) {
        let mut bf_reads = reads.clone();
        bf_reads[0] = Read::Draft(0);
        drafts.push(cast_draft(m, k, shares, x_node).choice(choice));
        if let Some(deq) = deq_w.clone() {
            bf_reads[1] = Read::Draft(1);
            drafts.push(deq.choice(choice));
        }
        let kernel = TensorMmMetal {
            product: bf_product.clone(),
            post,
            tile: tile_bf,
            raw_bf16: !is_bf16,
            hw_tensor,
            f32_x: false,
        };
        drafts.push(Draft::new(kernel, bf_reads, outputs).choice(choice));
        choice += 1;
    }

    // Small-K binary epilogues stay on cast + bf16_32x64.
    if shares == 1 && !(post.has_other() && k <= 512) {
        let tile_f32 = Tile::pick(m, n, k, post, true, tree.units);
        if strides_fit(tile_f32, m, n, k) {
            let mut f32_reads = reads;
            if let Some(deq) = deq_w {
                f32_reads[1] = Read::Draft(0);
                drafts.push(deq.choice(choice));
            }
            let kernel = TensorMmMetal {
                product: bf_product,
                post,
                tile: tile_f32,
                raw_bf16: !is_bf16,
                hw_tensor,
                f32_x: true,
            };
            drafts.push(Draft::new(kernel, f32_reads, outputs).choice(choice));
        }
    }

    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("tensor_mm_metal", propose, lacks = LACKS);
