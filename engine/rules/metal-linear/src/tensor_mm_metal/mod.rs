//! Metal 4 tensor-op (`matmul2d`) dense BF16 prefill matmul.

use crate::post::Post;
use crate::tiled_metal::matmul_node;
use tessera_graph::Order;
use tessera_linear::Product;
use tessera_lower::form::{ActDtype, BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Backend, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Tree, plan_target, sites,
};

tessera_lower::knob_table! {
    kernel "tensor_mm_metal";
    tile_mode = 0, knob 0..=3;
    a8, knob 0..=1, unset;
    a8_min_k = 1024, knob 64..=16384;
    a8_min_n = 256, knob 64..=8192;
    a8_min_rows = 256, knob 64..=8192;
}

const QUANT_THREADS: usize = 256;
const I8_MAX_K: usize = (i32::MAX as usize) / (127 * 127);
const I8_TENSOR_SCALE: f64 = NATIVE_TENSOR_SCALE * 0.50;

const BLOCK_64X128: (usize, usize, usize) = (64, 128, 64);
const BLOCK_128X64: (usize, usize, usize) = (128, 64, 64);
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
    T128x64,
}

impl Tile {
    fn pick_i8([m, n, k]: [usize; 3], post: Post, mode: usize) -> Self {
        if post.has_other() && k <= 512 {
            return Self::T32x64;
        }
        if mode == 1 && m >= BLOCK_64X64.0 && n >= BLOCK_64X64.1 {
            return Self::T64x64;
        }
        if mode == 2 && m >= BLOCK_64X128.0 && n >= BLOCK_64X128.1 {
            return Self::T64x128;
        }
        if mode == 3 && m >= BLOCK_128X64.0 && n >= BLOCK_128X64.1 {
            return Self::T128x64;
        }
        if m >= BLOCK_128X64.0
            && n >= BLOCK_128X64.1
            && m.div_ceil(BLOCK_128X64.0) * n.div_ceil(BLOCK_128X64.1) >= 384
        {
            return Self::T128x64;
        }
        if m >= BLOCK_64X64.0 && n >= BLOCK_64X64.1 {
            Self::T64x64
        } else {
            Self::T32x64
        }
    }

    fn pick([m, n, k]: [usize; 3], post: Post, f32_x: bool, units: usize, mode: usize) -> Self {
        // Small-K binary epilogues peak on 32x64 sg2.
        if post.has_other() && k <= 512 {
            return Self::T32x64;
        }
        if mode == 1 && m >= BLOCK_64X64.0 && n >= BLOCK_64X64.1 {
            return Self::T64x64;
        }
        if mode == 2 && m >= BLOCK_64X128.0 && n >= BLOCK_64X128.1 {
            return Self::T64x128;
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
            Self::T128x64 => BLOCK_128X64,
        }
    }

    fn threads(self) -> usize {
        match self {
            Self::T32x64 => THREADS_2SG,
            Self::T64x64 | Self::T64x128 | Self::T128x64 => THREADS_4SG,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum OpMode {
    Bf16,
    F32X,
    I8,
}

/// MSL 4.0 `matmul2d` prefill matmul.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed(if self.mode == OpMode::I8 {
        "tensor_mm_metal_i8"
    } else {
        "tensor_mm_metal"
    }),
    sizes = self.product.sizes(),
    work = self.product.work(),
    guess = GUESS,
    accepts = (self.mode == OpMode::I8 && input <= 1 && form.name() == "f32")
        || (self.raw_bf16 && input == 1 && form.name() == "f32")
        || self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = needs(self),
    order = Order::PerConfig,
    source = source(self),
    launches = launches,
    load = load,
    load_key = self.product.key_with((self.post, self.tile, self.raw_bf16, self.hw_tensor, self.mode)),
)]
struct TensorMmMetal {
    product: Product,
    post: Post,
    tile: Tile,
    raw_bf16: bool,
    hw_tensor: bool,
    mode: OpMode,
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

/// Quantizes F32 activations to row-scaled int8 for W8A8 INT8 `matmul2d`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tmm_quant_x_i8",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS,
    accepts = form.name() == "f32",
    emits = tessera_linear::f32_only,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(QUANT_THREADS, 32) },
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "tmm_quant_x_i8"),
    launches = qx_launches,
    load = qx_load,
    load_key = tessera_lower::load_key((self.m, self.k, self.shares)),
    shared,
)]
struct TmmQuantXI8 {
    m: usize,
    k: usize,
    shares: usize,
}

fn qx_load(c: &TmmQuantXI8, _: usize) -> Option<Load> {
    let shares = c.shares.max(1) as f64;
    let passes = if c.k <= 8192 { 1.0 } else { 2.0 };
    Some(Load {
        threads: (c.m * QUANT_THREADS).div_ceil(c.shares.max(1)),
        group: QUANT_THREADS,
        trips: (c.k.div_ceil(QUANT_THREADS * 4) as f64) * passes / shares,
        reads: vec![(4 * c.m * c.k) as f64 * passes / shares],
        written: (c.m * c.k + 4 * c.m) as f64 / shares,
        flight: 512.0,
        group_bytes: 32.0,
        ..Load::default()
    })
}

fn qx_launches(c: &TmmQuantXI8, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((1, c.m), QUANT_THREADS);
    let args = vec![step.read(0), step.out(), Arg::count(c.m), Arg::count(c.k)];
    vec![Launch { args, shape }]
}

/// Dequantizes/quantizes MXFP8 or BF16 weights to row-scaled int8.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.mxfp8 { "tmm_deq_mxfp8_i8" } else { "tmm_quant_bf16_i8" },
    sizes = [self.n, self.k],
    work = self.n * self.k,
    guess = GUESS,
    accepts = form.name() == if self.mxfp8 { "mxfp8" } else { "bf16" },
    emits = tessera_linear::f32_only,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(QUANT_THREADS, if self.mxfp8 { 544 } else { 32 }) },
    order = Order::PerConfig,
    source = Source::metal(SOURCE, if self.mxfp8 { "tmm_deq_mxfp8_i8" } else { "tmm_quant_bf16_i8" }),
    launches = qw_launches,
    load = qw_load,
    load_key = tessera_lower::load_key((self.n, self.k, self.mxfp8)),
)]
struct TmmQuantWI8 {
    n: usize,
    k: usize,
    mxfp8: bool,
}

fn qw_load(c: &TmmQuantWI8, _: usize) -> Option<Load> {
    let passes = if c.k <= 8192 { 1.0 } else { 2.0 };
    let w_bytes = if c.mxfp8 {
        c.n * (c.k / 32) * 33
    } else {
        2 * c.n * c.k
    };
    Some(Load {
        threads: c.n * QUANT_THREADS,
        group: QUANT_THREADS,
        trips: (c.k.div_ceil(QUANT_THREADS * 4) as f64) * passes,
        reads: vec![w_bytes as f64 * passes],
        written: (c.n * c.k + 4 * c.n) as f64,
        flight: 512.0,
        group_bytes: if c.mxfp8 { 544.0 } else { 32.0 },
        ..Load::default()
    })
}

fn qw_launches(c: &TmmQuantWI8, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((1, c.n), QUANT_THREADS);
    let args = vec![step.read(0), step.out(), Arg::count(c.n), Arg::count(c.k)];
    vec![Launch { args, shape }]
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
    let entry = match (k.mode, k.tile) {
        (OpMode::Bf16, Tile::T64x128) => "tmm_bf16_64x128",
        (OpMode::Bf16, Tile::T64x64) => "tmm_bf16_64x64",
        (OpMode::Bf16, Tile::T32x64) => "tmm_bf16_32x64",
        (OpMode::F32X, Tile::T64x128) => "tmm_f32x_64x128",
        (OpMode::F32X, Tile::T64x64) => "tmm_f32x_64x64",
        (OpMode::F32X, Tile::T32x64) => "tmm_f32x_32x64",
        (OpMode::I8, Tile::T32x64) => "tmm_i8_32x64",
        (OpMode::I8, Tile::T64x64) => "tmm_i8_64x64",
        (OpMode::I8, Tile::T64x128) => "tmm_i8_64x128",
        (OpMode::I8, Tile::T128x64) => "tmm_i8_128x64",
        (OpMode::Bf16, Tile::T128x64) => "tmm_bf16_64x64",
        (OpMode::F32X, Tile::T128x64) => "tmm_f32x_64x64",
    };
    Source::metal(SOURCE, entry)
}

fn needs(k: &TensorMmMetal) -> Needs {
    let group_mem = if k.mode == OpMode::I8 {
        let (bm, bn, _) = k.tile.block();
        (bm + bn) * 4
    } else {
        0
    };
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(k.tile.threads(), group_mem)
    }
}

fn load(t: &TensorMmMetal, _: usize) -> Option<Load> {
    let Product { m, n, k, .. } = t.product;
    let (bm, bn, bk) = t.tile.block();
    let threads = t.tile.threads();
    let (gm, gn) = (m.div_ceil(bm), n.div_ceil(bn));
    let band = if n >= 2 * m { gm } else { BAND.min(gm) };
    let is_i8 = t.mode == OpMode::I8;
    let x_bytes = match t.mode {
        OpMode::I8 => 1,
        OpMode::Bf16 => 2,
        OpMode::F32X => 4,
    };
    let w_bytes = if is_i8 { 1 } else { 2 };
    let mut reads = vec![(x_bytes * m * k + if is_i8 { 4 * m } else { 0 }) as f64];
    reads.extend(
        (0..gm.div_ceil(band)).map(|_| (w_bytes * n * k + if is_i8 { 4 * n } else { 0 }) as f64),
    );
    if t.post.has_other() {
        reads.push((4 * m * n) as f64);
    }
    let loads = ((x_bytes * bm + w_bytes * bn) * bk) as f64 / (16 * threads) as f64;
    let mut load = Load {
        threads: gm * gn * threads,
        group: threads,
        trips: k.div_ceil(bk) as f64,
        reads,
        written: (4 * m * n) as f64,
        flight: 512.0,
        group_bytes: if is_i8 { ((bm + bn) * 4) as f64 } else { 0.0 },
        ..Load::default()
    };
    let scale = match (t.hw_tensor, t.mode) {
        (true, OpMode::Bf16) => NATIVE_TENSOR_SCALE,
        (true, OpMode::F32X) => F32X_TENSOR_SCALE,
        (true, OpMode::I8) => I8_TENSOR_SCALE,
        (false, OpMode::Bf16) => 1.0,
        (false, OpMode::F32X) => F32X_TENSOR_RATIO,
        (false, OpMode::I8) => 0.75,
    };
    load.trip.tensor_flops = scale * (2 * bm * bn * bk / threads) as f64;
    load.trip.loads = loads;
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
    let is_mxfp8 = product.form.name() == "mxfp8";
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
    let tune = Tune::at(&tree.knobs, plan_target(tree, m));
    let tile_mode = tune.tile_mode();
    let a8_on = tune
        .a8()
        .unwrap_or(usize::from(tree.act_dtypes.dense == ActDtype::Int8))
        != 0;
    let mut drafts = Vec::with_capacity(8);
    let mut choice = 0usize;

    let i8_form = is_bf16 || is_mxfp8;
    if a8_on
        && i8_form
        && k.is_multiple_of(32)
        && m >= tune.a8_min_rows()
        && n >= tune.a8_min_n()
        && k >= tune.a8_min_k()
        && k <= I8_MAX_K
    {
        let tile_i8 = Tile::pick_i8([m, n, k], post, tile_mode);
        if strides_fit(tile_i8, m, n, k) {
            let mut i8_reads = reads.clone();
            i8_reads[0] = Read::Draft(0);
            i8_reads[1] = Read::Draft(1);
            let qx = TmmQuantXI8 { m, k, shares };
            let qw = TmmQuantWI8 {
                n,
                k,
                mxfp8: !is_bf16,
            };
            drafts.push(Draft::new(qx, [x_node], (m * k) / 4 + m).choice(choice));
            drafts.push(Draft::new(qw, [reads[1]], (n * k) / 4 + n).choice(choice));
            let kernel = TensorMmMetal {
                product: bf_product,
                post,
                tile: tile_i8,
                raw_bf16: false,
                hw_tensor,
                mode: OpMode::I8,
            };
            drafts.push(Draft::new(kernel, i8_reads, outputs).choice(choice));
            return Some(drafts);
        }
    }

    let tile_bf = Tile::pick([m, n, k], post, false, tree.units, tile_mode);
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
            mode: OpMode::Bf16,
        };
        drafts.push(Draft::new(kernel, bf_reads, outputs).choice(choice));
        choice += 1;
    }

    // Small-K binary epilogues stay on cast + bf16_32x64.
    if shares == 1 && !(post.has_other() && k <= 512) {
        let tile_f32 = Tile::pick([m, n, k], post, true, tree.units, tile_mode);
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
                mode: OpMode::F32X,
            };
            drafts.push(Draft::new(kernel, f32_reads, outputs).choice(choice));
        }
    }

    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("tensor_mm_metal", propose, lacks = LACKS);
