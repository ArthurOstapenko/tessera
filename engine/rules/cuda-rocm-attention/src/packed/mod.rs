//! Native packed varlen FlashAttention-2 rules for CUDA and ROCm.

use crate::{LANES, needs};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, rocm_rule};
use tessera_graph::{DimName, Mask, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites;
use tessera_lower::{
    Arg, Attn, Compute, Draft, Extent, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree,
};

tessera_lower::knob_table! {
    kernel "flash_packed_cuda" as CudaTune;
    min_blocks, knob 1..=5, unset;
    full_tiles = 0, knob 0..=1;
    xpre = 0, knob 0..=1;
    q_smem = 6, knob 6..=8;
    q_smem = 7, chip "sm_121";
    wide_rows = WIDE_ROWS, knob 1..=4294967295;
}

tessera_lower::knob_table! {
    kernel "flash_packed_rocm" as RocmTune;
    waves_per_eu, knob 1..=16, unset;
}

const PACKED_KERNEL: &str = include_str!("packed_gpu.cu");
const FA2_BQ: usize = 64;
const FA2_BK: usize = 64;
const FA2_THREADS: usize = 128;
/// The widest head tile: packed CUDA, then other entries.
const FA2_MAX_DIM: [usize; 2] = [256, 128];
/// Rows where width 256 switches to the 8-warp tile.
const WIDE_ROWS: usize = 3072;

fn packed_hpad(width: usize) -> usize {
    match width {
        ..=16 => 16,
        17..=64 => 64,
        65..=80 => 80,
        81..=128 => 128,
        _ => 256,
    }
}

fn packed_entry(k: &PackedAttend) -> &'static str {
    match (k.dense, packed_hpad(k.attn.width)) {
        (false, 16) => "fa2_packed_d16",
        (false, 64) => "fa2_packed_d64",
        (false, 80) => "fa2_packed_d80",
        (false, 128) => "fa2_packed_d128",
        (false, _) if k.wide => "fa2_packed_d256_w8",
        (false, _) => "fa2_packed_d256",
        (true, 16) => "fa2_dense_d16",
        (true, 64) => "fa2_dense_d64",
        (true, 80) => "fa2_dense_d80",
        (true, _) => "fa2_dense_d128",
    }
}

tessera_device::device_module!(
    pub packed_cuda_source,
    packed_cuda_source_with = Cuda("packed.kernel", PACKED_KERNEL, crate::LOCAL; lanes = crate::LANE_COUNTS)
);
tessera_device::device_module!(pub packed_rocm_source = Rocm("packed.kernel", PACKED_KERNEL, crate::LOCAL; lanes = crate::LANE_COUNTS));

fn packed_source(k: &PackedAttend) -> Source {
    let entry = packed_entry(k);
    let bound_key = ["FA2_PACKED_MIN_BLOCKS", "FA2_PACKED_WAVES"][usize::from(k.rocm)];
    let defs = [
        k.min_blocks.map(|v| (bound_key, v)),
        k.x_bf16.then_some(("FA2_X_BF16", 1)),
        k.y_bf16.then_some(("FA2_Y_BF16", 1)),
        k.full_tiles.then_some(("FA2_FULL_TILES", 1)),
        k.xpre.then_some(("FA2_XPRE", 1)),
        (k.wide_q != 6).then_some(("FA2_WIDE_Q", k.wide_q)),
    ];
    let defs = defs.into_iter().flatten();
    if k.rocm {
        Source::rocm(cuda_prefixed(packed_rocm_source(k.lanes), defs), entry)
    } else {
        packed_cuda_source_with(k.lanes, entry, defs)
    }
}

fn packed_cuda_cap(width: usize, wide: bool, arch: &str) -> usize {
    if packed_hpad(width) == 256 {
        return if wide { 1 } else { 2 };
    }
    if width > 16 {
        return 1;
    }
    let max_threads = if matches!(arch, "sm_80" | "sm_90" | "sm_100") {
        2048
    } else {
        1536
    };
    5.min(max_threads / FA2_THREADS)
}

fn packed_bq(rocm: bool, width: usize, wide: bool) -> usize {
    match (rocm, packed_hpad(width)) {
        (true, 64 | 80 | 128) => 256,
        (false, 64 | 80 | 128) => 128,
        (false, 256) if wide => 128,
        _ => FA2_BQ,
    }
}

fn packed_bk(rocm: bool, width: usize) -> usize {
    let hpad = packed_hpad(width);
    if (rocm && hpad >= 80) || (!rocm && hpad == 256) {
        32
    } else {
        FA2_BK
    }
}

fn packed_threads(rocm: bool, width: usize, wide: bool) -> usize {
    packed_bq(rocm, width, wide) * 2
}

fn packed_smem(k: &PackedAttend) -> usize {
    let (rocm, width, wide) = (k.rocm, k.attn.width, k.wide);
    let hpad = packed_hpad(width);
    let bq = packed_bq(rocm, width, wide);
    let bk = packed_bk(rocm, width);
    let warps = packed_threads(rocm, width, wide) / LANES;
    let bounds = (bq * 2 + warps * 2) * 4;
    if rocm {
        let bufs = if hpad >= 64 { 2 } else { 1 };
        (bufs * bk * (2 * hpad + 8) * 2).max(bounds)
    } else {
        bounds + (warps * 4 + 4) * 4 + packed_kv_smem(k)
    }
}

/// CUDA K, V and spilled Q tile bytes.
fn packed_kv_smem(k: &PackedAttend) -> usize {
    let (width, x_bf16, wide) = (k.attn.width, k.x_bf16, k.wide);
    let hpad = packed_hpad(width);
    let bufs = if x_bf16 && (hpad <= 80 || (hpad == 256 && wide)) {
        2
    } else {
        1
    };
    let q_smem = if hpad >= 256 {
        let q_steps = if wide { k.wide_q } else { 7 };
        packed_threads(false, width, wide) / LANES * q_steps * LANES * 4 * 4
    } else {
        0
    };
    bufs * 2 * packed_bk(false, width) * hpad * 2 + q_smem
}

/// Native packed varlen FlashAttention-2 kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "flash_packed_rocm" } else if self.xpre { "flash_packed_cuda_xpre" } else { "flash_packed_cuda" },
    sizes = self.attn.sizes(),
    work = self.attn.seqs * self.attn.heads * self.attn.queries * self.attn.seen() * self.attn.width,
    accepts = packed_accepts,
    emits = packed_emits,
    needs = packed_needs(self),
    order = Order::PerConfig,
    source = packed_source(self),
    launches = packed_launches,
    load = packed_load,
    unproven,
)]
struct PackedAttend {
    lanes: usize,
    attn: Attn,
    scale: f32,
    rocm: bool,
    dense: bool,
    min_blocks: Option<usize>,
    wide: bool,
    wide_q: usize,
    full_tiles: bool,
    xpre: bool,
    x_bf16: bool,
    y_bf16: bool,
    strides: [usize; 3],
    offs: [usize; 3],
}

impl PackedAttend {
    /// Query rows of all sequences.
    fn rows(&self) -> usize {
        self.attn.queries * if self.dense { self.attn.seqs } else { 1 }
    }
}

fn packed_accepts(k: &PackedAttend, input: usize, form: &dyn Stored) -> bool {
    if !k.dense && input == 3 {
        form.name() == "u32"
    } else {
        crate::io_form(k.x_bf16, form)
    }
}

fn packed_emits(k: &PackedAttend, form: &dyn Stored) -> bool {
    crate::io_form(k.y_bf16 && !k.xpre, form)
}

fn packed_needs(k: &PackedAttend) -> Needs {
    let bf16 = !k.rocm && (k.x_bf16 || k.y_bf16);
    let total = packed_smem(k);
    let dynamic = match !k.rocm && packed_hpad(k.attn.width) == 256 && k.wide {
        true => packed_kv_smem(k),
        false => 0,
    };
    Needs {
        tile: k.rocm,
        fp16_tile: !k.rocm && !bf16,
        bf16_tile: bf16,
        mxfp8_tile: k.xpre,
        dynamic_shared: dynamic,
        ..needs(
            if k.rocm { Backend::Rocm } else { Backend::Cuda },
            total - dynamic,
            packed_threads(k.rocm, k.attn.width, k.wide),
        )
    }
}

fn packed_load(k: &PackedAttend, len: usize) -> Option<Load> {
    let a = &k.attn;
    let bq = packed_bq(k.rocm, a.width, k.wide);
    let threads = packed_threads(k.rocm, a.width, k.wide);
    let blocks = k.rows().div_ceil(bq);
    let groups = blocks * a.heads;
    let seen = a.seen().max(1);
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let y_w = if k.y_bf16 && !k.xpre { 2 } else { 4 };
    let q_bytes = (x_w * a.heads * a.queries * a.width) as f64;
    let kv_waves = if !k.rocm && a.width >= 256 {
        blocks.min(4)
    } else {
        blocks
    };
    let kv_bytes = (x_w * seen * a.kv_heads * a.width * kv_waves) as f64;
    let bk = packed_bk(k.rocm, a.width);
    let mut load = Load {
        threads: groups * threads,
        group: threads,
        trips: seen.div_ceil(bk) as f64,
        reads: vec![q_bytes, kv_bytes, kv_bytes],
        written: (y_w * len) as f64,
        flight: 1024.0,
        group_bytes: if packed_hpad(a.width) == 256 {
            packed_smem(k) as f64
        } else {
            0.0
        },
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    if !k.rocm && a.width >= 256 {
        load.trip.held = 255.0;
        load.trip.bf16_flops = (4 * bq * bk * a.width) as f64 / threads as f64;
    }
    Some(load)
}

fn packed_launches(k: &PackedAttend, step: &Step) -> Vec<Launch> {
    let a = &k.attn;
    let total_rows = k.rows();
    let bq = packed_bq(k.rocm, a.width, k.wide);
    let shape = Shape::Grid {
        across: a.heads,
        down: total_rows.div_ceil(bq),
        threads: packed_threads(k.rocm, a.width, k.wide),
    };
    let mut args: Vec<Arg> = if k.dense {
        (0..3).map(|i| step.read(i)).collect()
    } else {
        (0..4).map(|i| step.read(i)).collect()
    };
    args.extend([step.out(), Arg::value(&k.scale), Arg::count(total_rows)]);
    if k.dense {
        args.push(Arg::count(a.queries));
    }
    args.extend([
        Arg::count(a.heads),
        Arg::count(a.kv_heads),
        Arg::count(a.width),
        Arg::count(usize::from(a.mask.causal())),
    ]);
    for i in 0..3 {
        args.push(Arg::count(k.strides[i]));
        args.push(Arg::count(k.offs[i]));
    }
    vec![Launch { args, shape }]
}

fn check_packed(
    tree: &Tree,
    at: T,
    rocm: bool,
    xpre: Option<[usize; 3]>,
) -> Option<Result<Vec<Draft>, String>> {
    let site: sites::Attend = tree.site(at)?;
    let a = site.sizes;
    let dense = match site.packed {
        Some(_) => false,
        None => {
            if site.rows.is_some()
                || !matches!(a.mask, Mask::Causal | Mask::Bidirectional)
                || a.keys != Extent::Fixed(a.queries)
                || a.seqs == 0
            {
                return None;
            }
            true
        }
    };
    let total_rows = if dense { a.seqs * a.queries } else { a.queries };
    let q_name = site.q_form.name();
    let x_bf16 = match (q_name, a.k_form.name(), a.v_form.name()) {
        ("f32", "f32", "f32") => false,
        ("bf16", "bf16", "bf16") => true,
        _ => return Some(Err("packed fa2 requires matching f32 or bf16 qkv".into())),
    };
    if !x_bf16 && tree.compute_at(at) != Compute::Bf16 {
        return Some(Err("packed fa2 rounds f32 qkv to f16 under exact compute".into()));
    }
    let y_bf16 = match a.out_form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return Some(Err("packed fa2 requires f32 or bf16 out".into())),
    };
    // Dense entries stop at width 128.
    let max_dim = FA2_MAX_DIM[usize::from(rocm || dense)];
    if a.width == 0 || a.width > max_dim || !a.width.is_multiple_of(8) {
        return Some(Err(format!(
            "head width {} (requires 8..={max_dim}, multiple of 8)",
            a.width
        )));
    }
    if total_rows == 0 || a.kv_heads == 0 || !a.heads.is_multiple_of(a.kv_heads) {
        return Some(Err("packed fa2 requires positive rows and valid gqa".into()));
    }
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(total_rows as u64),
        chip: &tree.chip,
    };
    let tune = CudaTune::at(&tree.knobs, target);
    let wide = !rocm && a.width == 256 && a.queries >= tune.wide_rows();
    let d256 = wide && x_bf16 && !a.mask.causal();
    if let Some([m, k, _]) = xpre
        && (!d256 || !y_bf16 || m != a.queries || k != a.heads * a.width || tune.xpre() == 0)
    {
        return None;
    }
    let min_blocks = if rocm {
        RocmTune::at(&tree.knobs, target).waves_per_eu()
    } else {
        let cap = packed_cuda_cap(a.width, wide, &tree.chip);
        tune.min_blocks().map(|v| v.min(cap))
    };
    let qw = a.heads * a.width;
    let kvw = a.kv_heads * a.width;
    let peel = |t, w| sites::peel_row_slice(tree, t, total_rows, w, 8).unwrap_or((t, w, 0));
    let (q, qs, qo) = peel(site.q, qw);
    let (k, ks, ko) = peel(site.k, kvw);
    let (v, vs, vo) = peel(site.v, kvw);
    let full_tiles = d256 && tune.full_tiles() == 1;
    let packed = full_tiles && xpre.is_some();
    let wide_q = if packed { tune.q_smem() } else { 6 };
    let kernel = PackedAttend {
        lanes: tree.lanes,
        attn: a,
        scale: site.scale,
        rocm,
        dense,
        min_blocks,
        wide,
        wide_q,
        full_tiles,
        xpre: xpre.is_some(),
        x_bf16,
        y_bf16,
        strides: [qs, ks, vs],
        offs: [qo, ko, vo],
    };
    let len = xpre.map_or(total_rows * a.heads * a.width, |[.., len]| len);
    let reads = [Some(q), Some(k), Some(v), site.packed];
    Some(Ok(vec![Draft::new(kernel, reads.into_iter().flatten(), len)]))
}

fn check_cuda(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_packed(tree, at, false, None)
}

fn check_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_packed(tree, at, true, None)
}

/// Packed CUDA attention ways that write `o` tiles.
pub fn packed_o_ways(tree: &Tree, attn: T, mkl: [usize; 3]) -> Option<Vec<Vec<Draft>>> {
    Some(vec![check_packed(tree, attn, false, Some(mkl))?.ok()?])
}

cuda_rule!("flash_packed_cuda", check = check_cuda);
rocm_rule!("flash_packed_rocm", check = check_rocm);
