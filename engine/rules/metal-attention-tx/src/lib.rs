//! Metal 4 tensor-op kernels for attention and group indexing.

use std::sync::OnceLock;
use tessera_attention::group_plan::{GroupPick, ScoreGrid, auto_batch, auto_batch_for, auto_tiles};
use tessera_lower::{Load, Needs, Ops, Source};

/// Metal 4 tensor-op entry name for compressed group indexing.
pub const GI_TX_ENTRY: &str = "gi_batch_metal_tx";
const GI_TX_METAL: &str = include_str!("group_index_tx.metal");
const MLA_SG_METAL: &str = include_str!("mla_sg.metal");
const GI_TX_PER_DOWN: usize = 32;
const GI_TX_BK: usize = 32;
const GI_TX_THREADS: usize = 256;
const GI_TX_SMEM: usize = 8_768;
const GI_TX_FLOATS_PER_UNIT: usize = 128 * 1024;

/// Compressed group-indexer scoring backend mode on Metal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GiMode {
    Gen,
    Mma,
    Tx,
}

/// Selects tensor-op, MMA, or scalar scoring mode.
pub fn gi_mode(mma: bool, g_fmt: usize, heads: usize, ratio: usize, tx_ok: bool) -> GiMode {
    let tx = mma
        && g_fmt != 0
        && tx_ok
        && matches!(heads, 16 | 32 | 64)
        && (128usize / ratio).is_multiple_of(8);
    if tx {
        GiMode::Tx
    } else if mma {
        GiMode::Mma
    } else {
        GiMode::Gen
    }
}

/// Combines `base` with Metal 4 tensor-op kernels.
fn gi_source_m4(base: &'static str) -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| format!("// tessera:safe_math\n// tessera:metal4\n{base}{GI_TX_METAL}"))
}

/// Kernel source and entry point for `mode`.
pub fn gi_source(mode: GiMode, base: &'static str) -> Source {
    if mode == GiMode::Tx {
        Source::metal(gi_source_m4(base), GI_TX_ENTRY)
    } else {
        Source::metal(base, "gi_batch_metal")
    }
}

/// Hardware requirements and threadgroup memory for `mode`.
pub fn gi_needs(mode: GiMode, threads: usize, mma_smem: usize, gen_smem: usize) -> Needs {
    match mode {
        GiMode::Tx => Needs {
            msl_bfloat: true,
            tensor_ops: true,
            ..Needs::metal(GI_TX_THREADS, GI_TX_SMEM)
        },
        GiMode::Mma => Needs::metal(threads, mma_smem),
        GiMode::Gen => Needs::metal(threads, gen_smem),
    }
}

/// Score dispatch grid parameters for `mode`.
pub fn gi_score(mode: GiMode, threads: usize) -> ScoreGrid {
    let (m, per_down, th) = match mode {
        GiMode::Tx => (0, GI_TX_PER_DOWN, GI_TX_THREADS),
        GiMode::Mma => (0, 2, threads),
        GiMode::Gen => (1, 1, threads),
    };
    ScoreGrid {
        mode: m,
        per_down,
        threads: th,
    }
}

/// Auto score batch rows for `mode`.
pub fn gi_auto_rows(mode: GiMode, rows: usize, max_groups: usize, units: usize) -> usize {
    if mode == GiMode::Tx {
        let budget = units.max(16) * GI_TX_FLOATS_PER_UNIT;
        auto_batch_for(rows, max_groups, GI_TX_PER_DOWN, budget)
    } else {
        auto_batch(rows, max_groups, 2)
    }
}

/// Auto tile-group size for `mode` and resolved `batch`.
pub fn gi_auto_tiles(mode: GiMode, max_groups: usize, batch: usize, units: usize) -> usize {
    if mode == GiMode::Tx {
        auto_tiles(max_groups, batch, GI_TX_PER_DOWN, (units * 4).max(160))
    } else {
        auto_tiles(max_groups, batch, 2, 160)
    }
}

/// Performance model for tensor-op compressed group scoring.
pub fn gi_tx_load(p: &GroupPick, g_bytes: usize, _pool_threads: usize) -> Load {
    let bx = p.score_blocks(true);
    let by = p.rows.div_ceil(GI_TX_PER_DOWN);
    let bytes = (by * p.max_groups * p.dim * g_bytes) as f64;
    let trip = Ops {
        tensor_flops: (2 * GI_TX_PER_DOWN * p.heads * GI_TX_BK * p.dim) as f64
            / GI_TX_THREADS as f64,
        ..Ops::default()
    };
    Load {
        threads: bx.max(1) * by.max(1) * GI_TX_THREADS,
        group: GI_TX_THREADS,
        trips: p.tile_groups.div_ceil(GI_TX_BK) as f64,
        trip,
        reads: vec![bytes],
        written: (p.rows * p.cand_topk * 4) as f64,
        flight: 512.0,
        ..Load::default()
    }
}

/// Combines `base` with single-simdgroup MLA tensor-op kernels.
pub fn mla_source_m4(base: &'static str) -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| format!("{base}\n{MLA_SG_METAL}"))
}

/// NoPE-512 64-head tensor-op MLA kernel tuple.
pub fn mla_nope_entry(
    kv_name: &str,
    bk32: bool,
    sg: bool,
) -> Option<(usize, usize, usize, &'static str)> {
    match kv_name {
        "bf16" if sg => Some((64, 512, 24_576, "mla_sg_nope_512_bf16")),
        "f16" if sg => Some((64, 512, 24_576, "mla_sg_nope_512_f16")),
        "fp8" if sg => Some((64, 512, 24_576, "mla_sg_nope_512_fp8")),
        "int4_512" if sg => Some((64, 512, 24_576, "mla_sg_nope_512_int4")),
        "bf16" if bk32 => Some((64, 512, 30_720, "mla_tx_nope_512_bk32_bf16")),
        "f16" if bk32 => Some((64, 512, 30_720, "mla_tx_nope_512_bk32_f16")),
        "fp8" if bk32 => Some((64, 512, 30_720, "mla_tx_nope_512_bk32_fp8")),
        "int4_512" if bk32 => Some((64, 512, 30_720, "mla_tx_nope_512_bk32_int4")),
        "bf16" => Some((64, 512, 24_576, "mla_tx_nope_512_bf16")),
        "f16" => Some((64, 512, 24_576, "mla_tx_nope_512_f16")),
        "fp8" => Some((64, 512, 24_576, "mla_tx_nope_512_fp8")),
        "int4_512" => Some((64, 512, 24_576, "mla_tx_nope_512_int4")),
        _ => None,
    }
}
