//! Streaming BF16 and MXFP8 Tensor-Core small-batch matmul rule.

use crate::epi::{has_bias2, has_other, r64_ks};
use crate::{Backend, f32_only, io_defs, needs};
use tessera_device::epilogue::{self, EPI_BIAS_ADD, EPI_GELU, EPI_GELU_TANH};
use tessera_linear::io::{
    RocmSource, epi_accepts, pick_divisor, push_epi_reads, weight_x_accepts, x_accepts,
};
use tessera_linear::{Epi, MatmulBase, MmDims, check_mm_base_with, match_cuda_site, match_mm_site};
mod multi;
mod mx8;
mod norm;
mod reduce;

pub(crate) use mx8::propose_mm_mx8;
use mx8::{MxIo, Mxfp8Reduce};
use reduce::FastMmReduce;
pub use reduce::mm_draft;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree};

const LINEAR: &str = include_str!("linear.cu");
const BF16: &str = include_str!("bf16.cu");
const INT4: &str = include_str!("int4.cu");
const MX8: &str = include_str!("mx8.cu");
pub(super) const MX64_SMEM: usize = (64 * 140 + 64 * 36 + 64) * 4;
pub(super) const MX64_DBUF_SMEM: usize = (2 * 64 * 68 + 2 * 64 * 36 + 2 * 64) * 4;

tessera_device::device_module!(pub(crate) linear_source, linear_source_with = Cuda("linear.kernel", LINEAR, crate::LOCAL));
tessera_device::device_module!(pub(crate) bf16_source, bf16_source_with = Cuda("bf16_mm.kernel", BF16, crate::LOCAL));
tessera_device::device_module!(pub(crate) int4_source, int4_source_with = Cuda("int4.kernel", INT4, crate::LOCAL));
tessera_device::device_module!(pub(crate) mx8_source, mx8_source_with = Cuda("mx8.kernel", MX8, crate::LOCAL));

#[cfg(test)]
tessera_device::device_module!(pub(crate) hip_source = Rocm("linear.kernel", LINEAR, crate::LOCAL));

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum MmKind {
    Bf16,
    Bf16Split,
    Bf16SplitK,
    Bf16Tall,
    Bf16TallSplit,
    Bf16Wide,
    Bf16Big,
    Mxfp8,
    Mxfp8Split,
    Mxfp8Wide,
    Mxfp8WideSplit,
    Mxfp8Mid,
    Mxfp8MidSplit,
    Mxfp8Tall,
    Mxfp8TallSplit,
    Mxfp8TallDbuf,
    Mxfp8TallDbufSplit,
    Int4,
    Int4Split,
    Int4Wide,
    Int4WideSplit,
    Int4Tall,
    Int4TallSplit,
    F32Narrow,
}

impl MmKind {
    fn name(self) -> &'static str {
        use MmKind::*;
        match self {
            Bf16 | Bf16Split | Bf16Tall | Bf16Wide | Bf16Big => "fast_mm_bf16",
            Bf16SplitK | Bf16TallSplit => "fast_mm_bf16_sk",
            Mxfp8 | Mxfp8Wide | Mxfp8Mid | Mxfp8Tall | Mxfp8TallDbuf => "fast_mm_mxfp8",
            Mxfp8Split | Mxfp8WideSplit | Mxfp8MidSplit | Mxfp8TallSplit | Mxfp8TallDbufSplit => {
                "fast_mm_mxfp8_sk"
            }
            Int4 | Int4Wide | Int4Tall => "fast_mm_int4",
            Int4Split | Int4WideSplit | Int4TallSplit => "fast_mm_int4_sk",
            F32Narrow => "fast_mm_f32",
        }
    }

    fn entry(self) -> &'static str {
        use MmKind::*;
        match self {
            Bf16 => "tessera_mm_bf16",
            Bf16Split => "tessera_mm_bf16_ks2",
            Bf16SplitK => "tessera_mm_bf16_sk",
            Bf16Tall => "tessera_mm_bf64",
            Bf16TallSplit => "tessera_mm_bf64_sk",
            Bf16Wide => "tessera_mm_bf128",
            Bf16Big => "tessera_mm_bf128x128",
            Mxfp8 => "tessera_mm_mxfp8_r8",
            Mxfp8Split => "tessera_mm_mxfp8_r8_sk",
            Mxfp8Wide => "tessera_mm_mxfp8_r16",
            Mxfp8WideSplit => "tessera_mm_mxfp8_r16_sk",
            Mxfp8Mid => "tessera_mm_mxfp8_r32",
            Mxfp8MidSplit => "tessera_mm_mxfp8_r32_sk",
            Mxfp8Tall => "tessera_mm_mxfp8_r64",
            Mxfp8TallSplit => "tessera_mm_mxfp8_r64_sk",
            Mxfp8TallDbuf => "tessera_mm_mxfp8_r64_dbuf",
            Mxfp8TallDbufSplit => "tessera_mm_mxfp8_r64_dbuf_sk",
            Int4 => "tessera_mm_int4_r8",
            Int4Split => "tessera_mm_int4_r8_sk",
            Int4Wide => "tessera_mm_int4_r16",
            Int4WideSplit => "tessera_mm_int4_r16_sk",
            Int4Tall => "tessera_mm_int4_r64",
            Int4TallSplit => "tessera_mm_int4_r64_sk",
            F32Narrow => "tessera_mm_f32_narrow",
        }
    }

    fn in_bf16_mm(self) -> bool {
        use MmKind::*;
        matches!(self, Bf16Tall | Bf16TallSplit | Bf16Wide | Bf16Big)
    }

    fn takes_bias2(self) -> bool {
        use MmKind::*;
        self.in_bf16_mm()
            || matches!(
                self,
                Int4 | Int4Split | Int4Wide | Int4WideSplit | Int4Tall | Int4TallSplit
            )
    }

    fn source(self, blk: Option<u32>, io: [bool; 3], dbuf: bool) -> tessera_lower::Source {
        let [xb, yb, ob] = io;
        if self.in_bf16_mm() {
            return bf16_source_with(self.entry(), io_defs(None, xb, yb, ob));
        }
        let Some(def) = mm_blk_def(self) else {
            return int4_source_with(self.entry(), io_defs(None, xb, yb, ob));
        };
        let mut defs = io_defs(blk.map(|v| (def, v as usize)), xb, yb, ob);
        if dbuf && def.starts_with("MM_MX_R") && self.threads() == 128 {
            defs.push(("MM_MX_DBUF", 1));
        }
        linear_source_with(self.entry(), defs)
    }

    fn threads(self) -> usize {
        use MmKind::*;
        match self {
            Bf16Tall | Bf16TallSplit | Bf16Wide | Bf16Big | Mxfp8Tall | Mxfp8TallSplit
            | Mxfp8TallDbuf | Mxfp8TallDbufSplit | Int4Tall | Int4TallSplit | F32Narrow => 256,
            _ => 128,
        }
    }

    fn smem(self, x_bf16: bool, dbuf: bool) -> usize {
        use MmKind::*;
        let xp = if x_bf16 { 1 } else { 2 };
        let mx = if dbuf { 2 } else { 1 } * 16 * 140 * 4;
        match self {
            Bf16 => ((xp * 16 * 36 + 4 * 8 * 36) * 4).max(16 * 132 * 4),
            Bf16Split | Bf16SplitK => (xp * 2 * 16 * 36 + 4 * 8 * 36) * 4,
            Bf16Tall | Bf16TallSplit => (2 * (64 + 64) * 32) * 4,
            Bf16Wide => (2 * (128 + 64) * 32) * 4,
            Bf16Big => (3 * (128 + 128) * 16) * 4,
            Mxfp8 | Mxfp8Wide | Mxfp8Mid => mx,
            Mxfp8Split | Mxfp8WideSplit | Mxfp8MidSplit => mx + 16,
            Mxfp8Tall => MX64_SMEM,
            Mxfp8TallSplit => MX64_SMEM + 16,
            Mxfp8TallDbuf | Mxfp8TallDbufSplit => 0,
            Int4 | Int4Split | Int4Wide | Int4WideSplit => 16 * 76 * 4,
            Int4Tall | Int4TallSplit => (128 * 36 + 2 * 64 * 32) * 4,
            F32Narrow => 8 * 16 * 4,
        }
    }

    fn dynamic_smem(self) -> usize {
        match self {
            MmKind::Mxfp8TallDbuf | MmKind::Mxfp8TallDbufSplit => MX64_DBUF_SMEM,
            _ => 0,
        }
    }

    fn needs_mxfp8_tile(self) -> bool {
        matches!(self, MmKind::Mxfp8TallDbuf | MmKind::Mxfp8TallDbufSplit)
    }

    pub(super) fn fallback_r64(self) -> Option<Self> {
        use MmKind::*;
        match self {
            Bf16Big => Some(Bf16Tall),
            Mxfp8TallDbuf => Some(Mxfp8Tall),
            Mxfp8TallDbufSplit => Some(Mxfp8TallSplit),
            _ => None,
        }
    }

    fn grid(self, m: usize, n: usize, k: usize, ks: usize) -> (usize, usize) {
        use MmKind::*;
        match self {
            Bf16 => (
                if k.is_multiple_of(256) {
                    n / 16
                } else {
                    n / 32
                },
                m.div_ceil(16),
            ),
            Bf16Split => (n.div_ceil(16), m.div_ceil(16)),
            Bf16SplitK => (n.div_ceil(16) * ks, m.div_ceil(16)),
            Mxfp8Wide | Int4Wide => (n / 16, m.div_ceil(16)),
            Mxfp8WideSplit | Int4WideSplit => ((n / 16) * ks, m.div_ceil(16)),
            Mxfp8Mid => (n / 16, m.div_ceil(32)),
            Mxfp8MidSplit => ((n / 16) * ks, m.div_ceil(32)),
            Bf16Wide => (n.div_ceil(128), m.div_ceil(64)),
            Bf16Big => (n.div_ceil(128), m.div_ceil(128)),
            Bf16Tall | Mxfp8Tall | Mxfp8TallDbuf => (n.div_ceil(64), m.div_ceil(64)),
            Bf16TallSplit | Mxfp8TallSplit | Mxfp8TallDbufSplit => {
                (n.div_ceil(64) * ks, m.div_ceil(64))
            }
            Mxfp8 | Int4 => (n / 16, 1),
            Mxfp8Split | Int4Split => ((n / 16) * ks, 1),
            Int4Tall => (n.div_ceil(128), m.div_ceil(64)),
            Int4TallSplit => (n.div_ceil(128) * ks, m.div_ceil(64)),
            F32Narrow => {
                if m <= 32 {
                    (n, m)
                } else {
                    (m, 1)
                }
            }
        }
    }

    fn step(self) -> f64 {
        use MmKind::*;
        match self {
            Bf16 | Bf16Tall | Bf16TallSplit | Bf16Wide => 64.0,
            Bf16Split | Bf16SplitK => 128.0,
            Bf16Big => 32.0,
            F32Narrow => 1024.0,
            _ => 256.0,
        }
    }

    fn min_knob(self) -> Option<(&'static str, &'static str)> {
        use MmKind::*;
        Some(match self {
            Bf16 => ("fast_mm_bf16", "min_blocks"),
            Bf16Split => ("fast_mm_bf16", "ks2_min_blocks"),
            Bf16SplitK => ("fast_mm_bf16_sk", "min_blocks"),
            F32Narrow => ("fast_mm_f32", "min_blocks"),
            Mxfp8 => ("fast_mm_mxfp8", "min_blocks"),
            Mxfp8Split => ("fast_mm_mxfp8_sk", "min_blocks"),
            Mxfp8Wide | Mxfp8Mid => ("fast_mm_mxfp8", "wide_min_blocks"),
            Mxfp8WideSplit | Mxfp8MidSplit => ("fast_mm_mxfp8_sk", "wide_min_blocks"),
            Mxfp8Tall | Mxfp8TallDbuf => ("fast_mm_mxfp8", "tall_min_blocks"),
            Mxfp8TallSplit | Mxfp8TallDbufSplit => ("fast_mm_mxfp8_sk", "tall_min_blocks"),
            _ => return None,
        })
    }

    fn is_split(self) -> bool {
        use MmKind::*;
        matches!(
            self,
            Bf16SplitK
                | Bf16TallSplit
                | Mxfp8Split
                | Mxfp8WideSplit
                | Mxfp8MidSplit
                | Mxfp8TallSplit
                | Mxfp8TallDbufSplit
                | Int4Split
                | Int4WideSplit
                | Int4TallSplit
        )
    }

    fn is_fused_split(self) -> bool {
        use MmKind::*;
        matches!(self, Mxfp8Split | Mxfp8WideSplit | Mxfp8MidSplit)
    }
}

tessera_lower::knob!("fast_mm_bf16", "split_groups", 0, 2048);
tessera_lower::knob!("fast_mm_bf16", "target_groups", 1, 2048);
tessera_lower::knob!("fast_mm_bf16", "min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_bf16", "ks2_min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_bf16_sk", "splits", 1, 16);
tessera_lower::knob!("fast_mm_bf16_sk", "min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_bf16_sk", "reduce_min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8", "wide_rows", 1, 8);
tessera_lower::knob!("fast_mm_mxfp8", "tall_rows", 1, 32);
tessera_lower::knob!("fast_mm_mxfp8", "target_groups", 1, 2048);
tessera_lower::knob!("fast_mm_mxfp8", "tall_min_groups", 1, 2048);
tessera_lower::knob!("fast_mm_mxfp8", "tall_target_groups", 1, 2048);
tessera_lower::knob!("fast_mm_mxfp8", "min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8", "wide_min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8", "tall_min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8_sk", "splits", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8_sk", "min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8_sk", "wide_min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8_sk", "tall_min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8_sk", "reduce_min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_int4_sk", "splits", 1, 16);
tessera_lower::knob!("fast_mm_f32", "min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8_mx8", "min_rows", 16, 512);
tessera_lower::knob!("fast_mm_mxfp8_mx8", "min_groups", 1, 2048);
tessera_lower::knob!("fast_mm_mxfp8_mx8", "target_groups", 1, 2048);
tessera_lower::knob!("fast_mm_mxfp8_mx8", "prep_min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8_mx8", "min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8_mx8_sk", "splits", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8_mx8_sk", "min_blocks", 1, 16);
tessera_lower::knob!("fast_mm_mxfp8_mx8_sk", "reduce_min_blocks", 1, 16);

fn mm_blk_def(kind: MmKind) -> Option<&'static str> {
    use MmKind::*;
    Some(match kind {
        Bf16 => "MM_BF16_BLK",
        Bf16Split => "MM_BF16_KS2_BLK",
        Bf16SplitK => "MM_BF16_SK_BLK",
        Mxfp8 => "MM_MX_R8_BLK",
        Mxfp8Split => "MM_MX_R8_SK_BLK",
        Mxfp8Wide => "MM_MX_R16_BLK",
        Mxfp8WideSplit => "MM_MX_R16_SK_BLK",
        Mxfp8Mid => "MM_MX_R32_BLK",
        Mxfp8MidSplit => "MM_MX_R32_SK_BLK",
        Mxfp8Tall => "MM_MX_R64_BLK",
        Mxfp8TallSplit => "MM_MX_R64_SK_BLK",
        Mxfp8TallDbuf => "MM_MX_R64_DBUF_BLK",
        Mxfp8TallDbufSplit => "MM_MX_R64_DBUF_SK_BLK",
        F32Narrow => "MM_F32_NARROW_BLK",
        _ => return None,
    })
}

/// The split count a rule set, fitted to `chunks`.
fn set_ks(tree: &Tree, kernel: &str, chunks: usize) -> Option<usize> {
    let want = tree.knobs.get(kernel, "splits")?;
    Some(pick_divisor(chunks, want, want))
}

fn knob(tree: &Tree, rule: &str, name: &str, default: usize) -> usize {
    tree.knobs.get(rule, name).unwrap_or(default)
}

fn bf16_ks(m: usize, n: usize, k: usize, target: usize) -> usize {
    let aligned = n.is_multiple_of(16);
    let chunks = if aligned { k / 128 } else { k / 256 };
    let base = n.div_ceil(16) * m.div_ceil(16);
    if chunks < 2 || base >= 192 {
        return 1;
    }
    let cap = if base >= 48 { 6 } else { 16 }.min(if aligned { chunks / 2 } else { chunks });
    let want = target.div_ceil(base).clamp(1, cap);
    pick_divisor(chunks, want, cap)
}

/// Streaming BF16 and MXFP8 Tensor-Core small-batch matmul.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.name(),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mm_accepts,
    emits = mm_emits,
    needs = mm_needs(self),
    order = Order::PerConfig,
    source = self.kind.source(
        self.min_blocks,
        [self.x_bf16, self.y_bf16, self.o_bf16],
        self.k.is_multiple_of(512),
    ),
    launches = mm_launches,
    shape = Shape::grid(self.kind.grid(self.m, self.n, self.k, self.ks), self.kind.threads()),
    load = mm_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.k, self.ks, self.mode, self.min_blocks, self.kind, self.form.name(),
        (self.x_bf16, self.y_bf16, self.o_bf16),
    )),
    unproven,
)]
struct FastMm {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    min_blocks: Option<u32>,
    pub(super) kind: MmKind,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
    form: &'static dyn Stored,
}

fn mm_accepts(k: &FastMm, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return epi_accepts(k.mode, input, 2, k.o_bf16, form);
    }
    weight_x_accepts(input, k.x_bf16, k.form, form)
}

fn mm_emits(k: &FastMm, form: &dyn Stored) -> bool {
    x_accepts(k.y_bf16, form)
}

fn mm_needs(k: &FastMm) -> Needs {
    Needs {
        bf16_tile: k.kind != MmKind::F32Narrow,
        mxfp8_tile: k.kind.needs_mxfp8_tile(),
        dynamic_shared: k.kind.dynamic_smem(),
        ..needs(
            Backend::Cuda,
            k.kind.smem(k.x_bf16, k.k.is_multiple_of(512)),
            k.kind.threads(),
        )
    }
}

fn mm_load(k: &FastMm, _: usize) -> Option<Load> {
    let (across, down) = k.kind.grid(k.m, k.n, k.k, k.ks);
    let groups = across * down;
    let threads = k.kind.threads();
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let passes = if k.x_bf16 { 1 } else { 2 };
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (x_elem * k.m * k.k) as f64];
    push_epi_reads(&mut reads, k.mode, k.o_bf16, k.m, k.n);
    let fused_sk = k.kind.is_fused_split();
    let out_mult = if fused_sk { 1 } else { k.ks };
    let mut load = Load {
        threads: groups * threads,
        group: threads,
        trips: k.k as f64 / (k.kind.step() * k.ks as f64),
        reads,
        written: (y_elem * out_mult * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    use MmKind::*;
    let t = &mut load.trip;
    t.fresh = 1.0;
    match k.kind {
        Bf16 => {
            (t.bf16_flops, t.loads, t.width) = ((passes * 2 * 16 * 32 * 64 / 128) as f64, 4.0, 16.0)
        }
        Bf16Split | Bf16SplitK => {
            (t.bf16_flops, t.loads, t.width) =
                ((passes * 2 * 16 * 16 * 128 / 128) as f64, 6.0, 16.0)
        }
        Bf16Big => {
            (t.bf16_flops, t.loads, t.width) = ((2 * 128 * 128 * 32 / 256) as f64, 4.0, 16.0)
        }
        Bf16Wide | Bf16Tall | Bf16TallSplit if k.kind == Bf16Wide || k.m > 64 => {
            let bn = if k.kind == Bf16Wide { 128 } else { 64 };
            (t.bf16_flops, t.loads, t.width) = ((2 * 64 * bn * 64 / 256) as f64, 6.0, 16.0);
        }
        Bf16Wide | Bf16Tall | Bf16TallSplit => {}
        Mxfp8 | Mxfp8Split | Mxfp8Wide | Mxfp8WideSplit | Mxfp8Mid | Mxfp8MidSplit => {
            mx8::mxfp8_small_load(&mut load, k.kind, k.ks, k.m, k.n, k.x_bf16);
        }
        Mxfp8Tall | Mxfp8TallSplit => {
            (t.held, t.bf16_flops, t.loads, t.width, t.float, t.e4m3) = (
                80.0,
                (2 * 64 * 64 * 256 / 256) as f64,
                20.25,
                16.0,
                128.0,
                256.0,
            );
        }
        Mxfp8TallDbuf | Mxfp8TallDbufSplit => {
            (t.held, t.bf16_flops, t.loads, t.width, t.e4m3) =
                (80.0, (2 * 64 * 64 * 256 / 256) as f64, 20.25, 16.0, 128.0);
        }
        Int4 | Int4Split => {
            (t.bf16_flops, t.loads, t.width) = ((2 * 2 * 8 * 16 * 256 / 128) as f64, 9.0, 16.0)
        }
        Int4Wide | Int4WideSplit => {
            (t.bf16_flops, t.loads, t.width) = ((2 * 2 * 16 * 16 * 256 / 128) as f64, 9.0, 16.0)
        }
        Int4Tall | Int4TallSplit => {
            (t.bf16_flops, t.loads, t.width) = ((2 * 128 * 64 * 256 / 256) as f64, 20.5, 16.0)
        }
        F32Narrow => (t.loads, t.width, t.float) = ((1 + k.n) as f64, 16.0, (4 * k.n) as f64),
    }
    Some(load)
}

fn mm_launches(k: &FastMm, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    let other = if has_other(k.mode) {
        step.read(2)
    } else {
        step.read(0)
    };
    let mut args = vec![step.read(0), step.read(1), other];
    if k.kind.takes_bias2() {
        args.push(if has_bias2(k.mode) {
            step.read(3)
        } else {
            step.read(0)
        });
    }
    args.extend([
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.mode),
    ]);
    if k.kind.is_split() {
        args.push(Arg::count(k.ks));
    }
    if k.kind.is_fused_split() {
        args.extend([step.out_at(1), step.out_at(2)]);
    }
    vec![Launch { args, shape }]
}

pub(super) struct MmSite {
    pub(super) x: T,
    pub(super) w: T,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) ks: usize,
    pub(super) kind: MmKind,
    pub(super) min_blocks: Option<u32>,
    pub(super) prep_min_blocks: Option<u32>,
    pub(super) reduce_min_blocks: Option<u32>,
    pub(super) x_bf16: bool,
    pub(super) x_mx8: bool,
    pub(super) form: &'static dyn Stored,
}

impl MmDims for MmSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

impl MmSite {
    pub(super) fn reduce_draft(&self, prev: usize, epi: Epi) -> Draft {
        let reads = [Read::Draft(prev)]
            .into_iter()
            .chain(epi.other.map(Read::Node))
            .chain(epi.bias2.map(Read::Node));
        if epi.y_mx8 || epi.o_mx8 {
            let red = Mxfp8Reduce {
                m: self.m,
                n: self.n,
                ks: self.ks,
                mode: epi.mode,
                min_blocks: self.reduce_min_blocks,
                y_io: MxIo::from_flags(epi.y_bf16, epi.y_mx8),
                o_io: MxIo::from_flags(epi.o_bf16, epi.o_mx8),
            };
            return Draft::new(red, reads, self.m * self.n);
        }
        let red = FastMmReduce {
            m: self.m,
            n: self.n,
            ks: self.ks,
            mode: epi.mode,
            rocm: RocmSource(None),
            min_blocks: self.reduce_min_blocks,
            y_bf16: epi.y_bf16,
            o_bf16: epi.o_bf16,
        };
        Draft::new(red, reads, self.m * self.n)
    }

    pub(super) fn draft(self, epi: Epi) -> Vec<Draft> {
        let ks = if self.kind.is_split() { self.ks } else { 1 };
        let fused = self.kind.is_fused_split();
        let direct = ks == 1 || fused;
        let mm = FastMm {
            m: self.m,
            n: self.n,
            k: self.k,
            ks,
            mode: if direct { epi.mode } else { 0 },
            min_blocks: self.min_blocks,
            kind: self.kind,
            x_bf16: self.x_bf16,
            y_bf16: direct && epi.y_bf16,
            o_bf16: direct && epi.o_bf16,
            form: self.form,
        };
        if !direct {
            return vec![
                Draft::new(mm, [self.x, self.w], ks * self.m * self.n),
                self.reduce_draft(0, epi),
            ];
        }
        let reads = [self.x, self.w]
            .into_iter()
            .chain(epi.other)
            .chain(epi.bias2);
        let mut d = Draft::new(mm, reads, self.m * self.n);
        if fused {
            let (_, down) = self.kind.grid(self.m, self.n, self.k, ks);
            d = d
                .scratch(ks * self.m * self.n)
                .counters((self.n / 16) * down);
        }
        vec![d]
    }
}

/// Validates a multi-row 2D matmul site or explains its rejection.
fn check_mm(tree: &Tree, mat: T, allow_mx8: bool) -> Option<Result<MmSite, String>> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        x_mx8,
        form,
    } = match check_mm_base_with(tree, mat, true, allow_mx8)? {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let split_groups = knob(tree, "fast_mm_bf16", "split_groups", 144);
    let (kind, ks) = match form.name() {
        "bf16"
            if m <= 16
                && (n.is_multiple_of(16) || (n.is_multiple_of(8) && k.is_multiple_of(256)))
                && k.is_multiple_of(128)
                && (!n.is_multiple_of(32) || (n / 32) * m.div_ceil(16) < split_groups) =>
        {
            let target = knob(tree, "fast_mm_bf16", "target_groups", 320);
            let chunks = if n.is_multiple_of(16) {
                k / 128
            } else {
                k / 256
            };
            let set = set_ks(tree, "fast_mm_bf16_sk", chunks);
            let ks = set.unwrap_or_else(|| bf16_ks(m, n, k, target));
            (
                if ks > 1 {
                    MmKind::Bf16SplitK
                } else {
                    MmKind::Bf16Split
                },
                ks,
            )
        }
        "bf16"
            if (m <= 16 || (n < 4096 && k < 8192))
                && m <= 32
                && n.is_multiple_of(32)
                && k.is_multiple_of(64) =>
        {
            (MmKind::Bf16, 1)
        }
        "bf16" if k.is_multiple_of(16) => {
            let steps = k.div_ceil(32);
            let set = set_ks(tree, "fast_mm_bf16_sk", steps);
            let ks = set.unwrap_or_else(|| r64_ks(m, n, steps));
            if ks > 1 {
                (MmKind::Bf16TallSplit, ks)
            } else if x_bf16
                && n.is_multiple_of(16)
                && m >= 256
                && n >= 256
                && m.div_ceil(128) * n.div_ceil(128) >= 48
            {
                (MmKind::Bf16Big, 1)
            } else {
                (MmKind::Bf16Tall, 1)
            }
        }
        "bf16" => {
            return Some(Err(format!("k={k} is not a multiple of 16 for bf16")));
        }
        "mxfp8" if n.is_multiple_of(16) && k.is_multiple_of(256) => {
            let set = set_ks(tree, "fast_mm_mxfp8_sk", k / 256);
            let wide_rows = knob(tree, "fast_mm_mxfp8", "wide_rows", 8);
            let tall_rows = knob(tree, "fast_mm_mxfp8", "tall_rows", 32);
            if m <= tall_rows {
                let tier = if m <= wide_rows {
                    0u8
                } else if m <= 16 {
                    1u8
                } else {
                    2u8
                };
                let target = knob(tree, "fast_mm_mxfp8", "target_groups", 144);
                let ks = set.unwrap_or_else(|| mx8::mxfp8_ks(n, k, tier > 0, target));
                let kind = match (tier, ks > 1) {
                    (0, true) => MmKind::Mxfp8Split,
                    (0, false) => MmKind::Mxfp8,
                    (1, true) => MmKind::Mxfp8WideSplit,
                    (1, false) => MmKind::Mxfp8Wide,
                    (_, true) => MmKind::Mxfp8MidSplit,
                    (_, false) => MmKind::Mxfp8Mid,
                };
                (kind, ks)
            } else {
                let min_g = knob(tree, "fast_mm_mxfp8", "tall_min_groups", 160);
                let target = knob(tree, "fast_mm_mxfp8", "tall_target_groups", 192);
                let ks = set.unwrap_or_else(|| mx8::mxfp8_tile_ks(m, n, k, 64, min_g, 64, target));
                (
                    if ks > 1 {
                        MmKind::Mxfp8TallDbufSplit
                    } else {
                        MmKind::Mxfp8TallDbuf
                    },
                    ks,
                )
            }
        }
        "mxfp8" if !n.is_multiple_of(16) => {
            return Some(Err(format!("n={n} is not a multiple of 16 for mxfp8")));
        }
        "mxfp8" => {
            return Some(Err(format!("k={k} is not a multiple of 256 for mxfp8")));
        }
        "int4_g32" if n.is_multiple_of(16) && k.is_multiple_of(256) => {
            let chunks = k / 256;
            let set = set_ks(tree, "fast_mm_int4_sk", chunks);
            if m <= 16 {
                let nb = n / 16;
                let ks = set.unwrap_or_else(|| {
                    if chunks <= 1 || nb >= 112 {
                        1
                    } else {
                        let cap = if nb >= 32 { 6 } else { 12 }.min(chunks);
                        pick_divisor(chunks, 320usize.div_ceil(nb).clamp(1, cap), cap)
                    }
                });
                let wide = m > 8;
                let kind = match (wide, ks > 1) {
                    (false, true) => MmKind::Int4Split,
                    (false, false) => MmKind::Int4,
                    (true, true) => MmKind::Int4WideSplit,
                    (true, false) => MmKind::Int4Wide,
                };
                (kind, ks)
            } else {
                let base = n.div_ceil(128) * m.div_ceil(64);
                let ks = set.unwrap_or_else(|| {
                    if chunks <= 1 || base >= 96 {
                        1
                    } else {
                        let cap = if base >= 48 { 4 } else { 12 }.min(chunks);
                        pick_divisor(chunks, 144usize.div_ceil(base).clamp(1, cap), cap)
                    }
                });
                if ks > 1 {
                    (MmKind::Int4TallSplit, ks)
                } else {
                    (MmKind::Int4Tall, 1)
                }
            }
        }
        "int4_g32" if !n.is_multiple_of(16) => {
            return Some(Err(format!("n={n} is not a multiple of 16 for int4_g32")));
        }
        "int4_g32" => {
            return Some(Err(format!("k={k} is not a multiple of 256 for int4_g32")));
        }
        "f32" if n <= 16 && k.is_multiple_of(4) && k >= 256 => (MmKind::F32Narrow, 1),
        "f32" if n <= 128 => return None,
        other => {
            return Some(Err(format!(
                "weight form {other} (supports bf16, mxfp8, int4_g32)"
            )));
        }
    };
    let min_blocks = kind
        .min_knob()
        .and_then(|(rule, name)| tree.knobs.get(rule, name))
        .map(|v| v as u32);
    let reduce_min_blocks = tree
        .knobs
        .get(kind.name(), "reduce_min_blocks")
        .map(|v| v as u32);
    Some(Ok(MmSite {
        x,
        w,
        m,
        n,
        k,
        ks,
        kind,
        min_blocks,
        prep_min_blocks: None,
        reduce_min_blocks,
        x_bf16,
        x_mx8,
        form,
    }))
}

pub(super) fn mm_site(tree: &Tree, mat: T) -> Option<MmSite> {
    check_mm(tree, mat, false)?.ok()
}

pub(super) fn mm_site_mx8(tree: &Tree, mat: T) -> Option<MmSite> {
    check_mm(tree, mat, true)?.ok()
}

pub(crate) fn propose_mm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    use MmKind::*;
    let (mut site, epi) = match_cuda_site(tree, at, mm_site)?;
    let code = epilogue::code(epi.mode);
    if matches!(
        site.kind,
        Mxfp8 | Mxfp8Split | Mxfp8Wide | Mxfp8WideSplit | Mxfp8Mid | Mxfp8MidSplit
    ) && (matches!(code, EPI_GELU_TANH | EPI_GELU | EPI_BIAS_ADD) || has_bias2(epi.mode))
    {
        return None;
    }
    if !site.kind.is_split() && !site.kind.takes_bias2() && has_bias2(epi.mode) {
        if site.form.name() != "bf16" {
            return None;
        }
        let steps = site.k.div_ceil(32);
        let ks =
            set_ks(tree, "fast_mm_bf16_sk", steps).unwrap_or_else(|| r64_ks(site.m, site.n, steps));
        (site.ks, site.min_blocks) = (ks, None);
        site.kind = if ks > 1 { Bf16TallSplit } else { Bf16Tall };
    }
    Some(site.draft(epi))
}

fn bf128_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mm_site(tree, mat)?;
    if site.form.name() != "bf16"
        || site.kind == MmKind::Bf16Big
        || !site.n.is_multiple_of(16)
        || site.m <= 64
        || site.n < if site.x_bf16 { 256 } else { 512 }
        || site.m.div_ceil(64) * site.n.div_ceil(128) < 32
    {
        return None;
    }
    site.kind = MmKind::Bf16Wide;
    site.ks = 1;
    site.min_blocks = None;
    Some(site)
}

pub(crate) fn propose_mm_bf128(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, bf128_site)?;
    Some(site.draft(epi))
}

fn propose_mm_r64_fallback(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (mut site, epi) = match_cuda_site(tree, at, mm_site)?;
    site.kind = site.kind.fallback_r64()?;
    if !site.kind.is_split() && !site.kind.takes_bias2() && has_bias2(epi.mode) {
        return None;
    }
    Some(site.draft(epi))
}

fn why_mm(tree: &Tree, at: T) -> Option<String> {
    check_mm(tree, at, false)?.err()
}

crate::cuda_rule!("fast_mm", propose_mm, why = why_mm);
crate::cuda_rule!("fast_mm_r64_fallback", propose_mm_r64_fallback);
crate::cuda_rule!("fast_mm_multi", multi::propose_mm_multi);
crate::cuda_rule!("fast_mm_multi_fallback", multi::propose_mm_multi_fallback);
crate::cuda_rule!("fast_mm_multi_mx8", multi::propose_mm_multi_mx8);
crate::cuda_rule!("fast_mm_multi_mx8_wide", multi::propose_multi_mx8_wide);
crate::cuda_rule!("fast_mm_bf128", propose_mm_bf128);
crate::cuda_rule!("fast_mm_mx8", propose_mm_mx8);
crate::cuda_rule!("fast_mm_mx8_wide", mx8::propose_mm_mx8_wide);
crate::cuda_rule!("fast_mm_mx8_r64", mx8::propose_r64_mx8);
crate::cuda_rule!("fast_mm_mx8_r64_wide", mx8::propose_r64_mx8_wide);
