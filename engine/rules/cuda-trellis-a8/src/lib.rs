//! Int8 activation (A8) path for rotated trellis matmuls.

use tessera_device::Dense;
use tessera_device::io::{BLOCK, THREADS, cuda_needs, x_accepts};
use tessera_device::{f32_only, io_defs, sm_arch};
use tessera_graph::{DimName, Order};
use tessera_lower::form::{ActDtype, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Read, Shape, Step, T, Tree};
pub use tessera_mem::trellis::int8::{quantize, weight_code};

mod fused;
pub use fused::{FusedSpec, fused_prep_draft, norm_accepts, norm_input_slots};

/// Device code that `prefill.cu` includes for `DTR_A8` entries.
pub const A8_CUH: &str = concat!(include_str!("a8.cuh"), "\n", include_str!("a8_dense.cuh"));

/// The pmul1x-f16 and mul1-f16 codebook indices.
const PMUL1X_F16: u32 = 3;
const MUL1_F16: u32 = 5;

/// Words of one int8 tile: 8 rows, 128 inputs.
const TILE_WORDS: usize = 256;

/// The largest int8 product, weights and activations both.
const MAX_PRODUCT: usize = 127 * 127;

tessera_device::device_module!(
    a8_source,
    a8_source_with = Cuda(
        "a8_prep.kernel",
        include_str!("a8_prep.cu"),
        &[("a8.cuh", A8_CUH)]
    )
);

macro_rules! a8_knobs {
    ($($kernel:literal as $name:ident;)*) => {$(
        tessera_lower::knob_table! {
            kernel $kernel as $name;
            a8_scale = 0, knob 0..=1;
            a8_chain = 1, knob 0..=1;
            a8_fuse = 1, knob 0..=1;
            a8_fuse = 0, rows 513..=1024, chip "sm_121";
            a8_norm_min_rows = 128, knob 1..=65536;
        }
    )*};
}

a8_knobs! {
    "trellis_mma" as MmaA8;
    "trellis_turned" as TurnedA8;
}

/// Prefill entry names by tile rows, `k2`, split and `rot_out`.
macro_rules! pre_names {
    ($pfx:literal; $($k2:literal),*) => {[$(pre_names!(@nt $pfx, $k2; 4, 8, 12, 16)),*]};
    (@nt $pfx:literal, $k2:literal; $($nt:literal),*) => {[$([
        concat!($pfx, $k2, "_", $nt),
        concat!($pfx, $k2, "_", $nt, "s"),
        concat!($pfx, $k2, "_", $nt, "r"),
    ]),*]};
}

/// The int8 prefill entry for `nt` tile rows.
pub fn pre_entry(nt: usize, book: u32, k2: u32, split: bool, rot_out: bool) -> &'static str {
    const PMUL: [[[&str; 3]; 4]; 5] = pre_names!("dtr_pre_pmul_i8_k"; 3, 4, 5, 6, 8);
    const MUL1: [[[&str; 3]; 4]; 5] = pre_names!("dtr_pre_m1f_i8_k"; 4, 6, 8, 10, 12);
    let (table, widths): (&[[[&str; 3]; 4]; 5], &[u32; 5]) = match book {
        PMUL1X_F16 => (&PMUL, &[3, 4, 5, 6, 8]),
        MUL1_F16 => (&MUL1, &[4, 6, 8, 10, 12]),
        _ => panic!("unsupported A8 book {book}"),
    };
    let ki = widths.iter().position(|&v| v == k2).expect("A8 width");
    let si = usize::from(split) + 2 * usize::from(!split && rot_out);
    table[ki][nt / 4 - 1][si]
}

/// A8 mode of a dense prefill site, 0 under MXFP8.
pub fn dense_mode(tree: &Tree, mm: T, d: &Dense, mx8: bool) -> u32 {
    let rows = tree.size(DimName::Rows).unwrap_or(d.m as u64);
    let target = Target {
        rows,
        chip: &tree.chip,
    };
    let scale = if d.turned() {
        TurnedA8::at(&tree.knobs, target).a8_scale()
    } else {
        MmaA8::at(&tree.knobs, target).a8_scale()
    };
    let act = tree.act_dtypes.dense;
    let on = [usize::from(act == ActDtype::Int8), scale];
    // MXFP8 tiles need sm_120 or later.
    let mx8_tile = mx8 && act != ActDtype::Int8 && sm_arch(&tree.chip).is_some_and(|v| v >= 120);
    let ok = [
        d.turned() && !d.pre_rotated && !mx8_tile,
        tree.compute_at(mm) == Compute::Bf16,
    ];
    mode_for(on, &tree.chip, [d.k2, d.book], ok, d.k, true)
}

/// Largest `k / 128` handled in one register-buffered token-scale pass.
pub const MAX_SINGLE_NBLK: usize = 16;

/// Whether A8 epilogue and chain fusion is enabled.
pub fn chain_enabled(tree: &Tree, m: usize) -> bool {
    let rows = tree.size(DimName::Rows).unwrap_or(m as u64);
    TurnedA8::at(
        &tree.knobs,
        Target {
            rows,
            chip: &tree.chip,
        },
    )
    .a8_chain()
        != 0
}

/// Fused A8 prep toggle and minimum rows for norm absorption.
pub fn fuse_cfg(tree: &Tree, m: usize) -> (bool, usize) {
    let rows = tree.size(DimName::Rows).unwrap_or(m as u64);
    let target = Target {
        rows,
        chip: &tree.chip,
    };
    let t = TurnedA8::at(&tree.knobs, target);
    let user_set = tree
        .knobs
        .lookup_at("trellis_turned", "a8_fuse", &target)
        .is_some();
    let token_big = !user_set && t.a8_scale() == 0 && rows > 512 && tree.chip.starts_with("sm_121");
    (t.a8_fuse() != 0 && !token_big, t.a8_norm_min_rows())
}

/// Output byte threshold above which `a8_prep` streams stores past L2.
pub(crate) const STREAM_BYTES: usize = 20 << 20;

/// Input byte threshold for streaming `x` loads past L2.
pub(crate) const EVICT_X_BYTES: usize = 12 << 20;

/// Int8 prep draft, or `plain` when A8 is off.
pub fn prep_or(
    d: &Dense,
    mode: u32,
    min_blocks: Option<u32>,
    reads: Vec<Read>,
    plain: impl FnOnce(Vec<Read>) -> Draft,
) -> Draft {
    if mode == 0 {
        return plain(reads);
    }
    let (m, k, x_bf16) = (d.m, d.k, d.x_bf16);
    let single = mode == 1 && (k / BLOCK) <= MAX_SINGLE_NBLK;
    let stream_out = m.saturating_mul(k) >= STREAM_BYTES;
    let x_bytes = m
        .saturating_mul(k)
        .saturating_mul(if x_bf16 { 2 } else { 4 });
    let evict_x = x_bytes >= EVICT_X_BYTES;
    let prep = A8Prep {
        m,
        k,
        mode,
        x_bf16,
        min_blocks,
        single,
        stream_out,
        evict_x,
    };
    Draft::new(prep, reads, xpre_len(m, k, mode, single))
}

/// A8 mode (pmul1x-f16): 0 off, 1 token, 2 block.
pub fn mode(on: [usize; 2], chip: &str, form: [u32; 2], ok: [bool; 2], k: usize) -> u32 {
    mode_for(on, chip, form, ok, k, false)
}

fn mode_for(
    [on, block]: [usize; 2],
    chip: &str,
    [k2, book]: [u32; 2],
    [turned, bf16]: [bool; 2],
    k: usize,
    allow_mul1: bool,
) -> u32 {
    // Token scales hold one int32 sum over all of `k`.
    let fits = block != 0 || k.saturating_mul(MAX_PRODUCT) <= i32::MAX as usize;
    let form = (book == PMUL1X_F16 && matches!(k2, 3 | 4 | 5 | 6 | 8))
        || (allow_mul1 && book == MUL1_F16 && matches!(k2, 4 | 6 | 8 | 10 | 12));
    if on == 0 || !turned || !bf16 || !form || !int8_mma(chip) || !fits {
        return 0;
    }
    1 + u32::from(block != 0)
}

/// Whether `chip` runs `mma.sync` m16n8k32 on int8.
fn int8_mma(chip: &str) -> bool {
    let Some(rest) = chip.strip_prefix("sm_") else {
        return false;
    };
    let digits = rest.trim_end_matches(|c: char| !c.is_ascii_digit());
    digits.parse::<u32>().is_ok_and(|v| v >= 80)
}

/// Prep output words: tiles, scales, and two-pass maxima.
pub fn xpre_len(m: usize, k: usize, mode: u32, single: bool) -> usize {
    let (tiles, blocks) = (m.div_ceil(64), k / BLOCK);
    let data = tiles * blocks * 8 * TILE_WORDS;
    match (mode, single) {
        (1, true) => data + tiles * 64,
        (1, false) => data + tiles * 64 + m * blocks,
        _ => data + tiles * 64 * blocks,
    }
}

/// Words of one routed slot: tiles, then row scales.
pub fn slot_words(bm: usize) -> usize {
    bm / 8 * TILE_WORDS + bm
}

/// Shared bytes of one A8 prefill group.
pub fn mma_smem(nt: usize, k2: u32, token: bool) -> usize {
    let slot = nt * TILE_WORDS + if token { 0 } else { 8 * nt };
    let words = |ws: usize| (2 * slot + ws * TILE_WORDS * k2 as usize) * 4;
    let tma = matches!(nt, 4 | 8) && k2 != 8 && words(2) + 128 <= 48 * 1024;
    let k_bytes = if tma || (token && words(2) <= 48 * 1024) {
        words(2)
    } else {
        words(1)
    };
    let step = if nt.is_multiple_of(8) && k_bytes >= 64 * 132 * 4 {
        8
    } else {
        nt.min(4)
    };
    let stride = if k_bytes >= 32 * 132 * 4 { 132 } else { 128 };
    let ep = step * 8 * stride * 4;
    if tma {
        (k_bytes + 16).max(ep).next_multiple_of(128)
    } else {
        k_bytes.max(ep)
    }
}

fn prep_smem(p: &A8Prep) -> usize {
    if p.single {
        let nb = p.k / BLOCK;
        let g = if nb.is_multiple_of(4) {
            4
        } else if nb.is_multiple_of(2) {
            2
        } else {
            1
        };
        g * TILE_WORDS * 4 + 32
    } else if p.mode == 2 {
        TILE_WORDS * 4 + 32
    } else {
        8 * TILE_WORDS * 4 + 256
    }
}

fn prep_defs(p: &A8Prep) -> Vec<(&'static str, usize)> {
    let mut defs = vec![("A8_GRAN", p.mode as usize)];
    if p.single {
        defs.push(("A8_SINGLE_NBLK", p.k / BLOCK));
    }
    if p.stream_out {
        defs.push(("A8_PREP_STREAM", 1));
    }
    if p.evict_x {
        defs.push(("A8_PREP_EVICT_X", 1));
    }
    if let Some(v) = p.min_blocks {
        defs.push(("A8_PREP_BLK", v as usize));
    }
    io_defs(defs, p.x_bf16, false, false)
}

/// Rotates rows and quantizes them to int8 tiles with scales.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_prep_a8",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = cuda_needs(prep_smem(self)),
    order = Order::PerConfig,
    source = a8_source_with("a8_prep", prep_defs(self)),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((self.m, self.k, self.mode, self.x_bf16, self.min_blocks, self.single, self.stream_out, self.evict_x)),
    shared,
    unproven,
    pdl,
)]
struct A8Prep {
    m: usize,
    k: usize,
    mode: u32,
    x_bf16: bool,
    min_blocks: Option<u32>,
    single: bool,
    stream_out: bool,
    evict_x: bool,
}

fn prep_accepts(p: &A8Prep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.x_bf16, form),
        _ => form.name() == "f32",
    }
}

fn prep_load(p: &A8Prep, _: usize) -> Option<Load> {
    let passes = if p.mode == 1 && !p.single { 2.0 } else { 1.0 };
    let x_elem = if p.x_bf16 { 2 } else { 4 };
    let (across, down) = if p.single {
        (1, p.m.div_ceil(8))
    } else if p.mode == 2 {
        (p.k / BLOCK, p.m.div_ceil(8))
    } else {
        (p.k / BLOCK, p.m.div_ceil(64))
    };
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips: passes,
        reads: vec![(x_elem * p.m * p.k) as f64 * passes, (4 * p.k) as f64],
        written: (p.m * p.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(p: &A8Prep, step: &Step) -> Vec<Launch> {
    let (first, across, down) = if p.single {
        (1u32, 1, p.m.div_ceil(8))
    } else if p.mode == 2 {
        (1u32, p.k / BLOCK, p.m.div_ceil(8))
    } else {
        (0u32, p.k / BLOCK, p.m.div_ceil(64))
    };
    let mut launches = Vec::with_capacity(2 - first as usize);
    for phase in first..2 {
        let args = vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(p.m),
            Arg::count(p.k),
            Arg::value(&phase),
        ];
        let shape = Shape::Grid {
            across,
            down,
            threads: THREADS,
        };
        launches.push(Launch { args, shape });
    }
    launches
}
