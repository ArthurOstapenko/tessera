//! Native Metal simdgroup_matrix prefill matmul across dense and block forms.

use tessera_graph::{Act, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree,
    sites,
};

const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("dense.metal"),
    "\n",
    include_str!("rocmfpx.metal"),
    include_str!("mxfp4.metal"),
    include_str!("mma.metal"),
    include_str!("mx8_metal.metal"),
    include_str!("mx8_tensor.metal"),
    "\n",
    include_str!("mm_metal.metal")
);
const TX_SOURCE: &str = concat!(
    include_str!("metal4.metal"),
    include_str!("dense.metal"),
    "\n",
    include_str!("rocmfpx.metal"),
    include_str!("mxfp4.metal"),
    include_str!("mma.metal"),
    include_str!("mx8_metal.metal"),
    include_str!("mx8_tensor.metal"),
    "\n",
    include_str!("mm_metal.metal")
);
/// Low default guess so Metal prefers native prefill matmul.
const GUESS: f64 = 1.0e-12;
const EPI_BIAS: u32 = 1;
const EPI_ADD: u32 = 2;
const EPI_GELU: u32 = 4;
const EPI_GELU_TANH: u32 = 8;
const EPI_SILU: u32 = 16;
const EPI_BIAS_BF16: u32 = 32;
const EPI_RELU2: u32 = 64;
const EPI_CLAMPED_RELU2: u32 = 128;
const EPI_O_F16: u32 = 256;
const EPI_Y_BF16: u32 = 512;

/// `(form, bk, min_m, e16_if_block, e32, e64)`.
type Entry = (
    &'static str,
    usize,
    usize,
    Option<&'static str>,
    &'static str,
    &'static str,
);

macro_rules! mm_entries {
    ($(($f:literal, $bk:literal, $min:literal, $e16:expr)),+ $(,)?) => {
        &[$(($f, $bk, $min, $e16, concat!("mm32_", $f), concat!("mm64_", $f))),+]
    };
}

const ENTRIES: &[Entry] = mm_entries![
    ("f16", 32, 64, None),
    ("bf16", 16, 32, None),
    ("fp8", 32, 32, None),
    ("mxfp8", 32, 9, Some("mm16_mxfp8")),
    ("mxfp4", 32, 9, Some("mm16_mxfp4")),
    ("q8_0", 32, 9, Some("mm16_q8_0")),
    ("int4_g32", 32, 9, Some("mm16_int4_g32")),
    ("q4_0", 32, 9, Some("mm16_q4_0")),
    ("rocmfp4", 32, 9, Some("mm16_rocmfp4")),
    ("rocmfp4_fast", 32, 9, Some("mm16_rocmfp4_fast")),
    ("rocmfp2", 32, 9, Some("mm16_rocmfp2")),
];

fn tx_entry(form: &str, tier: usize, x_bf16: bool) -> Option<&'static str> {
    macro_rules! tx {
        ($($f:literal),+) => {
            [$(($f, [
                [concat!("mm_tx16_", $f), concat!("mm_tx32_", $f), concat!("mm_tx64_", $f)],
                [concat!("mm_tx16_xbf_", $f), concat!("mm_tx32_xbf_", $f), concat!("mm_tx64_xbf_", $f)],
            ])),+]
        };
    }
    const TX: &[(&str, [[&str; 3]; 2])] = &tx!(
        "f16",
        "fp8",
        "mxfp8",
        "mxfp4",
        "q8_0",
        "int4_g32",
        "q4_0",
        "rocmfp4",
        "rocmfp4_fast",
        "rocmfp2"
    );
    let (_, pair) = TX.iter().find(|(f, _)| *f == form)?;
    Some(pair[usize::from(x_bf16)][tier])
}

fn tail_entry(form: &str, m32: bool) -> &'static str {
    match (form, m32) {
        ("f16", true) => "mm32_f16_tail",
        ("f16", false) => "mm64_f16_tail",
        ("bf16", true) => "mm32_bf16_tail",
        ("bf16", false) => "mm64_bf16_tail",
        (_, true) => "mm32_fp8_tail",
        (_, false) => "mm64_fp8_tail",
    }
}

/// The half-io entry for the weight form and io flags.
fn io_entry(bf16: bool, m32: bool, aligned: bool, x: bool, y: bool) -> &'static str {
    macro_rules! row {
        ($f:literal: $($s:literal)+) => {
            [$([
                concat!("mm64_", $f, $s, "_tail"),
                concat!("mm32_", $f, $s, "_tail"),
                concat!("mm64_", $f, $s),
                concat!("mm32_", $f, $s),
            ]),+]
        };
    }
    const T: [[[&str; 4]; 4]; 2] = [
        row!("f16": "" "_y16" "_x16" "_xy16"),
        row!("bf16_h16": "" "_ybf" "_xbf" "_xybf"),
    ];
    T[usize::from(bf16)][(usize::from(x) << 1) | usize::from(y)]
        [(usize::from(aligned) << 1) | usize::from(m32)]
}

/// Activation and output forms by io code.
const IO: [&str; 3] = ["f32", "f16", "bf16"];

fn io_name(fmt: u8) -> &'static str {
    IO[usize::from(fmt)]
}

fn io_code(name: &str) -> Option<u8> {
    IO.iter().position(|&f| f == name).map(|i| i as u8)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mm_metal",
    source = mm_source(self),
    order = Order::PerConfig,
    sizes = [self.m, self.n, self.k, usize::from(self.tensor) + 1],
    work = self.m * self.n * self.k,
    guess = GUESS,
    emits = form.name() == io_name(self.y_fmt),
    accepts = mm_accepts,
    needs = mm_needs(self),
    launches = mm_launches,
    load = mm_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.k, self.epi, self.cap_bits, self.splits, self.x_fmt, self.y_fmt,
        self.h16, self.priced, self.form.name(), self.entry,
    )),
)]
struct MetalMm {
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    bk: usize,
    epi: u32,
    cap_bits: u32,
    splits: usize,
    tensor: bool,
    x_fmt: u8,
    y_fmt: u8,
    h16: bool,
    priced: bool,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn mm_source(k: &MetalMm) -> tessera_lower::Source {
    let src = if k.tensor { TX_SOURCE } else { SOURCE };
    tessera_lower::Source::metal(src, k.entry)
}

fn mm_accepts(k: &MetalMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == io_name(k.x_fmt),
        1 => form.name() == k.form.name(),
        2 if (k.epi & EPI_O_F16) != 0 => form.name() == "f16",
        2 if (k.epi & EPI_BIAS_BF16) != 0 => form.name() == "bf16",
        2 if (k.epi & (EPI_BIAS | EPI_ADD)) != 0 => form.name() == "f32",
        _ => false,
    }
}

fn is_mx8_sg2_entry(entry: &str) -> bool {
    matches!(
        entry,
        "mm_tx16_mx8_32_b64"
            | "mm_tx24_mx8_32_b64"
            | "mm_tx32_mx8_32_b64"
            | "mm_tx40_mx8_32_b64"
            | "mm_tx48_mx8_32_b64"
            | "mm_tx64_mx8_32_b64"
    )
}

fn mm_threads(k: &MetalMm) -> usize {
    if k.tensor {
        if k.bn >= 128 {
            256
        } else if is_mx8_sg2_entry(k.entry) {
            64
        } else {
            128
        }
    } else if k.bm > 32 {
        256
    } else {
        128
    }
}

fn mx8_opt_smem(entry: &str) -> Option<usize> {
    match entry {
        "mm_tx40_mx8_64_b32" | "mm_tx48_mx8_64_b32" | "mm_tx80_mx8_32_b64"
        | "mm_tx96_mx8_32_b64" | "mm_tx16_mx8_32_b64" | "mm_tx24_mx8_32_b64"
        | "mm_tx32_mx8_32_b64" | "mm_tx40_mx8_32_b64" | "mm_tx48_mx8_32_b64"
        | "mm_tx64_mx8_32_b64" => Some(8_192),
        "mm_tx48_mx8_128_rp"
        | "mm_tx48_mx8_128_pf"
        | "mm_tx24_mx8_64_b32"
        | "mm_tx32_mx8_64_b32"
        | "mm_tx40_mx8_64_b32_4sg"
        | "mm_tx48_mx8_64_b32_4sg"
        | "mm_tx64_mx8_64_b32" => Some(10_240),
        "mm_tx8_mx8_32_b64s" => Some(11_520),
        "mm_tx16_mx8_64_b32s" => Some(5_120),
        "mm_tx16_mx8_32_b64s" => Some(12_288),
        "mm_tx24_mx8_32_b64s" => Some(14_336),
        "mm_tx32_mx8_32_b64s"
        | "mm_tx40_mx8_64_b64"
        | "mm_tx48_mx8_64_b64"
        | "mm_tx64_mx8_64_b64" => Some(16_384),
        "mm_tx32_mx8_32" | "mm_tx48_mx8_32" | "mm_tx48_mx8_32_pf" | "mm_tx64_mx8_32" => Some(9_216),
        _ => None,
    }
}

fn is_mx8_f32s_entry(entry: &str) -> bool {
    matches!(
        entry,
        "mm_tx8_mx8_32_b64s"
            | "mm_tx16_mx8_64_b32s"
            | "mm_tx16_mx8_32_b64s"
            | "mm_tx24_mx8_32_b64s"
            | "mm_tx32_mx8_32_b64s"
    )
}

fn is_mx8_bf_entry(entry: &str) -> bool {
    matches!(
        entry,
        "mm_tx24_mx8_64_b32"
            | "mm_tx32_mx8_64_b32"
            | "mm_tx40_mx8_64_b32"
            | "mm_tx40_mx8_64_b32_4sg"
            | "mm_tx48_mx8_64_b32"
            | "mm_tx48_mx8_64_b32_4sg"
            | "mm_tx64_mx8_64_b32"
            | "mm_tx80_mx8_32_b64"
            | "mm_tx96_mx8_32_b64"
            | "mm_tx16_mx8_32_b64"
            | "mm_tx24_mx8_32_b64"
            | "mm_tx32_mx8_32_b64"
            | "mm_tx40_mx8_32_b64"
            | "mm_tx48_mx8_32_b64"
            | "mm_tx64_mx8_32_b64"
            | "mm_tx40_mx8_64_b64"
            | "mm_tx48_mx8_64_b64"
            | "mm_tx64_mx8_64_b64"
    )
}

fn fp8_lut_bytes(form: &str) -> usize {
    if matches!(form, "mxfp8" | "fp8") {
        512
    } else {
        0
    }
}

fn mm_smem(k: &MetalMm) -> usize {
    if let Some(bytes) = mx8_opt_smem(k.entry) {
        bytes
    } else if k.tensor {
        let bufs = if k.bn <= 32 { 2 } else { 1 };
        bufs * k.bn * (k.bk + 8) * 2 + fp8_lut_bytes(k.form.name())
    } else if k.h16 {
        (k.bm + k.bn) * 40 * 2
    } else {
        (k.bm + k.bn) * (k.bk + 4) * 4
    }
}

fn mm_needs(k: &MetalMm) -> Needs {
    Needs {
        tile: !k.tensor,
        msl_bfloat: k.tensor,
        tensor_ops: k.tensor,
        ..Needs::metal(mm_threads(k), mm_smem(k))
    }
}

fn g17_split_priced(form: &str) -> bool {
    matches!(form, "mxfp8" | "fp8" | "mxfp4")
}

fn mm_load(k: &MetalMm, _: usize) -> Option<Load> {
    let (gm, gn) = (k.m.div_ceil(k.bm), k.n.div_ceil(k.bn));
    let threads = mm_threads(k);
    let bytes = |half: bool| if half { 2 } else { 4 };
    let (x_b, y_b) = (
        bytes(k.x_fmt != 0 || is_mx8_bf_entry(k.entry)),
        bytes(k.y_fmt != 0),
    );
    let o_b = bytes((k.epi & (EPI_BIAS_BF16 | EPI_O_F16)) != 0);
    let mut reads = vec![
        (x_b * k.m * k.k) as f64,
        (gm.div_ceil(16) * k.form.bytes(k.n * k.k)) as f64,
    ];
    if (k.epi & EPI_BIAS) != 0 {
        reads.push((o_b * k.n) as f64);
    } else if (k.epi & EPI_ADD) != 0 {
        reads.push((o_b * k.m * k.n) as f64);
    }
    let mut load = Load {
        threads: gm * gn * k.splits * threads,
        group: threads,
        trips: k.k.div_ceil(k.bk * k.splits) as f64,
        reads,
        written: (y_b * k.splits * k.m * k.n) as f64,
        flight: if k.tensor { 512.0 } else { 64.0 },
        ..Load::default()
    };
    if k.priced {
        let flops = (2 * k.bm * k.bn * k.bk / threads) as f64;
        if k.tensor {
            let scale = if k.x_fmt == 2 || is_mx8_bf_entry(k.entry) || is_mx8_f32s_entry(k.entry) {
                1.0
            } else {
                1.44
            };
            load.trip.tensor_flops = scale * flops;
            load.trip.shared = (k.bn * k.bk / threads) as f64;
        } else {
            load.trip.tile_flops = flops;
            load.trip.shared = (2 * (k.bm + k.bn) * k.bk / threads) as f64;
        }
        load.trip.held = (k.bm * k.bn / threads) as f64;
        if !is_mx8_f32s_entry(k.entry) {
            load.trip.decode = (8 * k.bn * k.bk / threads) as f64;
        }
    }
    Some(load)
}

fn mm_launches(k: &MetalMm, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid(
        (k.m.div_ceil(k.bm) * k.n.div_ceil(k.bn), k.splits),
        mm_threads(k),
    );
    let cap = f32::from_bits(k.cap_bits);
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend([k.m, k.n, k.k].map(Arg::count));
    if k.tensor {
        let epi = k.epi | if k.y_fmt == 2 { EPI_Y_BF16 } else { 0 };
        args.extend([Arg::count(k.splits), Arg::value(&epi), Arg::value(&cap)]);
    } else {
        let other = 2 * usize::from((k.epi & (EPI_BIAS | EPI_ADD)) != 0);
        args.extend([Arg::value(&k.epi), step.read(other), Arg::value(&cap)]);
    }
    vec![Launch { args, shape }]
}

const DEQ_THREADS: usize = 256;
const DEQ_ITERS: usize = 8;

/// Casts F32 activations to zero-padded BF16 rows for static-extent NAX.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mm_cast_bf16_pad", sizes = [self.m, self.pad_m, self.k], work = self.pad_m * self.k,
    guess = GUESS, accepts = form.name() == "f32", emits = form.name() == "f32",
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(128, 0) },
    order = Order::PerConfig, source = tessera_lower::Source::metal(TX_SOURCE, "mm_cast_bf16_pad"),
    launches = cast_pad_launches, load = cast_pad_load,
    load_key = tessera_lower::load_key((self.m, self.pad_m, self.k)),
    shared,
)]
struct MetalMmCastPad {
    m: usize,
    pad_m: usize,
    k: usize,
}

fn cast_pad_load(c: &MetalMmCastPad, _: usize) -> Option<Load> {
    let total = c.pad_m * c.k;
    Some(Load {
        threads: total.div_ceil(1024).max(1) * 128,
        group: 128,
        trips: 2.0,
        reads: vec![(4 * c.m * c.k) as f64],
        written: (2 * total) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn cast_pad_launches(c: &MetalMmCastPad, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid(((c.pad_m * c.k).div_ceil(1024).max(1), 1), 128);
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(c.m),
        Arg::count(c.pad_m),
        Arg::count(c.k),
    ];
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mm_metal_dequant", sizes = [self.n, self.k], work = self.n * self.k,
    guess = GUESS, accepts = form.name() == self.form.name(), emits = form.name() == "f32",
    needs = Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(DEQ_THREADS, fp8_lut_bytes(self.form.name()))
    },
    order = Order::PerConfig, source = tessera_lower::Source::metal(TX_SOURCE, self.entry),
    launches = deq_launches, load = deq_load,
    load_key = tessera_lower::load_key((self.n, self.k, self.form.name())),
)]
struct MetalMmDequant {
    n: usize,
    k: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn deq_grid(k: &MetalMmDequant) -> (usize, usize) {
    let items = (k.n * k.k) / 4;
    (items, items.div_ceil(DEQ_THREADS * DEQ_ITERS))
}

fn deq_load(k: &MetalMmDequant, _: usize) -> Option<Load> {
    let (_, groups) = deq_grid(k);
    let mut load = Load {
        threads: groups * DEQ_THREADS,
        group: DEQ_THREADS,
        trips: DEQ_ITERS as f64,
        reads: vec![k.form.bytes(k.n * k.k) as f64],
        written: (2 * k.n * k.k) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.decode = 16.0;
    Some(load)
}

fn deq_launches(k: &MetalMmDequant, step: &Step) -> Vec<Launch> {
    let (items, across) = deq_grid(k);
    let count = items
        / if matches!(k.form.name(), "mxfp8" | "mxfp4" | "q8_0") {
            8
        } else {
            1
        };
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(count)],
        shape: Shape::grid((across, 1), DEQ_THREADS),
    }]
}

/// Coalesced weight dequant to packed BF16 for `tensor_mm_metal`.
pub(crate) fn dequant_draft(
    form: &'static dyn Stored,
    n: usize,
    k: usize,
    w: Read,
) -> Option<Draft> {
    let elems = n.checked_mul(k)?;
    let entry = match form.name() {
        "mxfp8" if k.is_multiple_of(32) => "mm_dequant_mxfp8_bf16",
        "mxfp4" if k.is_multiple_of(32) => "mm_dequant_mxfp4_bf16",
        "q8_0" if k.is_multiple_of(32) => "mm_dequant_q8_bf16",
        "fp8" if elems.is_multiple_of(4) => "mm_dequant_fp8_bf16",
        _ => return None,
    };
    let deq = MetalMmDequant { n, k, form, entry };
    let (_, across) = deq_grid(&deq);
    u32::try_from(across.saturating_mul(DEQ_THREADS * DEQ_ITERS)).ok()?;
    Some(Draft::new(deq, [w], elems / 2))
}

tessera_lower::knob_table! {
    kernel "mm_metal" as MmKnobs;
    tx_splits, knob 1..=32, unset;
    tx_split_max_rows = 64, knob 1..=256;
    tx_split_max_rows = 96, chip "applegpu_g17d";
    tx_split_min_k, knob 256..=16384, dynamic;
    tx_split_goal, knob 1..=2048, dynamic;
    tx_split_min_steps = 8, knob 1..=64;
    tx_split_max = 16, knob 1..=32;
    tx_split_cap = 0, knob 0..=64;
    tx_split_max_floats = 16_777_216, knob 65_536..=134_217_728;
    tx_wide_min_rows = 64, knob 1..=256;
    tx_wide_min_rows = 33, chip "applegpu_g17d";
    tx_wide_min_tiles = 32, knob 1..=256;
    tx_mx8_opt = 0, knob 0..=2;
    tx_mx8_opt = 1, chip "applegpu_g17d";
    tx_mx8_pipe, knob 0..=4, unset;
    tx_mx8_bm32 = 0, knob 0..=2;
    tx_mx8_bm32 = 1, chip "applegpu_g17d";
    tx_mx8_min_rows, knob 1..=16, dynamic;
    int4_nax, knob 0..=2, dynamic;
}

fn tx_splits(
    site: &sites::Matmul,
    [bm, bn, bk, threads]: [usize; 4],
    g17_priced: bool,
    units: usize,
    bf_tile: bool,
    cfg: MmKnobs<'_>,
) -> usize {
    // A forced split holds even past the step count.
    if let Some(forced) = cfg.tx_splits() {
        return forced;
    }
    let steps = (site.k / bk).max(1);
    let min_k = cfg.tx_split_min_k(|| if g17_priced { 1024 } else { 2048 });
    if site.m > cfg.tx_split_max_rows() || site.k < min_k {
        return 1;
    }
    let tiles = site.m.div_ceil(bm) * site.n.div_ceil(bn);
    let g17_goal = (crate::g17_units(units) * 128 / 10).clamp(128, 2048);
    let default_goal = if bf_tile {
        if site.k >= 16_384 {
            g17_goal
        } else if site.m <= 8 {
            512
        } else if (49..=64).contains(&site.m) {
            320
        } else {
            384
        }
    } else if g17_priced {
        g17_goal
    } else {
        240
    };
    let goal = cfg.tx_split_goal(|| default_goal) * 128 / threads;
    // Skip split when tiles and reduce outweigh K work.
    let cap = if cfg.tx_split_cap() > 0 {
        cfg.tx_split_cap()
    } else if bf_tile && threads == 64 && site.n >= 12_288 && site.k <= 2048 {
        24
    } else if site.m <= 16 {
        3
    } else if site.m <= 48 {
        6
    } else {
        12
    };
    let wide_n = if bf_tile { bn / 32 } else { 1 };
    if tiles >= goal || (g17_priced && tiles * wide_n * threads * site.m >= 128 * cap * site.k) {
        return 1;
    }
    let max_buf = (cfg.tx_split_max_floats() / (site.m * site.n).max(1)).max(1);
    goal.div_ceil(tiles)
        .min(cfg.tx_split_max())
        .min(steps / cfg.tx_split_min_steps())
        .min(max_buf)
        .max(1)
}

/// The tensor-op form of the plain kernel `base`.
fn tx_kernel(
    site: &sites::Matmul,
    base: MetalMm,
    g17_priced: bool,
    g17d: bool,
    units: usize,
    cfg: MmKnobs<'_>,
) -> Option<MetalMm> {
    let wide = site.m >= cfg.tx_wide_min_rows()
        && site.n >= 128
        && site.m.div_ceil(64) * site.n.div_ceil(128) >= cfg.tx_wide_min_tiles();
    let (tier, mut bm, mut bn, mut threads) = match (site.m <= 16, wide) {
        (true, _) => (0, 16usize, 32, 128),
        (false, true) => (2, 64, 128, 256),
        (false, false) => (1, 32, 64, 128),
    };
    let mut bk = base.bk;
    let mut entry = tx_entry(site.form.name(), tier, base.x_fmt == 2)?;
    let opt = cfg.tx_mx8_opt();
    let explicit_pipe = cfg.tx_mx8_pipe();
    let pipe = explicit_pipe.unwrap_or(if g17d { 2 } else { 0 });
    let bm32 = cfg.tx_mx8_bm32();
    let mx8_base = site.form.name() == "mxfp8"
        && base.x_fmt == 0
        && base.y_fmt == 0
        && opt == 1
        && base.epi == 0
        && site.m <= 96
        && site.k >= 1024
        && site.n.saturating_mul(site.k) >= 1_048_576;
    let tall_wqb = explicit_pipe.is_none()
        && g17d
        && site.n >= 12_288
        && site.k <= 2048
        && site.k.is_multiple_of(64)
        && (24..=64).contains(&site.m);
    let small_m24 =
        explicit_pipe.is_none() && g17d && site.n <= 2048 && (17..=24).contains(&site.m);
    if mx8_base && (tall_wqb || small_m24 || pipe >= 3) && site.k.is_multiple_of(64) {
        let p = if tall_wqb {
            if site.m <= 32 { 4 } else { 3 }
        } else if small_m24 {
            3
        } else {
            pipe
        };
        (bm, bn, bk, threads, entry) = if bm32 >= 2 && site.m > 32 {
            (32, 32, 64, 64, "mm_tx32_mx8_32_b64")
        } else {
            match (p, site.m) {
                (_, ..=8) => (8, 32, 64, 128, "mm_tx8_mx8_32_b64s"),
                (3, 9..=16) => (16, 32, 64, 128, "mm_tx16_mx8_32_b64s"),
                (3, 17..=24) => (24, 32, 64, 128, "mm_tx24_mx8_32_b64s"),
                (3, 25..=32) => (32, 32, 64, 128, "mm_tx32_mx8_32_b64s"),
                (3, 33..=40) => (40, 32, 64, 64, "mm_tx40_mx8_32_b64"),
                (3, 41..=48) => (48, 32, 64, 64, "mm_tx48_mx8_32_b64"),
                (3, 49..=64) => (64, 32, 64, 64, "mm_tx64_mx8_32_b64"),
                (_, 9..=16) => (16, 32, 64, 64, "mm_tx16_mx8_32_b64"),
                (_, 17..=24) => (24, 32, 64, 64, "mm_tx24_mx8_32_b64"),
                (_, 25..=32) => (32, 32, 64, 64, "mm_tx32_mx8_32_b64"),
                (_, 33..=40) => (40, 64, 64, 128, "mm_tx40_mx8_64_b64"),
                (_, 41..=48) => (48, 64, 64, 128, "mm_tx48_mx8_64_b64"),
                (_, 49..=64) => (64, 64, 64, 128, "mm_tx64_mx8_64_b64"),
                (_, 65..=80) => (80, 32, 64, 128, "mm_tx80_mx8_32_b64"),
                _ => (96, 32, 64, 128, "mm_tx96_mx8_32_b64"),
            }
        };
    } else if mx8_base && pipe >= 2 {
        if site.m <= 8 {
            if !site.k.is_multiple_of(64) {
                return None;
            }
            (bm, bn, bk, threads, entry) = (8, 32, 64, 128, "mm_tx8_mx8_32_b64s");
        } else if (bm32 >= 2 && site.m > 32)
            || (bm32 == 1 && (49..=64).contains(&site.m) && site.n <= 1024)
        {
            (bm, bn, bk, threads, entry) = (32, 64, 32, 128, "mm_tx32_mx8_64_b32");
        } else if site.m >= 65 && site.k.is_multiple_of(64) {
            (bm, entry) = if site.m <= 80 {
                (80, "mm_tx80_mx8_32_b64")
            } else {
                (96, "mm_tx96_mx8_32_b64")
            };
            (bn, bk, threads) = (32, 64, 128);
        } else {
            (bm, entry) = match site.m {
                9..=16 => (16, "mm_tx16_mx8_64_b32s"),
                17..=24 => (24, "mm_tx24_mx8_64_b32"),
                25..=32 => (32, "mm_tx32_mx8_64_b32"),
                33..=40 => (40, "mm_tx40_mx8_64_b32"),
                41..=48 => (48, "mm_tx48_mx8_64_b32"),
                _ => (64, "mm_tx64_mx8_64_b32"),
            };
            (bn, bk, threads) = (64, 32, 128);
        }
    } else if site.form.name() == "mxfp8" && base.x_fmt == 0 && base.y_fmt == 0 && opt != 0 {
        if wide && (33..=48).contains(&site.m) && opt == 1 {
            (bm, bn, bk, threads) = (48, 128, 32, 256);
            entry = "mm_tx48_mx8_128_rp";
        } else if !wide && (17..=64).contains(&site.m) && site.k.is_multiple_of(64) {
            (bm, entry) = match site.m {
                ..=32 => (32, "mm_tx32_mx8_32"),
                33..=48 => (48, "mm_tx48_mx8_32"),
                _ => (64, "mm_tx64_mx8_32"),
            };
            (bn, bk, threads) = (32, 64, 128);
        }
    }
    if i32::try_from(bm.saturating_mul(site.k)).is_err()
        || i32::try_from(site.m.min(bm).saturating_mul(site.n)).is_err()
    {
        return None;
    }
    let bf_tile = is_mx8_bf_entry(entry) || is_mx8_f32s_entry(entry);
    let splits = tx_splits(site, [bm, bn, bk, threads], g17_priced, units, bf_tile, cfg);
    if (site.k / bk).div_ceil(splits) > 64 {
        entry = match entry {
            "mm_tx40_mx8_64_b32" => "mm_tx40_mx8_64_b32_4sg",
            "mm_tx48_mx8_64_b32" => "mm_tx48_mx8_64_b32_4sg",
            _ => entry,
        };
    }
    let epi = if splits > 1 { 0 } else { base.epi };
    // The prefetching kernels have no post-op.
    if epi == 0 && pipe >= 1 && !bf_tile {
        entry = match entry {
            "mm_tx48_mx8_128_rp" => "mm_tx48_mx8_128_pf",
            "mm_tx48_mx8_32" => "mm_tx48_mx8_32_pf",
            _ => entry,
        };
    }
    Some(MetalMm {
        bm,
        bn,
        bk,
        epi,
        splits,
        tensor: true,
        y_fmt: if splits > 1 { 0 } else { base.y_fmt },
        h16: false,
        entry,
        ..base
    })
}

fn base_site(
    tree: &Tree,
    at: T,
    epi: u32,
    cap: f32,
    other: Option<T>,
    y_fmt: u8,
) -> Option<Vec<Draft>> {
    let site: sites::Matmul = tree.site(at)?;
    let x_fmt = io_code(tree.node(site.x).form.name())?;
    let mid_fmt = io_code(tree.node(at).form.name())?;
    let is_int4 = site.form.name() == "int4_g32";
    let is_mx8 = site.form.name() == "mxfp8";
    let min_floor = if is_mx8 {
        1
    } else if is_int4 {
        4
    } else {
        8
    };
    if site.picked.is_some() || site.m < min_floor || site.k == 0 || site.n == 0 {
        return None;
    }
    let &(fname, base_bk, min_m, e16, e32, e64) =
        ENTRIES.iter().find(|e| e.0 == site.form.name())?;
    let cfg = MmKnobs::at(&tree.knobs, tessera_lower::plan_target(tree, site.m));
    let compute = tree.compute_at(at);
    let mx8_min_rows = cfg.tx_mx8_min_rows(|| {
        if site.n >= 1024 && site.k >= 4096 {
            6
        } else {
            8
        }
    });
    let low_m_mx8 = site.m < min_m
        && fname == "mxfp8"
        && site.m >= mx8_min_rows
        && tree.chip == "applegpu_g17d"
        && tree.tensor_ops
        && compute == Compute::Bf16
        && epi == 0;
    let bf16_h16 = fname == "bf16"
        && compute == Compute::Bf16
        && !tessera_lower::metal_native_bf16(&tree.chip);
    let f16_io = x_fmt == 1 || y_fmt == 1 || mid_fmt == 1 || (epi & EPI_O_F16) != 0;
    let bf16_io = x_fmt == 2
        || y_fmt == 2
        || mid_fmt == 2
        || (epi & (EPI_ADD | EPI_BIAS_BF16)) == (EPI_ADD | EPI_BIAS_BF16);
    let tx_epi = epi == 0 || epi == EPI_RELU2 || epi == EPI_CLAMPED_RELU2;
    let tx_bf16_ok = bf16_io
        && !f16_io
        && tx_epi
        && compute == Compute::Bf16
        && tree.tensor_ops
        && tree.msl_bfloat
        && tx_entry(fname, 0, x_fmt == 2).is_some();
    if (f16_io && fname != "f16") || (bf16_io && !bf16_h16 && !tx_bf16_ok) || (f16_io && bf16_io) {
        return None;
    }
    let bk = if bf16_h16 { 32 } else { base_bk };
    let aligned = site.k.is_multiple_of(bk);
    let g17 = crate::is_g17_plus(&tree.chip);
    let reads: Vec<Read> = [Some(site.x), Some(site.w), other]
        .into_iter()
        .flatten()
        .map(Read::Node)
        .collect();
    let mut drafts = Vec::with_capacity(6);
    let mut choice = 0usize;
    let int4_mode = cfg.int4_nax(|| 1);
    if is_int4
        && g17
        && tx_epi
        && !f16_io
        && (!bf16_io || tx_bf16_ok)
        && compute == Compute::Bf16
        && aligned
        && int4_mode != 0
        && let Some(nax) = crate::mm_metal_int4::int4_nax_drafts(
            &site,
            &reads,
            crate::mm_metal_int4::Int4Epi {
                epi,
                cap,
                x_bf16: x_fmt == 2,
                y_bf16: y_fmt == 2,
            },
            int4_mode,
            |bm, bn, bk, th| tx_splits(&site, [bm, bn, bk, th], true, tree.units, false, cfg),
            choice,
        )
    {
        drafts.extend(nax);
        choice += 1;
    }
    if (fname == "bf16" && compute == Compute::Bf16 && !bf16_h16)
        || (site.m < min_m && !low_m_mx8)
        || (e16.is_some() && !aligned)
    {
        return (!drafts.is_empty()).then_some(drafts);
    }
    let (bm, bn, entry) = if let Some(e16) = e16
        && site.m <= 16
    {
        (16, 32, e16)
    } else {
        let m32 = site.m <= 32;
        let e = if bf16_h16 {
            io_entry(true, m32, aligned, x_fmt == 2, y_fmt == 2)
        } else if fname == "f16" && (x_fmt == 1 || y_fmt == 1) {
            io_entry(false, m32, aligned, x_fmt == 1, y_fmt == 1)
        } else {
            match (aligned, m32) {
                (true, true) => e32,
                (true, false) => e64,
                (false, _) => tail_entry(fname, m32),
            }
        };
        (if m32 { 32 } else { 64 }, 64, e)
    };
    let (m, n, k, form) = (site.m, site.n, site.k, site.form);
    let kernel = MetalMm {
        m,
        n,
        k,
        bm,
        bn,
        bk,
        epi,
        cap_bits: cap.to_bits(),
        splits: 1,
        tensor: false,
        x_fmt,
        y_fmt,
        h16: bf16_h16 || x_fmt == 1 || y_fmt == 1,
        priced: g17_split_priced(fname)
            || (matches!(fname, "q8_0" | "int4_g32")
                && tree.tensor_ops
                && compute == Compute::Bf16),
        form,
        entry,
    };
    let mut skip_plain = false;
    if tx_epi && !f16_io && (!bf16_io || tx_bf16_ok) && compute == Compute::Bf16 && aligned {
        let g17_priced = g17_split_priced(fname) && g17;
        let g17d = tree.chip == "applegpu_g17d";
        if let Some(tx_k) = tx_kernel(&site, kernel, g17_priced, g17d, tree.units, cfg)
            && (!low_m_mx8 || is_mx8_bf_entry(tx_k.entry) || is_mx8_f32s_entry(tx_k.entry))
        {
            let splits = tx_k.splits;
            let mut mm_reads = reads.clone();
            let mut mm_idx = 0usize;
            if is_mx8_bf_entry(tx_k.entry) {
                let pad_m = m.next_multiple_of(tx_k.bm);
                let cast = MetalMmCastPad { m, pad_m, k };
                drafts.push(Draft::new(cast, [reads[0]], (pad_m * k) / 2).choice(choice));
                mm_reads[0] = Read::Draft(0);
                mm_idx = 1;
                skip_plain = tree.tensor_ops;
            } else if is_mx8_f32s_entry(tx_k.entry) {
                skip_plain = tree.tensor_ops;
            }
            drafts.push(Draft::new(tx_k, mm_reads, splits * m * n).choice(choice));
            if splits > 1 {
                let post = match epi {
                    EPI_RELU2 => 1,
                    EPI_CLAMPED_RELU2 => 2,
                    _ => 0,
                };
                let rmode = crate::block_metal::reduce_mode(tree, m);
                drafts.push(
                    crate::block_metal::reduce_mode_draft(
                        [m, n, splits],
                        Read::Draft(mm_idx),
                        (post, cap),
                        rmode,
                        y_fmt == 2,
                    )
                    .choice(choice),
                );
            }
            choice += 1;
        }
    }
    if !skip_plain && !low_m_mx8 && (!bf16_io || bf16_h16) {
        drafts.push(Draft::new(kernel, reads, m * n).choice(choice));
    }
    (!drafts.is_empty()).then_some(drafts)
}

fn match_add(tree: &Tree, add: T, act: u32, cap: f32, y_fmt: u8) -> Option<Vec<Draft>> {
    let node = tree.node(add);
    if node.term != Term::Stage(Stage::Add) || io_code(node.form.name()).is_none() {
        return None;
    }
    let (&a, &b) = (node.args.first()?, node.args.get(1)?);
    let n = *node.shape.last()?;
    for (mm, other) in [(a, b), (b, a)] {
        if mm == other || tree.root(mm) || tree.node(mm).shape != node.shape {
            continue;
        }
        let o = tree.node(other);
        let bias = tree.elements(other) == n && o.shape.last() == Some(&n);
        let bits = match (o.form.name(), o.shape == node.shape, bias) {
            ("f32", true, _) => EPI_ADD,
            ("f16", true, _) => EPI_ADD | EPI_O_F16,
            ("bf16", true, _) => EPI_ADD | EPI_BIAS_BF16,
            ("f32", false, true) => EPI_BIAS,
            ("bf16", false, true) => EPI_BIAS | EPI_BIAS_BF16,
            ("f16", false, true) => EPI_BIAS | EPI_O_F16,
            _ => continue,
        };
        if let Some(d) = base_site(tree, mm, act | bits, cap, Some(other), y_fmt) {
            return Some(d);
        }
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let y_fmt = io_code(node.form.name())?;
    if let Some(d) = base_site(tree, at, 0, 0.0, None, y_fmt) {
        return Some(d);
    }
    if let Some((inner, post, cap)) = crate::post::match_relu2(tree, at) {
        let act = if post == 2 {
            EPI_CLAMPED_RELU2
        } else {
            EPI_RELU2
        };
        return match_add(tree, inner, act, cap, y_fmt)
            .or_else(|| base_site(tree, inner, act, cap, None, y_fmt));
    }
    let act = match node.term {
        Term::Stage(Stage::Add) => return match_add(tree, at, 0, 0.0, y_fmt),
        Term::Stage(Stage::Act(Act::Gelu)) => EPI_GELU,
        Term::Stage(Stage::Act(Act::GeluTanh)) => EPI_GELU_TANH,
        Term::Stage(Stage::Act(Act::Silu)) => EPI_SILU,
        _ => return None,
    };
    let inner = *node.args.first()?;
    (!tree.root(inner)).then(|| {
        match_add(tree, inner, act, 0.0, y_fmt)
            .or_else(|| base_site(tree, inner, act, 0.0, None, y_fmt))
    })?
}

tessera_lower::rule!("mm_metal", propose, lacks = LACKS);
