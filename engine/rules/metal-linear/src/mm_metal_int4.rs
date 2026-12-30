//! Fast Metal 4 NAX kernels for `int4_g32` wide projections.

use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, load_key, sites,
};

const SOURCE: &str = concat!(
    include_str!("metal4.metal"),
    "\n",
    include_str!("dense.metal"),
    "\n",
    include_str!("cast_bf16.metal"),
    "\n",
    include_str!("mxfp4.metal"),
    "\n",
    include_str!("mm_metal_int4.metal")
);
const THREADS: usize = 128;
const THREADS_B64: usize = 64;
const BN: usize = 64;
const BN_B64: usize = 32;
const BK: usize = 32;
const BK_B64: usize = 64;
const STRIDE: usize = 40;
const SMEM_B64: usize = 8_192;
const CAST_ELEMS: usize = 128 * 4 * 4;
const GUESS: f64 = 1.0e-12;
const EPI_RELU2: u32 = 64;
const EPI_CLAMPED_RELU2: u32 = 128;
const EPI_Y_BF16: u32 = 512;

/// Casts F32 activations to packed BF16 for `int4_g32` NAX.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.pad_m > self.m { "mm_int4_cast_pad" } else { "mm_int4_cast_bf16" },
    sizes = [self.m, self.pad_m, self.k],
    work = self.pad_m * self.k,
    guess = GUESS,
    accepts = form.name() == "f32",
    emits = tessera_linear::f32_only,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(THREADS, 0) },
    order = Order::PerConfig,
    source = Source::metal(
        SOURCE,
        if self.pad_m > self.m { "mm_int4_cast_pad" } else { "mm_int4_cast_bf16" },
    ),
    launches = cast_launches,
    load = cast_load,
    load_key = load_key((self.m, self.pad_m, self.k)),
    shared,
)]
struct MmInt4Cast {
    m: usize,
    pad_m: usize,
    k: usize,
}

fn cast_groups(c: &MmInt4Cast) -> usize {
    (c.pad_m * c.k).div_ceil(CAST_ELEMS).max(1)
}

fn cast_load(c: &MmInt4Cast, _: usize) -> Option<Load> {
    let valid = c.m * c.k;
    let total = c.pad_m * c.k;
    let mut load = Load {
        threads: cast_groups(c) * THREADS,
        group: THREADS,
        trips: 4.0,
        reads: vec![(4 * valid) as f64],
        written: (2 * total) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn cast_launches(c: &MmInt4Cast, step: &Step) -> Vec<Launch> {
    let valid = Arg::count(c.m * c.k);
    let args = if c.pad_m > c.m {
        vec![step.read(0), step.out(), valid, Arg::count(c.pad_m * c.k)]
    } else {
        vec![step.read(0), step.out(), valid]
    };
    vec![Launch {
        args,
        shape: Shape::grid((cast_groups(c), 1), THREADS),
    }]
}

/// Pipelined sub-16KB Metal 4 NAX matmul for `int4_g32`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mm_metal",
    source = Source::metal(SOURCE, self.entry),
    order = Order::PerConfig,
    sizes = [self.m, self.n, self.k, 2],
    work = self.m * self.n * self.k,
    guess = GUESS,
    emits = form.name() == if self.y_bf16 { "bf16" } else { "f32" },
    accepts = nax_accepts,
    needs = nax_needs(self),
    launches = nax_launches,
    load = nax_load,
    load_key = load_key((
        (self.m, self.n, self.k, self.bm, self.bn, self.bk, self.threads, self.splits),
        (self.epi, self.cap_bits, self.x_bf16, self.y_bf16, self.entry),
    )),
)]
struct MetalMmInt4Nax {
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    bk: usize,
    threads: usize,
    splits: usize,
    epi: u32,
    cap_bits: u32,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn nax_accepts(k: &MetalMmInt4Nax, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == if k.x_bf16 { "bf16" } else { "f32" },
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn nax_smem(k: &MetalMmInt4Nax) -> usize {
    if k.bk == BK_B64 {
        SMEM_B64
    } else {
        let rows = if k.bm == 8 { 8 + k.bn } else { k.bn };
        2 * rows * STRIDE * 2
    }
}

fn nax_needs(k: &MetalMmInt4Nax) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(k.threads, nax_smem(k))
    }
}

fn nax_load(k: &MetalMmInt4Nax, _: usize) -> Option<Load> {
    let (gm, gn) = (k.m.div_ceil(k.bm), k.n.div_ceil(k.bn));
    let x_b = if k.bm == 8 && !k.x_bf16 { 4 } else { 2 };
    let y_b = if k.y_bf16 { 2 } else { 4 };
    let mut load = Load {
        threads: gm * gn * k.splits * k.threads,
        group: k.threads,
        trips: k.k.div_ceil(k.bk * k.splits) as f64,
        reads: vec![
            (x_b * k.m * k.k) as f64,
            (gm.div_ceil(16) * k.form.bytes(k.n * k.k)) as f64,
        ],
        written: (y_b * k.splits * k.m * k.n) as f64,
        flight: 512.0,
        group_bytes: nax_smem(k) as f64,
        ..Load::default()
    };
    load.trip.tensor_flops = (2 * k.bm * k.bn * k.bk / k.threads) as f64;
    load.trip.shared = (k.bn * k.bk / k.threads) as f64;
    load.trip.held = (k.bm * k.bn / k.threads) as f64;
    load.trip.fresh = 1.0;
    Some(load)
}

fn nax_launches(k: &MetalMmInt4Nax, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid(
        (k.m.div_ceil(k.bm) * k.n.div_ceil(k.bn), k.splits),
        k.threads,
    );
    let cap = f32::from_bits(k.cap_bits);
    let epi = k.epi | if k.y_bf16 { EPI_Y_BF16 } else { 0 };
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend([k.m, k.n, k.k, k.splits].map(Arg::count));
    args.extend([Arg::value(&epi), Arg::value(&cap)]);
    vec![Launch { args, shape }]
}

/// Epilogue and I/O flags for `int4_g32` NAX drafts.
#[derive(Clone, Copy)]
pub(crate) struct Int4Epi {
    pub(crate) epi: u32,
    pub(crate) cap: f32,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
}

/// Fast `int4_g32` NAX drafts on `applegpu_g17+`.
pub(crate) fn int4_nax_drafts(
    site: &sites::Matmul,
    reads: &[Read],
    io: Int4Epi,
    mode: usize,
    splits: impl Fn(usize, usize, usize, usize) -> usize,
    choice: usize,
) -> Option<Vec<Draft>> {
    let b64_ok = mode >= 2 && !io.x_bf16 && site.k.is_multiple_of(BK_B64);
    if site.m < 4 || (site.m <= 8 && site.k > 512) || (io.x_bf16 && site.m > 64) {
        return None;
    }
    let (bm, bn, bk, threads, entry, pad_cast): (usize, usize, usize, usize, &'static str, bool) =
        if site.m <= 8 {
            (
                8,
                BN,
                BK,
                THREADS,
                if io.x_bf16 {
                    "mm_int4_nax8_xbf"
                } else {
                    "mm_int4_nax8"
                },
                false,
            )
        } else if b64_ok {
            let (bm, e) = match site.m {
                9..=16 => (16, "mm_int4_nax16_b64"),
                17..=24 => (24, "mm_int4_nax24_b64"),
                25..=32 => (32, "mm_int4_nax32_b64"),
                33..=40 => (40, "mm_int4_nax40_b64"),
                41..=48 => (48, "mm_int4_nax48_b64"),
                _ => (64, "mm_int4_nax64_b64"),
            };
            (bm, BN_B64, BK_B64, THREADS_B64, e, true)
        } else {
            let (bm, e) = match site.m {
                9..=16 => (16, "mm_int4_nax16"),
                17..=32 => (32, "mm_int4_nax32"),
                33..=48 => (48, "mm_int4_nax48"),
                _ => (64, "mm_int4_nax64"),
            };
            (bm, BN, BK, THREADS, e, false)
        };
    let pad_m = if pad_cast {
        site.m.next_multiple_of(bm)
    } else {
        site.m
    };
    if u32::try_from(pad_m.saturating_mul(site.k)).is_err()
        || i32::try_from(bm.saturating_mul(site.k)).is_err()
        || i32::try_from(site.m.min(bm).saturating_mul(site.n)).is_err()
    {
        return None;
    }
    let ks = splits(bm, bn, bk, threads);
    let cast_x = (bm > 8 || pad_cast) && !io.x_bf16;
    let mut out = Vec::with_capacity(3);
    let mut mm_reads = reads.to_vec();
    if cast_x {
        out.push(
            Draft::new(
                MmInt4Cast {
                    m: site.m,
                    pad_m,
                    k: site.k,
                },
                [reads[0]],
                (pad_m * site.k).div_ceil(2),
            )
            .choice(choice),
        );
        mm_reads[0] = Read::Draft(0);
    }
    let k_idx = out.len();
    let kernel = MetalMmInt4Nax {
        m: site.m,
        n: site.n,
        k: site.k,
        bm,
        bn,
        bk,
        threads,
        splits: ks,
        epi: if ks > 1 { 0 } else { io.epi },
        cap_bits: io.cap.to_bits(),
        x_bf16: io.x_bf16 && !cast_x,
        y_bf16: if ks > 1 { false } else { io.y_bf16 },
        form: site.form,
        entry,
    };
    out.push(Draft::new(kernel, mm_reads, ks * site.m * site.n).choice(choice));
    if ks > 1 {
        let post = match io.epi {
            EPI_RELU2 => 1,
            EPI_CLAMPED_RELU2 => 2,
            _ => 0,
        };
        out.push(
            crate::block_metal::reduce_post_draft(
                site.m,
                site.n,
                ks,
                Read::Draft(k_idx),
                post,
                io.cap,
                io.y_bf16,
            )
            .choice(choice),
        );
    }
    Some(out)
}
