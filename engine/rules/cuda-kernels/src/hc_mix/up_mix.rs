//! Fused CUDA/ROCm HyperConn up-mix projection kernel rule.

use super::{HC_STREAMS, MAX_DIM, MAX_ROWS, PORT, THREADS, UP_MIX_SMEM, base};
use crate::kit::{flag_bf16, flag_bytes, form_bf16, plan_target, with_cuda_define};
use tessera_composites::{Named, Want};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, needs, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_kernels::hc_post::peel_reshape;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Term, Tree, load_key,
};

const UP_MIX_Q8: (&str, &str) = ("hc_mix/up_mix_q8.cuh", include_str!("up_mix_q8.cuh"));
const UP_MIX_TILE: (&str, &str) = ("hc_mix/up_mix_tile.cuh", include_str!("up_mix_tile.cuh"));
const UP_MIX_DEC: (&str, &str) = ("hc_mix/up_mix_dec.cuh", include_str!("up_mix_dec.cuh"));

tessera_device::device_module!(
    rocm_text = Rocm(
        "hc_mix.kernel",
        include_str!("../hc_mix.cu"),
        &[UP_MIX_Q8, UP_MIX_TILE, UP_MIX_DEC]
    )
);

tessera_lower::knob_table! {
    kernel "cuda_hc_up_mix" as CudaTune;
    q8_min_rows = 8, knob 1..=64;
    tile = 0, knob 0..=2;
    tile_bf16 = 0, knob 0..=2;
    unpack = 0, knob 0..=2;
    unpack_bf16 = 0, knob 0..=2;
    hn_ahead = 1, knob 0..=1;
    hn_flight = 2, knob 1..=2;
    tile_cp = 0, knob 0..=1;
    tile_cp = 1, chip "sm_121";
    dec_warps = 0, knob 0..=8;
    dec_min_rows = 2, knob 1..=64;
    tile = 1, rows 9..=192, chip "sm_120";
    tile = 2, rows 193..=640, chip "sm_120";
    tile = 2, rows 1280..=u64::MAX, chip "sm_120";
    tile_bf16 = 1, rows 9..=192, chip "sm_120";
    tile_bf16 = 2, rows 193..=u64::MAX, chip "sm_120";
    tile = 1, rows 9..=128, chip "sm_121";
    tile_bf16 = 1, rows 9..=128, chip "sm_121";
    tile_bf16 = 2, rows 129..=u64::MAX, chip "sm_121";
    unpack = 2, rows 384..=u64::MAX, chip "sm_120";
    unpack_bf16 = 2, rows 512..=u64::MAX, chip "sm_120";
    unpack_bf16 = 2, rows 896..=u64::MAX, chip "sm_121";
    dec_warps = 4, rows 1..=96, chip "sm_120";
    dec_warps = 4, rows 1..=16, chip "sm_121";
    dec_warps = 4, rows 22..=96, chip "sm_121";
}

tessera_lower::knob_table! {
    kernel "rocm_hc_up_mix" as RocmTune;
    wmma_min_m = 3, knob 1..=64;
    wmma_max_m = 16, knob 0..=64;
    waves_per_eu, knob 1..=16, unset;
    pf_waves = 0, knob 0..=16;
    pf_waves = 8, chip "gfx1151";
    nt_hn = 1, knob 0..=1;
    fast_sig = 1, knob 0..=1;
}

const DEF_NT_HN: usize = 1;
const DEF_FAST_SIG: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RocmPfTune {
    nt_hn: usize,
    fast_sig: usize,
    pf_waves: usize,
}

impl Default for RocmPfTune {
    fn default() -> Self {
        Self {
            nt_hn: DEF_NT_HN,
            fast_sig: DEF_FAST_SIG,
            pf_waves: 0,
        }
    }
}

const DEC_M1_COL_TILE: usize = 2;
const DEC_COL_TILE: usize = 8;
const ROCM_UP_MIX_SMEM: usize = (64 + 128) * 64 * 2;
const ROCM_Q8_DEC_THREADS: usize = 64;
const ROCM_Q8_DEC_SMEM: usize = 2 * HC_STREAMS * 72 * 4;
const ROCM_Q8_R16_SMEM: usize = (16 + 64) * 64 * 2;
/// K-values of one tile stage, times the tile side.
const TILE_STAGE: usize = 2048;
const TILE_SMEM: usize = 2 * (HC_STREAMS + 1) * TILE_STAGE * 2;
/// K-values of one row of codes, and their bytes.
const CODES_K: usize = 256;
const CODES: usize = 272;
/// Bytes of one staged `down` row.
const CODES_DOWN: usize = 640;

/// A square CUDA group, in BF16.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Tile {
    /// Rows and columns of a group.
    side: usize,
    /// Groups of 16 `hn` values loaded before the last multiply.
    ahead: usize,
    /// `hn` rows a thread keeps in flight after it.
    flight: usize,
    /// Whether a launch before it unpacks `q8_0` codes.
    unpack: bool,
    /// Uses single-barrier cp.async for BF16 down and double-buffered ldmatrix.
    cp: bool,
}

impl Tile {
    /// The group the knobs set for `site`, if it fits.
    fn at(knobs: &CudaTune, site: &Site) -> Option<Self> {
        let [_, hidden, k] = site.sizes;
        let set = match (site.w_q8, site.bf16[1]) {
            (false, false) => knobs.tile(),
            (false, true) => knobs.tile_bf16(),
            (true, false) => knobs.unpack(),
            (true, true) => knobs.unpack_bf16(),
        };
        let tile = Self {
            side: 16 << set,
            ahead: knobs.hn_ahead(),
            flight: knobs.hn_flight(),
            unpack: site.w_q8,
            cp: knobs.tile_cp() != 0,
        };
        let fits = hidden.is_multiple_of(tile.side) && k.is_multiple_of(tile.depth());
        (set > 0 && fits).then_some(tile)
    }

    /// K-values of one stage.
    fn depth(self) -> usize {
        TILE_STAGE / self.side
    }
}

fn dec_col_tile(mr: usize, w_q8: bool) -> usize {
    if w_q8 {
        if mr == 1 {
            DEC_COL_TILE
        } else {
            DEC_M1_COL_TILE
        }
    } else if mr == 1 {
        DEC_M1_COL_TILE
    } else {
        DEC_COL_TILE
    }
}

fn up_mix_threads(k: &HcUpMix) -> usize {
    if k.w_q8
        && (k.rocm_r16 || dec_mr(k.rows, flag_bf16(k.flags, 0), true, k.rocm, false).is_some())
    {
        ROCM_Q8_DEC_THREADS
    } else {
        THREADS
    }
}

fn dec_mr(rows: usize, down_bf16: bool, w_q8: bool, rocm: bool, sm70: bool) -> Option<usize> {
    if !rocm && w_q8 {
        return None;
    }
    if w_q8 || sm70 {
        return match rows {
            1 => Some(1),
            2 => Some(2),
            3..=4 => Some(4),
            5..=8 => Some(8),
            9..=16 if !w_q8 && down_bf16 => Some(16),
            _ => None,
        };
    }
    match rows {
        1 => Some(1),
        2..=8 => Some(8),
        9..=16 if down_bf16 => Some(16),
        _ => None,
    }
}

/// Fused `mean_hc(hn * sigmoid(down @ w_up))` for 4-stream HyperConn.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "rocm_hc_up_mix" } else { "cuda_hc_up_mix" },
    sizes = [self.rows, self.hidden, self.k],
    work = self.rows * HC_STREAMS * self.hidden * self.k,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = takes_mix(self, input, form),
    emits = gives(self.flags, form),
    needs = hc_up_mix_needs(self),
    source = hc_up_mix_source(self),
    launches = hc_up_mix_launches,
    load = hc_up_mix_load,
    load_key = load_key((self.rows, self.hidden, self.k, self.flags, self.w_q8, self.rocm_r16, self.tune, (self.tile, self.rocm, self.sm70, self.rocm_waves, self.rocm_pf, self.hn_cache, self.recompute_hn, self.extra_reads, self.post_bf16, self.gain_bf16))),
    row_plan = up_mix_row_plan(self),
    slice_rows = up_mix_slice_rows(self, rows),
    pdl,
)]
struct HcUpMix {
    rows: usize,
    hidden: usize,
    k: usize,
    /// Bitmask: bit0=down_bf16, bit1=hn_bf16, bit2=out_bf16.
    flags: u8,
    w_q8: bool,
    rocm_r16: bool,
    tune: Option<base::Tune>,
    /// The CUDA group, in place of 64 x 32.
    tile: Option<Tile>,
    rocm: bool,
    sm70: bool,
    rocm_waves: Option<usize>,
    rocm_pf: RocmPfTune,
    /// Keep `hn` cached in L2 inside row strips.
    hn_cache: bool,
    /// Recomputes `hn` from `hyper_next`, `gain`, and `inv_rms`.
    recompute_hn: bool,
    /// Whether `post_id` and `gain_id` are appended to reads.
    extra_reads: bool,
    post_bf16: bool,
    gain_bf16: bool,
}

/// Unpacks `q8_0` up-mix weights to BF16 outside strips.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_up_mix_unpack",
    sizes = [self.hidden, self.k],
    work = HC_STREAMS * self.hidden * self.k,
    guess = GUESS * 0.01,
    order = Order::PerConfig,
    accepts = input == 0 && form.name() == "q8_0",
    emits = form.name() == BF16_FORM.name(),
    needs = needs(Backend::Cuda, 16_384, THREADS),
    source = PORT.source(self.tune, "cuda_hc_up_mix_unpack"),
    launches = up_mix_unpack_launches,
    load = up_mix_unpack_load,
    load_key = load_key((self.hidden, self.k, self.tune)),
    pdl,
)]
struct HcUpMixUnpack {
    hidden: usize,
    k: usize,
    tune: base::Tune,
}

fn up_mix_unpack_launches(u: &HcUpMixUnpack, step: &Step) -> Vec<Launch> {
    let groups = (HC_STREAMS * u.hidden * u.k) / 32;
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(groups)],
        shape: Shape::grid((groups.div_ceil(THREADS), 1), THREADS),
    }]
}

fn up_mix_unpack_load(u: &HcUpMixUnpack, _: usize) -> Option<Load> {
    let w_elems = HC_STREAMS * u.hidden * u.k;
    let groups = (w_elems / 32).div_ceil(THREADS);
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: 1.0,
        reads: vec![(w_elems / 32 * 34) as f64],
        written: (2 * w_elems) as f64,
        flight: THREADS as f64,
        ..Load::default()
    })
}

fn up_mix_row_plan(k: &HcUpMix) -> Option<tessera_lower::RowPlan> {
    if k.rocm
        || k.rows == 0
        || dec_mr(k.rows, flag_bf16(k.flags, 0), k.w_q8, k.rocm, k.sm70).is_some()
    {
        return None;
    }
    let bm = k.tile.map_or(64, |t| t.side);
    let row_reads = match (k.extra_reads, k.recompute_hn) {
        (true, true) => 0b1001,
        (true, false) => 0b1101,
        (false, _) => 0b0101,
    };
    let packed_reads = if k.recompute_hn { 0b0100 } else { 0 };
    let stream_reads = if k.extra_reads && !k.recompute_hn {
        0b1000
    } else {
        0
    };
    Some(tessera_lower::RowPlan {
        rows: k.rows,
        align: if k.rows.is_multiple_of(bm) { bm } else { 1 },
        min_rows: bm.max(32),
        row_reads,
        packed_reads,
        packed_writes: 0,
        stream_reads,
        stream_writes: 1,
    })
}

fn up_mix_slice_rows(k: &HcUpMix, rows: usize) -> Option<(tessera_lower::KernelRef, Vec<usize>)> {
    let rp = up_mix_row_plan(k)?;
    (rows >= rp.min_rows).then(|| {
        (
            tessera_lower::KernelRef::new(HcUpMix {
                rows,
                tile: k.tile.map(|t| Tile { unpack: false, ..t }),
                hn_cache: !k.recompute_hn,
                ..*k
            }),
            Vec::new(),
        )
    })
}

fn hc_up_mix_needs(k: &HcUpMix) -> Needs {
    let dec = dec_mr(k.rows, flag_bf16(k.flags, 0), k.w_q8, k.rocm, k.sm70);
    let smem = match (k.rocm_r16, dec, k.rocm, k.w_q8) {
        (true, _, true, true) => ROCM_Q8_R16_SMEM,
        (false, Some(_), true, true) => ROCM_Q8_DEC_SMEM,
        (false, Some(mr), _, false) => mr * HC_STREAMS * dec_col_tile(mr, false) * 4,
        (false, None, true, _) => ROCM_UP_MIX_SMEM,
        _ => k.tile.map_or(UP_MIX_SMEM, |_| TILE_SMEM),
    };
    let backend = if k.rocm { Backend::Rocm } else { Backend::Cuda };
    Needs {
        tile: k.rocm && (k.rocm_r16 || dec.is_none()),
        fp16_tile: !k.rocm,
        ..needs(backend, smem, up_mix_threads(k))
    }
}

fn rocm_source(k: &HcUpMix, sym: &'static str) -> Source {
    let mut defs: Vec<(&'static str, usize)> = Vec::new();
    if let Some(v) = k.rocm_waves {
        defs.push(("HCM_DEC_WAVES", v));
    }
    if k.rocm_pf.nt_hn != DEF_NT_HN {
        defs.push(("HCM_NT_HN", k.rocm_pf.nt_hn));
    }
    if k.rocm_pf.fast_sig != DEF_FAST_SIG {
        defs.push(("HCM_FAST_SIG", k.rocm_pf.fast_sig));
    }
    if k.rocm_pf.pf_waves > 0 {
        defs.push(("HCM_PF_WAVES", k.rocm_pf.pf_waves));
    }
    Source::rocm(cuda_prefixed(rocm_text(), defs), sym)
}

fn sized<const N: usize>(src: Source, sizes: [(&'static str, usize); N]) -> Source {
    let define = |src, (name, value)| with_cuda_define(src, name, value);
    sizes.into_iter().fold(src, define)
}

fn hc_up_mix_source(k: &HcUpMix) -> Source {
    let down_bf16 = flag_bf16(k.flags, 0);
    if let (Some(t), Some(tile)) = (k.tune, k.tile) {
        let flags = if k.recompute_hn {
            (k.flags & !2) | (u8::from(k.post_bf16) << 1)
        } else {
            k.flags
        };
        if k.recompute_hn {
            let sizes = [
                ("HCM_FLAGS", usize::from(flags)),
                ("HCM_TILE", tile.side),
                ("HCM_HN_AHEAD", tile.ahead),
                ("HCM_HN_FLIGHT", tile.flight),
                ("HCM_UNPACK", usize::from(tile.unpack)),
                ("HCM_HN_CACHE", usize::from(k.hn_cache)),
                ("HCM_RECOMPUTE_HN", 1),
                ("HCM_GAIN_BF16", usize::from(k.gain_bf16)),
                ("HCM_TILE_CP", usize::from(tile.cp)),
            ];
            return sized(PORT.source(t, "cuda_hc_up_mix_tile_rn"), sizes);
        }
        let sizes = [
            ("HCM_FLAGS", usize::from(flags)),
            ("HCM_TILE", tile.side),
            ("HCM_HN_AHEAD", tile.ahead),
            ("HCM_HN_FLIGHT", tile.flight),
            ("HCM_UNPACK", usize::from(tile.unpack)),
            ("HCM_HN_CACHE", usize::from(k.hn_cache)),
            ("HCM_TILE_CP", usize::from(tile.cp)),
        ];
        return sized(PORT.source(t, "cuda_hc_up_mix_tile"), sizes);
    }
    if k.w_q8 {
        if let Some(t) = k.tune {
            if k.recompute_hn && down_bf16 {
                let sizes = [
                    ("HCM_RECOMPUTE_HN", 1),
                    ("HCM_GAIN_BF16", usize::from(k.gain_bf16)),
                ];
                return sized(PORT.source(t, "cuda_hc_up_mix_q8_bf16_rn"), sizes);
            }
            let sym = if down_bf16 {
                "cuda_hc_up_mix_q8_bf16"
            } else {
                "cuda_hc_up_mix_q8_f32"
            };
            return PORT.source(t, sym);
        }
        let dec = dec_mr(k.rows, down_bf16, true, true, false);
        let sym = if k.rocm_r16 {
            if down_bf16 {
                "rocm_hc_up_mix_q8_r16x16_bf16"
            } else {
                "rocm_hc_up_mix_q8_r16x16_f32"
            }
        } else {
            match (dec, down_bf16) {
                (Some(1), true) => "rocm_hc_up_mix_q8_dec_bf16_m1",
                (Some(2), true) => "rocm_hc_up_mix_q8_dec_bf16_m2",
                (Some(4), true) => "rocm_hc_up_mix_q8_dec_bf16_m4",
                (Some(_), true) => "rocm_hc_up_mix_q8_dec_bf16_m8",
                (Some(1), false) => "rocm_hc_up_mix_q8_dec_f32_m1",
                (Some(2), false) => "rocm_hc_up_mix_q8_dec_f32_m2",
                (Some(4), false) => "rocm_hc_up_mix_q8_dec_f32_m4",
                (Some(_), false) => "rocm_hc_up_mix_q8_dec_f32_m8",
                (None, true) => "rocm_hc_up_mix_q8_bf16",
                (None, false) => "rocm_hc_up_mix_q8_f32",
            }
        };
        return rocm_source(k, sym);
    }
    let dec = dec_mr(k.rows, down_bf16, false, k.rocm, k.sm70);
    let sym = match (dec, down_bf16) {
        (Some(1), true) => "cuda_hc_up_mix_dec_bf16_m1",
        (Some(2), true) => "cuda_hc_up_mix_dec_bf16_m2",
        (Some(4), true) => "cuda_hc_up_mix_dec_bf16_m4",
        (Some(8), true) => "cuda_hc_up_mix_dec_bf16_m8",
        (Some(_), true) => "cuda_hc_up_mix_dec_bf16_m16",
        (Some(1), false) => "cuda_hc_up_mix_dec_f32_m1",
        (Some(2), false) => "cuda_hc_up_mix_dec_f32_m2",
        (Some(4), false) => "cuda_hc_up_mix_dec_f32_m4",
        (Some(_), false) => "cuda_hc_up_mix_dec_f32_m8",
        (None, true) => "cuda_hc_up_mix_bf16",
        (None, false) => "cuda_hc_up_mix_f32",
    };
    match k.tune {
        Some(t) => PORT.source(t, sym),
        None => rocm_source(k, sym),
    }
}

/// Whether input `i` under `flags` may have form `f`.
fn takes(flags: u8, w_q8: bool, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => form_bf16(f) == Some(flag_bf16(flags, 0)),
        1 => f.name() == if w_q8 { "q8_0" } else { BF16_FORM.name() },
        2 => form_bf16(f) == Some(flag_bf16(flags, 1)),
        _ => false,
    }
}

fn takes_mix(k: &HcUpMix, i: usize, f: &dyn Stored) -> bool {
    match i {
        3 if k.extra_reads => form_bf16(f) == Some(k.post_bf16),
        4 if k.extra_reads => form_bf16(f) == Some(k.gain_bf16),
        _ => takes(k.flags, k.w_q8, i, f),
    }
}

fn gives(flags: u8, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(flag_bf16(flags, 2))
}

fn hc_up_mix_launches(k: &HcUpMix, step: &Step) -> Vec<Launch> {
    let (across, down) = if k.rocm_r16 {
        (k.hidden / 16, k.rows.div_ceil(16))
    } else if let Some(Tile { side, .. }) = k.tile {
        (k.hidden / side, k.rows.div_ceil(side))
    } else if let Some(mr) = dec_mr(k.rows, flag_bf16(k.flags, 0), k.w_q8, k.rocm, k.sm70) {
        (k.hidden / dec_col_tile(mr, k.w_q8), 1)
    } else {
        (k.hidden / 32, k.rows.div_ceil(64))
    };
    let shape = Shape::Grid {
        across,
        down,
        threads: up_mix_threads(k),
    };
    let flags = usize::from(if k.recompute_hn {
        (k.flags & !2) | (u8::from(k.post_bf16) << 1)
    } else {
        k.flags
    });
    let sizes = [k.rows, k.hidden, k.k, flags];
    if k.recompute_hn {
        let args = [
            step.read(0),
            step.read(1),
            step.read(3),
            step.read(4),
            step.read(2),
            step.out(),
        ]
        .into_iter()
        .chain(sizes.map(Arg::count))
        .collect();
        return vec![Launch { args, shape }];
    }
    let args = entry_args(step, [step.read(1), step.out()], sizes);
    vec![Launch { args, shape }]
}

/// The arguments of any up-mix entry.
fn entry_args(step: &Step, [weights, out]: [Arg; 2], sizes: [usize; 4]) -> Vec<Arg> {
    let ends = [step.read(0), weights, step.read(2), out];
    ends.into_iter().chain(sizes.map(Arg::count)).collect()
}

/// Bytes of `down`, the up weight and `hn`.
fn read_bytes([rows, hidden, k]: [usize; 3], flags: u8, w_q8: bool) -> Vec<f64> {
    let w_elems = HC_STREAMS * hidden * k;
    let w_bytes = if w_q8 {
        (w_elems / 32 * 34) as f64
    } else {
        (2 * w_elems) as f64
    };
    vec![
        flag_bytes(flags, 0, rows * k),
        w_bytes,
        flag_bytes(flags, 1, rows * HC_STREAMS * hidden),
    ]
}

fn hc_up_mix_load(k: &HcUpMix, _: usize) -> Option<Load> {
    let reads = read_bytes([k.rows, k.hidden, k.k], k.flags, k.w_q8);
    let written = flag_bytes(k.flags, 2, k.rows * k.hidden);
    let trips = k.k.div_ceil(64) as f64;
    if k.rocm_r16 {
        let groups = (k.hidden / 16) * k.rows.div_ceil(16);
        return Some(Load {
            threads: groups * ROCM_Q8_DEC_THREADS,
            group: ROCM_Q8_DEC_THREADS,
            trips,
            reads,
            written,
            flight: 512.0,
            group_bytes: ROCM_Q8_R16_SMEM as f64,
            trip: Ops {
                bf16_flops: (2 * 16 * 64 * 64 / ROCM_Q8_DEC_THREADS) as f64,
                ..Ops::default()
            },
        });
    }
    if let Some(mr) = dec_mr(k.rows, flag_bf16(k.flags, 0), k.w_q8, k.rocm, k.sm70) {
        let tile = dec_col_tile(mr, k.w_q8);
        let groups = k.hidden / tile;
        let dec_trips = if k.w_q8 || mr == 1 {
            k.k.div_ceil(256) as f64
        } else {
            trips
        };
        let group_bytes = if k.w_q8 {
            ROCM_Q8_DEC_SMEM
        } else {
            mr * HC_STREAMS * tile * 4
        } as f64;
        let threads = up_mix_threads(k);
        return Some(Load {
            threads: groups * threads,
            group: threads,
            trips: dec_trips,
            reads,
            written,
            flight: 512.0,
            group_bytes,
            trip: Ops {
                float: (8 * k.rows) as f64,
                loads: 1.0,
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        });
    }
    let (r, c, depth) = match k.tile {
        Some(tile) => (tile.side, tile.side, tile.depth()),
        None => (64, 32, 64),
    };
    let groups = (k.hidden / c) * k.rows.div_ceil(r);
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: k.k.div_ceil(depth) as f64,
        reads,
        written,
        flight: 512.0,
        group_bytes: hc_up_mix_needs(k).group_bytes as f64,
        trip: Ops {
            bf16_flops: (2 * r * c * HC_STREAMS * depth / THREADS) as f64,
            ..Ops::default()
        },
    })
}

/// The same for few rows, straight from `q8_0` codes.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_up_mix",
    sizes = [self.rows, self.hidden, self.k],
    work = self.rows * HC_STREAMS * self.hidden * self.k,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = takes(self.flags, true, input, form),
    emits = gives(self.flags, form),
    needs = Needs { fp16_tile: true, ..needs(Backend::Cuda, self.group_bytes(), 32 * self.warps) },
    source = q8_dec_source(self),
    launches = q8_dec_launches,
    load = q8_dec_load,
    load_key = load_key((self.rows, self.hidden, self.k, self.flags, self.warps, self.tune)),
    // No `pdl`, which costs time behind `cuda_int8_g`.
)]
struct HcUpMixQ8Dec {
    rows: usize,
    hidden: usize,
    k: usize,
    /// As in `HcUpMix`.
    flags: u8,
    /// Warps of a group, each with four columns.
    warps: usize,
    tune: base::Tune,
}

impl HcUpMixQ8Dec {
    /// The kernel the knobs set for `site`, if it fits.
    fn at(knobs: &CudaTune, site: &Site, flags: u8, tune: base::Tune) -> Option<Self> {
        let ([rows, hidden, k], warps) = (site.sizes, knobs.dec_warps());
        // One FP32 row stays exact in FP32.
        let fits = site.w_q8
            && matches!(warps, 4 | 8)
            && (site.bf16[0] || rows >= knobs.dec_min_rows())
            && hidden.is_multiple_of(4 * warps)
            && k.is_multiple_of(CODES_K);
        fits.then_some(Self {
            rows,
            hidden,
            k,
            flags,
            warps,
            tune,
        })
    }

    /// Rows and columns of a group.
    fn span(&self) -> [usize; 2] {
        [self.rows.next_power_of_two().clamp(8, 32), 4 * self.warps]
    }

    fn group_bytes(&self) -> usize {
        let [rows, cols] = self.span();
        rows * CODES_DOWN + cols * HC_STREAMS * CODES
    }
}

fn q8_dec_source(k: &HcUpMixQ8Dec) -> Source {
    let sizes = [
        ("HCM_FLAGS", usize::from(k.flags)),
        ("HCM_DEC_ROWS", k.span()[0]),
        ("HCM_DEC_WARPS", k.warps),
    ];
    sized(PORT.source(k.tune, "cuda_hc_up_mix_q8_dec"), sizes)
}

fn q8_dec_launches(k: &HcUpMixQ8Dec, step: &Step) -> Vec<Launch> {
    let [rows, cols] = k.span();
    let sizes = [k.rows, k.hidden, k.k, usize::from(k.flags)];
    vec![Launch {
        args: entry_args(step, [step.read(1), step.out()], sizes),
        shape: Shape::grid((k.hidden / cols, k.rows.div_ceil(rows)), 32 * k.warps),
    }]
}

fn q8_dec_load(k: &HcUpMixQ8Dec, _: usize) -> Option<Load> {
    let ([rows, cols], group) = (k.span(), 32 * k.warps);
    Some(Load {
        threads: k.hidden / cols * k.rows.div_ceil(rows) * group,
        group,
        trips: (k.k / CODES_K) as f64,
        reads: read_bytes([k.rows, k.hidden, k.k], k.flags, true),
        written: flag_bytes(k.flags, 2, k.rows * k.hidden),
        flight: 512.0,
        group_bytes: k.group_bytes() as f64,
        trip: Ops {
            bf16_flops: (2 * rows * cols * HC_STREAMS * CODES_K / group) as f64,
            // Codes come in as whole cache lines.
            fresh: 1.0,
            ..Ops::default()
        },
    })
}

/// One up-mix site.
struct Site {
    /// Down rows, the up weight and `hn`.
    reads: [T; 3],
    /// Rows, hidden width and rank.
    sizes: [usize; 3],
    /// BF16 forms of down, `hn` and the output.
    bf16: [bool; 3],
    /// Whether the weight uses `q8_0`.
    w_q8: bool,
    /// Whether the matmul may compute in BF16.
    tiled: bool,
}

/// Traces `down` back through `Silu` and `Scale` to `Matmul`.
fn peel_down(tree: &Tree, mut id: T) -> Option<T> {
    for _ in 0..4 {
        id = peel_reshape(tree, id);
        match tree.node(id).term {
            Term::Op(Op::Matmul) => return Some(id),
            Term::Stage(Stage::Act(Act::Silu) | Stage::Scale(_)) => {
                id = tree.node(id).args[0];
            }
            _ => return None,
        }
    }
    None
}

/// Finds the sole `hc_up_mix` peer reading `hn_id`.
pub(crate) fn find_up_mix(
    tree: &Tree,
    [hn_id, dn_at, mat_id, dn_branch]: [T; 4],
    [rows, hc, hidden]: [usize; 3],
) -> Option<T> {
    if hc != HC_STREAMS {
        return None;
    }
    let mut others = tree
        .users(hn_id)
        .iter()
        .copied()
        .filter(|&u| u != mat_id && u != dn_branch);
    let u0 = others.next()?;
    if others.next().is_some() {
        return None;
    }
    let mut cur = u0;
    for _ in 0..6 {
        if let Some(Named {
            inputs: [down, _, hn_arg],
            outputs: [mix],
            values: [],
            counts: [],
            taps: [],
            ..
        }) = Named::find(tree, cur, &UP_MIX)
        {
            let ok = mix == cur
                && tree.root(cur)
                && dn_at.0 < cur.0
                && peel_reshape(tree, hn_arg) == hn_id
                && peel_down(tree, down) == Some(dn_at)
                && tree.elements(cur) == rows * hidden;
            return ok.then_some(cur);
        }
        let &[next] = tree.users(cur) else {
            break;
        };
        cur = next;
    }
    None
}

/// Upstream `dn_id`, `post_id`, and `gain_id` for `hn` recompute.
fn recompute_peer(tree: &Tree, at: T, site: &Site) -> Option<(T, T, T, bool, bool)> {
    let ([rows, hidden, _], [_, h_bf16, _]) = (site.sizes, site.bf16);
    if !h_bf16 {
        return None;
    }
    let hn_id = peel_reshape(tree, site.reads[2]);
    let dn_id = peel_down(tree, site.reads[0])?;
    if dn_id.0 >= at.0 || peel_reshape(tree, tree.node(dn_id).args[0]) != hn_id {
        return None;
    }
    let info = crate::hc_post::post_norm_info(tree, hn_id)?;
    let ok = info.rows == rows
        && info.hc == HC_STREAMS
        && info.hidden == hidden
        && tree.root(info.post_id)
        && tree.leaf(info.gain_id);
    ok.then_some((
        dn_id,
        info.post_id,
        info.gain_id,
        info.post_bf16,
        info.gain_bf16,
    ))
}

/// The kernel for `site`, if one fits.
fn fused(tree: &Tree, at: T, site: &Site, rocm: bool) -> Option<Vec<Draft>> {
    let ([rows, hidden, k], [d_bf16, h_bf16, o_bf16]) = (site.sizes, site.bf16);
    let sm70 = !rocm && tree.chip == "sm_70";
    let target = plan_target(tree, rows);
    let cuda = CudaTune::at(&tree.knobs, target);
    let dec = dec_mr(rows, d_bf16, site.w_q8, rocm, sm70);
    if !rocm && dec.is_none() && !d_bf16 && !site.tiled {
        return None;
    }
    let flags = u8::from(d_bf16) | (u8::from(h_bf16) << 1) | (u8::from(o_bf16) << 2);
    let early = !rocm && !sm70 && dec.is_none() && tree.weighed(site.reads[1]);
    if early {
        let tune = PORT.tune(&tree.knobs, &target);
        let codes = HcUpMixQ8Dec::at(&cuda, site, flags, tune);
        if let Some(kernel) = codes.filter(|k| k.group_bytes() <= tree.group_bytes) {
            return Some(vec![Draft::new(kernel, site.reads, rows * hidden)]);
        }
    }
    if !rocm && site.w_q8 && rows < cuda.q8_min_rows() {
        return None;
    }
    let tile = early.then(|| Tile::at(&cuda, site)).flatten();
    let (tune, rocm_waves, rocm_r16, rocm_pf) = if rocm {
        let rt = RocmTune::at(&tree.knobs, target);
        let r16 = site.w_q8 && rows >= rt.wmma_min_m() && rows <= rt.wmma_max_m();
        let prefill = !r16 && dec.is_none();
        let pf = RocmPfTune {
            nt_hn: if prefill { rt.nt_hn() } else { DEF_NT_HN },
            fast_sig: rt.fast_sig(),
            pf_waves: if prefill { rt.pf_waves() } else { 0 },
        };
        (None, rt.waves_per_eu(), r16, pf)
    } else {
        (
            Some(PORT.tune(&tree.knobs, &target)),
            None,
            false,
            RocmPfTune::default(),
        )
    };
    let hoist_unpack = matches!(tile, Some(Tile { unpack: true, .. }));
    let peer = if !rocm && (tile.is_some() || (site.w_q8 && d_bf16 && dec.is_none())) {
        recompute_peer(tree, at, site)
    } else {
        None
    };
    let (extra_reads, post_bf16, gain_bf16) =
        peer.map_or((false, false, false), |p| (true, p.3, p.4));
    let kernel = HcUpMix {
        rows,
        hidden,
        k,
        flags,
        w_q8: site.w_q8 && !hoist_unpack,
        rocm_r16,
        tune,
        tile,
        rocm,
        sm70,
        rocm_waves,
        rocm_pf,
        hn_cache: false,
        recompute_hn: false,
        extra_reads,
        post_bf16,
        gain_bf16,
    };
    let mut reads = vec![
        Read::Node(site.reads[0]),
        if hoist_unpack {
            Read::Draft(0)
        } else {
            Read::Node(site.reads[1])
        },
        Read::Node(site.reads[2]),
    ];
    if let Some((_, post_id, gain_id, _, _)) = peer {
        reads.push(Read::Node(post_id));
        reads.push(Read::Node(gain_id));
    }
    let mut mix_draft = Draft::new(kernel, reads, rows * hidden);
    if let Some((dn_id, _, _, _, _)) = peer {
        let rn = HcUpMix {
            recompute_hn: true,
            ..kernel
        };
        mix_draft = mix_draft.when_chosen_form((dn_id, "cuda_int8_g", F32_FORM, false), rn);
    }
    if hoist_unpack {
        let unpack = HcUpMixUnpack {
            hidden,
            k,
            tune: tune?,
        };
        let unpack_draft = Draft::new(unpack, [site.reads[1]], HC_STREAMS * hidden * k);
        return Some(vec![unpack_draft, mix_draft]);
    }
    Some(vec![mix_draft])
}

/// Declares what one backend's up-mix rule reads.
macro_rules! up_mix_want {
    ($id:ident, $rule:literal) => {
        tessera_composites::want! {
            /// The gated mean of HyperConn streams.
            const $id = $rule reads "hc_up_mix" {
                inputs: ["down", "up", "x"],
                outputs: ["mix"],
                values: [],
                bodies: [0x0dc2_72b6_2fbf_eb5a, 0x8425_74fb_4c54_a4d4],
            }
        }
    };
}
up_mix_want!(UP_MIX, "cuda_hc_up_mix");
up_mix_want!(ROCM_UP_MIX, "rocm_hc_up_mix");

fn check_named(tree: &Tree, at: T, want: &Want, rocm: bool) -> Option<Vec<Draft>> {
    let Named {
        inputs: [down, w, hn],
        outputs: [mix],
        values: [],
        counts: [],
        taps: [],
        compute,
        body: _,
    } = Named::find(tree, at, want)?;
    let &hidden = tree.node(mix).shape.last()?;
    let w_name = tree.node(w).form.name();
    let w_q8 = w_name == "q8_0";
    if !tree.leaf(w) || (!w_q8 && w_name != BF16_FORM.name()) {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let k_align = if w_q8 { 32 } else { 16 };
    let widths = [hidden, k].iter().all(|&d| d > 0 && d <= MAX_DIM);
    if !widths
        || !hidden.is_multiple_of(32)
        || !k.is_multiple_of(k_align)
        || n != HC_STREAMS * hidden
    {
        return None;
    }
    let rows = tree.elements(mix) / hidden;
    if rows == 0
        || rows > MAX_ROWS
        || tree.node(down).shape.last() != Some(&k)
        || tree.elements(down) != rows * k
        || tree.elements(hn) != rows * n
    {
        return None;
    }
    let forms = [down, hn, mix].map(|t| form_bf16(tree.node(t).form));
    let site = Site {
        reads: [down, w, hn],
        sizes: [rows, hidden, k],
        bf16: [forms[0]?, forms[1]?, forms[2]?],
        w_q8,
        tiled: compute == Some(Compute::Bf16),
    };
    fused(tree, at, &site, rocm)
}

fn check_hc_up_mix(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_named(tree, at, &UP_MIX, false).map(Ok)
}

fn check_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_named(tree, at, &ROCM_UP_MIX, true).map(Ok)
}

cuda_rule!("cuda_hc_up_mix", check = check_hc_up_mix);
rocm_rule!("rocm_hc_up_mix", check = check_rocm);
