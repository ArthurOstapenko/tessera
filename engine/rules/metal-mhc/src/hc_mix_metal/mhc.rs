//! Fused Metal 4-stream manifold Hyper-Connections (mHC) lowering.

mod fuse;
mod sites;

use super::{DI_THREADS, PORT, THREADS, base, m4_source};
use sites::{
    bit_form, match_post_mix, match_pre_mix, match_pre_norm, match_rms_proj, match_scale_bias,
    match_sinkhorn, pack_bf16,
};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key,
    plan_target,
};

const WIDE_RMS_PROJ_ROWS: usize = 16;
const WIDE_RMS_TILE_MIN: usize = 128;
const WIDE_RMS_TILE_ROWS: usize = 4;
const NAX_RMS_PROJ_ROWS: usize = 64;
const NAX_RMS_SMEM: usize = 2 * 32 * 72 * 2 + 32 * 4;
const NAX_RMS_F32W_SMEM: usize = 2 * 16 * 136 * 2 + 2 * 24 * 136 * 2 + 16 * 4;

tessera_lower::knob_table! {
    kernel "metal_mhc_rms_proj" as RmsProjTune;
    wide_rms_proj_rows = WIDE_RMS_PROJ_ROWS, knob 1..=127;
    wide_rms_sp = 0, knob 0..=3;
    wide_rms_sp = 1, chip "applegpu_g17d";
    nax_min_rows = NAX_RMS_PROJ_ROWS, knob 1..=4096;
}

fn pre_norm_threads(rows: usize, dim: usize) -> usize {
    let step = if dim.is_multiple_of(8) { 8 } else { 4 };
    let chunks = (dim / step).max(1);
    if rows <= 32 {
        chunks.div_ceil(32).clamp(1, 32) * 32
    } else if chunks <= 512 {
        chunks.div_ceil(32).clamp(1, 16) * 32
    } else if chunks <= 768 {
        chunks.div_ceil(2).div_ceil(32) * 32
    } else {
        DI_THREADS
    }
}

fn mix_2d_grid(rows: usize, dim: usize) -> (usize, usize) {
    let step = if dim.is_multiple_of(8) { 8 } else { 4 };
    let chunks = (dim / step).max(1);
    if rows <= 8 {
        (chunks.div_ceil(32).clamp(1, 20), 32)
    } else if rows <= 32 {
        (chunks.div_ceil(64).clamp(1, 10), 64)
    } else if rows < 80 {
        (chunks.div_ceil(DI_THREADS).clamp(1, 2), DI_THREADS)
    } else {
        (1, DI_THREADS)
    }
}

#[derive(Clone, Copy, Debug)]
enum MhcOp {
    RmsProj {
        k: usize,
        eps: f32,
        wide_rows: usize,
        wide_sp: usize,
        nax: bool,
    },
    PreNorm(usize, (usize, usize), f32, f32),
    PreMix(usize, (usize, usize), f32),
    Sinkhorn(usize, (usize, usize), f32),
    PostMix {
        dim: usize,
        span: (usize, usize),
        scale: f32,
        sig: bool,
        sh: Option<(usize, (usize, usize), f32)>,
    },
    ScaleBias,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.name(),
    sizes = self.sizes(),
    work = self.work(),
    guess = self.guess(),
    order = Order::PerConfig,
    accepts = mhc_accepts,
    emits = mhc_emits,
    needs = self.needs(),
    source = self.source(),
    launches = mhc_launches,
    load = mhc_load,
    load_key = load_key((self.rows, self.key_tag(), self.mask, self.tune)),
)]
struct MetalMhc {
    rows: usize,
    op: MhcOp,
    mask: u32,
    tune: base::Tune,
}

impl MetalMhc {
    fn w_bf16(&self) -> bool {
        ((self.mask >> 4) & 1) != 0
    }

    fn nax_smem(&self) -> usize {
        if self.w_bf16() {
            NAX_RMS_SMEM
        } else {
            NAX_RMS_F32W_SMEM
        }
    }

    fn nax_rows(&self) -> usize {
        if self.w_bf16() { 32 } else { 16 }
    }

    fn is_wide_rms(&self) -> bool {
        matches!(self.op, MhcOp::RmsProj { wide_rows, nax: false, .. } if self.rows > wide_rows)
    }

    fn rms_tile(&self) -> Option<(usize, usize, &'static str)> {
        let MhcOp::RmsProj {
            wide_rows,
            nax: false,
            ..
        } = self.op
        else {
            return None;
        };
        if self.rows >= WIDE_RMS_TILE_MIN {
            return None;
        }
        if self.rows > wide_rows {
            Some(match self.rows {
                ..=32 => (2, 3, "metal_mhc_rms_wide"),
                33..=64 => (4, 3, "metal_mhc_rms_t4x3"),
                _ => (8, 2, "metal_mhc_rms_t8x2"),
            })
        } else {
            match self.rows {
                ..=4 => None,
                5..=6 => Some((2, 1, "metal_mhc_rms_t2x1")),
                _ => Some((4, 1, "metal_mhc_rms_t4x1")),
            }
        }
    }

    fn wide_rms_sp(&self) -> usize {
        match self.op {
            MhcOp::RmsProj {
                k,
                wide_sp,
                nax: false,
                ..
            } if self.rows >= WIDE_RMS_TILE_MIN => {
                if wide_sp == 1 && !k.is_multiple_of(4) {
                    3
                } else {
                    wide_sp
                }
            }
            _ => 0,
        }
    }

    fn wide_rms_tile(&self) -> usize {
        match self.wide_rms_sp() {
            3 => 2,
            2 => 8,
            1 => 4,
            _ if self.rows >= WIDE_RMS_TILE_MIN => WIDE_RMS_TILE_ROWS,
            _ => 1,
        }
    }

    fn name(&self) -> &'static str {
        if let Some((_, _, name)) = self.rms_tile() {
            return name;
        }
        match self.op {
            MhcOp::RmsProj { nax: true, .. } if self.w_bf16() => "metal_mhc_rms_nax",
            MhcOp::RmsProj { nax: true, .. } => "mhcm_rms_nax_f32w",
            MhcOp::RmsProj { .. } if self.wide_rms_sp() == 3 => "metal_mhc_rms_wide_1p2",
            MhcOp::RmsProj { .. } if self.wide_rms_sp() == 2 => "metal_mhc_rms_wide_sp8",
            MhcOp::RmsProj { .. } if self.wide_rms_sp() == 1 => "metal_mhc_rms_wide_sp4",
            MhcOp::RmsProj { .. } if self.rows >= WIDE_RMS_TILE_MIN => "metal_mhc_rms_wide4",
            MhcOp::RmsProj { .. } => "metal_mhc_rms_proj",
            MhcOp::PreMix(..) => "metal_mhc_pre_mix",
            MhcOp::PreNorm(..) => "metal_mhc_pre_norm",
            MhcOp::Sinkhorn(..) => "metal_mhc_sinkhorn",
            MhcOp::PostMix { .. } => "metal_mhc_post_mix",
            MhcOp::ScaleBias => "metal_mhc_scale_bias",
        }
    }

    fn source(&self) -> Source {
        match self.op {
            MhcOp::RmsProj { nax: true, .. } => m4_source(self.tune, self.name()),
            MhcOp::RmsProj { nax: false, .. } => PORT.source(self.tune, self.name()),
            _ => crate::mhc_fuse::source(self.name()),
        }
    }

    fn sizes(&self) -> [usize; 2] {
        match self.op {
            MhcOp::RmsProj { k, .. } => [self.rows, k],
            MhcOp::PreMix(d, ..) | MhcOp::PreNorm(d, ..) | MhcOp::PostMix { dim: d, .. } => {
                [self.rows, d]
            }
            MhcOp::Sinkhorn(iters, ..) => [self.rows, iters],
            MhcOp::ScaleBias => [self.rows, 24],
        }
    }

    fn work(&self) -> usize {
        match self.op {
            MhcOp::RmsProj { k, .. } => self.rows * 24 * k,
            MhcOp::PreMix(d, ..) | MhcOp::PreNorm(d, ..) | MhcOp::PostMix { dim: d, .. } => {
                self.rows * 4 * d
            }
            MhcOp::Sinkhorn(iters, ..) => self.rows * 16 * iters,
            MhcOp::ScaleBias => self.rows * 48,
        }
    }

    fn guess(&self) -> f64 {
        match self.op {
            MhcOp::RmsProj { .. } | MhcOp::PreMix(..) => GUESS * 0.05,
            MhcOp::PostMix { sh: Some(_), .. } => GUESS * 0.08,
            _ => GUESS * 0.1,
        }
    }

    fn needs(&self) -> Needs {
        if let Some((rm, nc, _)) = self.rms_tile() {
            return Needs::metal(DI_THREADS, (nc + 1) * rm * (DI_THREADS / 32) * 4);
        }
        match self.op {
            MhcOp::RmsProj { nax: true, .. } => Needs {
                msl_bfloat: true,
                tensor_ops: true,
                ..Needs::metal(THREADS, self.nax_smem())
            },
            MhcOp::RmsProj { .. } if self.wide_rms_sp() == 3 => Needs::metal(DI_THREADS, 0),
            MhcOp::RmsProj { .. } if self.wide_rms_sp() > 0 => {
                Needs::metal(DI_THREADS, self.wide_rms_tile() * 1024 + 32)
            }
            MhcOp::RmsProj { .. } if self.is_wide_rms() => Needs::metal(THREADS, 0),
            MhcOp::RmsProj { .. } => Needs::metal(DI_THREADS, 64),
            MhcOp::PreMix(dim, ..) => Needs::metal(mix_2d_grid(self.rows, dim).1, 16),
            MhcOp::PostMix { dim, .. } => Needs::metal(mix_2d_grid(self.rows, dim).1, 84),
            MhcOp::Sinkhorn(..) => Needs::metal(THREADS, 0),
            MhcOp::PreNorm(dim, ..) => Needs::metal(pre_norm_threads(self.rows, dim), 144),
            MhcOp::ScaleBias => Needs::metal(DI_THREADS, 0),
        }
    }

    fn key_tag(&self) -> (u8, usize, usize, usize) {
        if let Some((rm, nc, _)) = self.rms_tile() {
            let MhcOp::RmsProj { k, .. } = self.op else {
                unreachable!()
            };
            return (8, k, rm, nc);
        }
        match self.op {
            MhcOp::RmsProj { k, nax, .. } => (
                u8::from(nax) * 7,
                k,
                usize::from(self.is_wide_rms()),
                self.wide_rms_sp(),
            ),
            MhcOp::PreMix(d, (s, o), _) => (1, d, s, o),
            MhcOp::PreNorm(d, (s, o), ..) => (6, d, s, o),
            MhcOp::Sinkhorn(iters, (s, o), _) => (2, iters, s, o),
            MhcOp::PostMix {
                dim: d,
                span: (s, o),
                sig,
                sh,
                ..
            } => (
                3 + u8::from(sig) + u8::from(sh.is_some()) * 8,
                d,
                s,
                o + sh.map_or(0, |(it, (st, so), _)| (it << 16) ^ (st << 8) ^ so),
            ),
            MhcOp::ScaleBias => (5, 24, 0, 0),
        }
    }
}

fn mhc_accepts(k: &MetalMhc, i: usize, f: &dyn Stored) -> bool {
    match k.op {
        MhcOp::RmsProj { .. } => match i {
            0 => bit_form(k.mask, 0, f),
            1 => bit_form(k.mask, 4, f),
            2 => bit_form(k.mask, 1, f),
            3 => bit_form(k.mask, 2, f),
            _ => false,
        },
        MhcOp::PreMix(..) => i < 2 && bit_form(k.mask, i as u32, f),
        MhcOp::PreNorm(..) => i < 3 && bit_form(k.mask, i as u32, f),
        MhcOp::Sinkhorn(..) => i == 0 && bit_form(k.mask, 0, f),
        MhcOp::PostMix { .. } => i < 4 && bit_form(k.mask, i as u32, f),
        MhcOp::ScaleBias => i < 3 && bit_form(k.mask, i as u32, f),
    }
}

fn mhc_emits(k: &MetalMhc, f: &dyn Stored) -> bool {
    let bit = match k.op {
        MhcOp::RmsProj { .. } | MhcOp::PreNorm(..) | MhcOp::ScaleBias => 3,
        MhcOp::PreMix(..) => 2,
        MhcOp::Sinkhorn(..) => 1,
        MhcOp::PostMix { .. } => 4,
    };
    bit_form(k.mask, bit, f)
}

fn mhc_load(k: &MetalMhc, _: usize) -> Option<Load> {
    let b = |bit: u32| if ((k.mask >> bit) & 1) != 0 { 2.0 } else { 4.0 };
    if let Some((rm, nc, _)) = k.rms_tile() {
        let MhcOp::RmsProj { k: depth, .. } = k.op else {
            unreachable!()
        };
        let smem = (nc + 1) * rm * (DI_THREADS / 32) * 4;
        return Some(Load {
            threads: (24 / nc) * k.rows.div_ceil(rm) * DI_THREADS,
            group: DI_THREADS,
            trips: depth.div_ceil(DI_THREADS * 8) as f64,
            reads: vec![(k.rows * depth) as f64 * b(0), (24 * depth) as f64 * b(4)],
            written: (k.rows * 24) as f64 * b(3),
            flight: 512.0,
            group_bytes: smem as f64,
            ..Load::default()
        });
    }
    Some(match k.op {
        MhcOp::RmsProj {
            k: depth,
            nax: true,
            ..
        } => {
            let (tile, bk) = (k.nax_rows(), if k.w_bf16() { 64 } else { 128 });
            let mut load = Load {
                threads: k.rows.div_ceil(tile) * THREADS,
                group: THREADS,
                trips: depth.div_ceil(bk) as f64,
                reads: vec![(k.rows * depth) as f64 * b(0), (24 * depth) as f64 * b(4)],
                written: (k.rows * 24) as f64 * b(3),
                flight: 512.0,
                group_bytes: k.nax_smem() as f64,
                ..Load::default()
            };
            load.trip.tensor_flops = (2 * tile * 24 * bk / THREADS) as f64;
            load
        }
        MhcOp::RmsProj { k: depth, .. } if k.is_wide_rms() => {
            let sm = k.wide_rms_sp() == 1 || k.wide_rms_sp() == 2;
            let sp = k.wide_rms_sp() > 0;
            let row_tiles = k.rows.div_ceil(k.wide_rms_tile());
            let group = if sp { DI_THREADS } else { THREADS };
            Load {
                threads: (if sp { 1 } else { 2 }) * row_tiles * group,
                group,
                trips: depth.div_ceil(256) as f64,
                reads: vec![(k.rows * depth) as f64 * b(0), (24 * depth) as f64 * b(4)],
                written: (k.rows * 24) as f64 * b(3),
                flight: 256.0,
                group_bytes: if sm {
                    (k.wide_rms_tile() * 1024 + 32) as f64
                } else {
                    0.0
                },
                ..Load::default()
            }
        }
        MhcOp::RmsProj { k: depth, .. } => Load {
            threads: 24 * k.rows * DI_THREADS,
            group: DI_THREADS,
            trips: depth.div_ceil(DI_THREADS * 8) as f64,
            reads: vec![(k.rows * depth) as f64 * b(0), (24 * depth) as f64 * b(4)],
            written: (k.rows * 24) as f64 * b(3),
            flight: 512.0,
            group_bytes: 64.0,
            ..Load::default()
        },
        MhcOp::PreMix(dim, ..) => {
            let (bx, thr) = mix_2d_grid(k.rows, dim);
            let step = if dim.is_multiple_of(8) { 8 } else { 4 };
            Load {
                threads: bx * k.rows.max(1) * thr,
                group: thr,
                trips: (dim / step).div_ceil(bx * thr).max(1) as f64,
                trip: Ops {
                    loads: 4.0,
                    stores: 1.0,
                    float: 7.0,
                    width: (step * 2) as f64,
                    ..Ops::default()
                },
                reads: vec![(k.rows * 4 * dim) as f64 * b(0)],
                written: (k.rows * dim) as f64 * b(2),
                flight: 512.0,
                group_bytes: 16.0,
            }
        }
        MhcOp::PreNorm(dim, ..) => {
            let thr = pre_norm_threads(k.rows, dim);
            let step = if dim.is_multiple_of(8) { 8 } else { 4 };
            Load {
                threads: k.rows.max(1) * thr,
                group: thr,
                trips: (dim / step).div_ceil(thr).max(1) as f64,
                trip: Ops {
                    loads: 5.0,
                    stores: 1.0,
                    float: 11.0,
                    width: (step * 2) as f64,
                    ..Ops::default()
                },
                reads: vec![
                    (k.rows * 4 * dim) as f64 * b(0)
                        + (k.rows * 4) as f64 * b(1)
                        + dim as f64 * b(2),
                ],
                written: (k.rows * dim) as f64 * b(3),
                flight: 128.0,
                group_bytes: 144.0,
            }
        }
        MhcOp::Sinkhorn(iters, ..) => {
            let elems = (k.rows * 16) as f64;
            Load {
                threads: k.rows.div_ceil(8) * THREADS,
                group: THREADS,
                trips: iters as f64,
                trip: Ops {
                    float: 8.0,
                    special: 2.0,
                    ..Ops::default()
                },
                reads: vec![elems * b(0)],
                written: elems * b(1),
                flight: 16.0,
                ..Load::default()
            }
        }
        MhcOp::PostMix { dim, .. } => {
            let (bx, thr) = mix_2d_grid(k.rows, dim);
            let step = if dim.is_multiple_of(8) { 8 } else { 4 };
            Load {
                threads: bx * k.rows.max(1) * thr,
                group: thr,
                trips: (dim / step).div_ceil(bx * thr).max(1) as f64,
                trip: Ops {
                    loads: 5.0,
                    stores: 4.0,
                    float: 28.0,
                    width: (step * 2) as f64,
                    ..Ops::default()
                },
                reads: vec![(k.rows * 4 * dim) as f64 * b(0) + (k.rows * dim) as f64 * b(1)],
                written: (k.rows * 4 * dim) as f64 * b(4),
                flight: 512.0,
                group_bytes: 84.0,
            }
        }
        MhcOp::ScaleBias => {
            let total = (k.rows * 24).max(1);
            let bytes = (total * 2) as f64;
            Load {
                threads: total.div_ceil(DI_THREADS) * DI_THREADS,
                group: DI_THREADS,
                trips: 1.0,
                trip: Ops {
                    float: 2.0,
                    ..Ops::default()
                },
                reads: vec![bytes],
                written: bytes,
                flight: 8.0,
                ..Load::default()
            }
        }
    })
}

fn mix_args(k: &MetalMhc, dim: usize, (stride, off): (usize, usize)) -> Vec<Arg> {
    vec![
        Arg::count(k.rows),
        Arg::count(dim),
        Arg::count(stride),
        Arg::count(off),
    ]
}

fn mhc_launches(k: &MetalMhc, step: &Step) -> Vec<Launch> {
    let (args, shape) = match k.op {
        MhcOp::RmsProj {
            k: depth, eps, nax, ..
        } => (
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.out(),
                Arg::count(k.rows),
                Arg::count(depth),
                Arg::value(&eps),
                Arg::count(k.mask as usize),
            ],
            if let Some((rm, nc, _)) = k.rms_tile() {
                Shape::grid((24 / nc, k.rows.div_ceil(rm)), DI_THREADS)
            } else if nax {
                Shape::grid((1, k.rows.div_ceil(k.nax_rows()).max(1)), THREADS)
            } else if k.wide_rms_sp() > 0 {
                Shape::grid((1, k.rows.div_ceil(k.wide_rms_tile())), DI_THREADS)
            } else if k.is_wide_rms() {
                Shape::grid((2, k.rows.div_ceil(k.wide_rms_tile())), THREADS)
            } else {
                Shape::grid((24, k.rows), DI_THREADS)
            },
        ),
        MhcOp::PreMix(dim, span, eps) => {
            let mut args = vec![step.read(0), step.read(1), step.out()];
            args.extend(mix_args(k, dim, span));
            args.extend([Arg::value(&eps), Arg::count(k.mask as usize)]);
            let (bx, thr) = mix_2d_grid(k.rows, dim);
            (args, Shape::grid((bx, k.rows.max(1)), thr))
        }
        MhcOp::PreNorm(dim, span, shift_eps, norm_eps) => {
            let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
            args.extend(mix_args(k, dim, span));
            args.extend([
                Arg::value(&shift_eps),
                Arg::value(&norm_eps),
                Arg::count(k.mask as usize),
            ]);
            (
                args,
                Shape::grid((k.rows.max(1), 1), pre_norm_threads(k.rows, dim)),
            )
        }
        MhcOp::Sinkhorn(iters, (stride, off), eps) => (
            vec![
                step.read(0),
                step.out(),
                Arg::count(k.rows),
                Arg::count(iters),
                Arg::value(&eps),
                Arg::count((k.mask & 1) as usize),
                Arg::count(((k.mask >> 1) & 1) as usize),
                Arg::count(stride),
                Arg::count(off),
            ],
            Shape::grid((k.rows.div_ceil(8).max(1), 1), THREADS),
        ),
        MhcOp::PostMix {
            dim,
            span: (stride, off),
            scale,
            sig,
            sh,
        } => {
            let (sh_it, (sh_st, sh_of), sh_eps) = sh.unwrap_or((0, (16, 0), 0.0));
            let (bx, thr) = mix_2d_grid(k.rows, dim);
            (
                vec![
                    step.read(0),
                    step.read(1),
                    step.read(2),
                    step.read(3),
                    step.out(),
                    Arg::count(k.rows),
                    Arg::count(dim),
                    Arg::count(k.mask as usize),
                    Arg::count(stride),
                    Arg::count(off),
                    Arg::value(&scale),
                    Arg::count(usize::from(sig)),
                    Arg::count(sh_it),
                    Arg::value(&sh_eps),
                    Arg::count(sh_st),
                    Arg::count(sh_of),
                ],
                Shape::grid((bx, k.rows.max(1)), thr),
            )
        }
        MhcOp::ScaleBias => (
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.out(),
                Arg::count(k.rows),
                Arg::count(k.mask as usize),
            ],
            Shape::grid(((k.rows * 24).max(1).div_ceil(DI_THREADS), 1), DI_THREADS),
        ),
    };
    vec![Launch { args, shape }]
}

fn propose_pre_mix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_pre_mix(tree, at)?;
    let mask = pack_bf16(tree, &[site.hyper, site.src], &[at])?;
    let k = MetalMhc {
        rows: site.rows,
        op: MhcOp::PreMix(site.dim, (site.stride, site.off), site.eps),
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, site.rows)),
    };
    Some(vec![Draft::new(
        k,
        [site.hyper, site.src],
        site.rows * site.dim,
    )])
}

fn propose_pre_norm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let pn = match_pre_norm(tree, at)?;
    let site = pn.pre;
    let mask = pack_bf16(tree, &[site.hyper, site.src, pn.norm_w], &[at])?;
    let k = MetalMhc {
        rows: site.rows,
        op: MhcOp::PreNorm(site.dim, (site.stride, site.off), site.eps, pn.norm_eps),
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, site.rows)),
    };
    Some(vec![Draft::new(
        k,
        [site.hyper, site.src, pn.norm_w],
        site.rows * site.dim,
    )])
}

fn propose_sinkhorn(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sh = match_sinkhorn(tree, at)?;
    let mask = pack_bf16(tree, &[sh.src], &[at])?;
    let k = MetalMhc {
        rows: sh.rows,
        op: MhcOp::Sinkhorn(sh.iters, sh.span, sh.eps),
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, sh.rows)),
    };
    Some(vec![Draft::new(k, [sh.src], sh.rows * 16)])
}

fn propose_post_mix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let pm = match_post_mix(tree, at)?;
    let mask = pack_bf16(tree, &[pm.hyper, pm.y, pm.post_src, pm.comb_src], &[at])?;
    let k = MetalMhc {
        rows: pm.rows,
        op: MhcOp::PostMix {
            dim: pm.dim,
            span: pm.post_span,
            scale: pm.post_scale,
            sig: pm.post_sig,
            sh: pm.sh,
        },
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, pm.rows)),
    };
    Some(vec![Draft::new(
        k,
        [pm.hyper, pm.y, pm.post_src, pm.comb_src],
        pm.rows * 4 * pm.dim,
    )])
}

fn propose_scale_bias(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some(rms) = match_rms_proj(tree, at) {
        let mut mask = pack_bf16(tree, &[rms.x_id, rms.scale, rms.base], &[at])?;
        if rms.w_bf16 {
            mask |= 1 << 4;
        }
        let target = plan_target(tree, rms.rows);
        let rms_tune = RmsProjTune::at(&tree.knobs, target);
        let nax = rms.rows >= rms_tune.nax_min_rows()
            && rms.depth.is_multiple_of(64)
            && i32::try_from(rms.depth.saturating_mul(24)).is_ok()
            && tree.tensor_ops
            && tree.msl_bfloat;
        let kernel = MetalMhc {
            rows: rms.rows,
            op: MhcOp::RmsProj {
                k: rms.depth,
                eps: rms.eps,
                wide_rows: rms_tune.wide_rms_proj_rows(),
                wide_sp: rms_tune.wide_rms_sp(),
                nax,
            },
            mask,
            tune: PORT.tune(&tree.knobs, &target),
        };
        return Some(vec![Draft::new(
            kernel,
            [rms.x_id, rms.w_id, rms.scale, rms.base],
            rms.rows * 24,
        )]);
    }
    let (proj, scale, base, rows) = match_scale_bias(tree, at)?;
    let mask = pack_bf16(tree, &[proj, scale, base], &[at])?;
    let k = MetalMhc {
        rows,
        op: MhcOp::ScaleBias,
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(k, [proj, scale, base], rows * 24)])
}

pub(crate) fn propose_mhc(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mut out = Vec::new();
    if let Some(d) = fuse::propose_fuse_all(tree, at) {
        out.push(d);
    }
    if let Some(d) = fuse::propose_post_pre(tree, at) {
        out.push(d);
    }
    if let Some(mut ds) = propose_pre_norm(tree, at) {
        out.append(&mut ds);
    }
    if !out.is_empty() {
        return Some(out);
    }
    propose_pre_mix(tree, at)
        .or_else(|| propose_sinkhorn(tree, at))
        .or_else(|| propose_post_mix(tree, at))
        .or_else(|| propose_scale_bias(tree, at))
}
