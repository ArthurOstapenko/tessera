//! Fused CUDA DSpark Top-K shortlist Markov and branch scorer rules.

use crate::kit::{form_bf16, grid_bounds_ok, plan_target};
use tessera_composites::dflash_shortlist::{
    Kind, flag_u16, flag_u16_bytes, is_shortlist_root, match_shortlist,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key,
};

pub const SHORTLIST_RULE: &str = "cuda_dspark_shortlist";
const SRC: &str = include_str!("dflash_shortlist.cu");

const DS_THREADS: usize = 512;
const DS_WARPS: usize = DS_THREADS / 32;
const DS_SMEM_RANK: usize = 1024;
const MAX_DIM: usize = (u32::MAX as usize) - DS_THREADS * 8;
const MAX_GUMBEL_K: usize = 512;
const FLAG_W2_INT4: u16 = 1u16 << 11;

pub const SHORTLIST_ENTRIES: [&str; 3] = [
    "cuda_dspark_shortlist_walk",
    "cuda_dspark_shortlist_conf",
    "cuda_dspark_branch_score",
];

tessera_device::device_module!(
    shortlist_source,
    shortlist_source_with = Cuda("dflash_shortlist.kernel", SRC, &[])
);

tessera_lower::knob_table! {
    kernel "dspark_shortlist" as ShortlistTune;
    enabled = 1, knob 0..=1;
    width = 0, knob 0..=usize::MAX as u64;
    shift = 1, knob 0..=1;
    walk_min_blocks, knob 1..=3, unset;
    conf_min_blocks, knob 1..=3, unset;
    branch_min_blocks, knob 1..=3, unset;
    walk_warps = 16, knob 4..=32;
    branch_warps = 16, knob 4..=32;
    branch_k_tile = 0, knob 0..=4096;
    branch_k_tile = 32, rows 1..=48, chip "sm_121";
    fast_math = 1, knob 0..=1;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ShortlistCfg {
    min_blocks: Option<u32>,
    warps: u32,
    k_tile: u32,
    fast_math: bool,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.entry(),
    sizes = [self.dims[0], self.dims[1], self.dims[2], self.dims[3]],
    work = self.work_elems(),
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    accepts = ds_accepts,
    emits = ds_emits,
    needs = ds_needs(self),
    source = ds_source(self),
    launches = ds_launches,
    load = ds_load,
    load_key = load_key((
        self.kind,
        self.dims,
        self.strides,
        self.flags,
        self.mult_bits,
        self.cap_bits,
        self.cfg,
    )),
)]
struct DSparkShortlist {
    kind: Kind,
    dims: [usize; 6],
    strides: [usize; 2],
    flags: u16,
    mult_bits: u32,
    cap_bits: u32,
    cfg: ShortlistCfg,
}

impl DSparkShortlist {
    fn entry(&self) -> &'static str {
        SHORTLIST_ENTRIES[self.kind as usize]
    }

    fn blk_macro(&self) -> &'static str {
        match self.kind {
            Kind::Walk => "DS_WALK_BLK",
            Kind::Conf => "DS_CONF_BLK",
            Kind::Branch => "DS_BRANCH_BLK",
        }
    }

    fn smem_bytes(&self, warps: usize, gumbel_k: usize) -> usize {
        match self.kind {
            Kind::Walk => DS_SMEM_RANK * 4 + warps * 8 + 16 + gumbel_k * 8,
            Kind::Conf => DS_WARPS * 4,
            Kind::Branch => DS_SMEM_RANK * 4,
        }
    }

    fn work_elems(&self) -> usize {
        let [d0, d1, d2, d3, d4, _] = self.dims;
        match self.kind {
            Kind::Walk => d0 * d2 * d3 * d4,
            Kind::Conf => d0 * d2 * (d3 + d4),
            Kind::Branch => d0 * d1 * d2,
        }
    }

    fn threads(&self) -> usize {
        match self.kind {
            Kind::Conf => DS_THREADS,
            Kind::Walk => {
                let w = self.cfg.warps as usize;
                let w = if self.gumbel_k() > 0 { w.min(8) } else { w };
                w * 32
            }
            Kind::Branch => (self.cfg.warps as usize) * 32,
        }
    }

    fn gumbel_k(&self) -> usize {
        if self.kind == Kind::Walk && flag_u16(self.flags, 10) {
            self.dims[3].next_power_of_two().max(32)
        } else {
            0
        }
    }

    fn grid(&self) -> (usize, usize) {
        match self.kind {
            Kind::Walk => (self.dims[0], 1),
            Kind::Conf => (self.dims[0] * self.dims[2], 1),
            Kind::Branch => {
                let kt = self.cfg.k_tile as usize;
                let gy = if kt > 0 { self.dims[1].div_ceil(kt) } else { 1 };
                (self.dims[0], gy)
            }
        }
    }
}

fn ds_needs(k: &DSparkShortlist) -> Needs {
    let threads = k.threads();
    needs(
        Backend::Cuda,
        k.smem_bytes(threads / 32, k.gumbel_k()),
        threads,
    )
}

fn ds_source(k: &DSparkShortlist) -> Source {
    let mut defs = Vec::new();
    if let Some(v) = k.cfg.min_blocks {
        defs.push((k.blk_macro(), v as usize));
    }
    match k.kind {
        Kind::Walk if k.threads() != DS_THREADS => defs.push(("DS_WALK_THREADS", k.threads())),
        Kind::Branch if k.threads() != DS_THREADS => defs.push(("DS_BRANCH_THREADS", k.threads())),
        _ => {}
    }
    if k.kind == Kind::Walk {
        let gk = k.gumbel_k();
        if gk > 0 {
            defs.push(("DS_GUMBEL_K", gk));
        }
    }
    if !k.cfg.fast_math {
        defs.push(("DS_FAST_MATH", 0));
    }
    shortlist_source_with(k.entry(), defs)
}

fn ds_accepts(k: &DSparkShortlist, i: usize, f: &dyn Stored) -> bool {
    match k.kind {
        Kind::Walk => match i {
            0 | 4 => f.name() == "u32",
            1 => form_bf16(f) == Some(flag_u16(k.flags, 0)),
            2 if flag_u16(k.flags, 11) => f.name() == "int4_g32",
            2 => form_bf16(f) == Some(flag_u16(k.flags, 1)),
            3 => form_bf16(f) == Some(flag_u16(k.flags, 2)),
            5 if flag_u16(k.flags, 10) => f.name() == "u32",
            _ => false,
        },
        Kind::Conf => match i {
            0 => form_bf16(f) == Some(flag_u16(k.flags, 0)),
            1 => form_bf16(f) == Some(flag_u16(k.flags, 2)),
            2 => form_bf16(f) == Some(flag_u16(k.flags, 3)),
            3 => form_bf16(f) == Some(flag_u16(k.flags, 1)),
            4 | 5 => f.name() == "u32",
            _ => false,
        },
        Kind::Branch => match i {
            0 => f.name() == "u32",
            1 => form_bf16(f) == Some(flag_u16(k.flags, 0)),
            2 => form_bf16(f) == Some(flag_u16(k.flags, 1)),
            3 => form_bf16(f) == Some(flag_u16(k.flags, 2)),
            _ => false,
        },
    }
}

fn ds_emits(k: &DSparkShortlist, f: &dyn Stored) -> bool {
    match k.kind {
        Kind::Walk => f.name() == "u32",
        Kind::Conf | Kind::Branch => form_bf16(f) == Some(flag_u16(k.flags, 4)),
    }
}

fn ds_launches(k: &DSparkShortlist, step: &Step) -> Vec<Launch> {
    let [d0, d1, d2, d3, d4, d5] = k.dims;
    let args = match k.kind {
        Kind::Walk => {
            let gumbel = if flag_u16(k.flags, 10) {
                step.read(5)
            } else {
                step.read(0)
            };
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.read(4),
                gumbel,
                step.out(),
                Arg::count(d0),
                Arg::count(d1),
                Arg::count(d2),
                Arg::count(d3),
                Arg::count(d4),
                Arg::count(d5),
                Arg::count(usize::from(k.flags)),
                Arg::count(k.mult_bits as usize),
                Arg::count(k.cap_bits as usize),
            ]
        }
        Kind::Conf => vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(d3),
            Arg::count(d4),
            Arg::count(d5),
            Arg::count(usize::from(k.flags)),
        ],
        Kind::Branch => vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(d3),
            Arg::count(k.strides[0]),
            Arg::count(k.strides[1]),
            Arg::count(k.cfg.k_tile as usize),
            Arg::count(usize::from(k.flags)),
            Arg::count(k.mult_bits as usize),
            Arg::count(k.cap_bits as usize),
        ],
    };
    vec![Launch {
        args,
        shape: Shape::grid(k.grid(), k.threads()),
    }]
}

fn ds_load(k: &DSparkShortlist, _: usize) -> Option<Load> {
    let [d0, d1, d2, d3, d4, _] = k.dims;
    let b = |bit, n| flag_u16_bytes(k.flags, bit, n);
    let (reads, written, trips) = match k.kind {
        Kind::Walk => {
            let warps = (k.threads() / 32).max(1);
            let w2_bytes = if flag_u16(k.flags, 11) {
                (d0 * d2 * d3 * (d4 / 32) * 18) as f64
            } else {
                b(1, d0 * d2 * d3 * d4)
            };
            let mut r = vec![
                (d0 * 4) as f64,
                b(0, d0 * d2 * d4),
                w2_bytes,
                b(2, d0 * d2 * d3),
                (d0 * d2 * d3 * 4) as f64,
            ];
            if flag_u16(k.flags, 10) {
                r.push((d0 * 32) as f64);
            }
            (
                r,
                (d0 * d2 * 4) as f64,
                (d2 * d3.div_ceil(warps) * d4.div_ceil(256)) as f64,
            )
        }
        Kind::Conf => (
            vec![
                b(0, d0 * d2 * d3),
                b(2, d3 + d4),
                b(3, 1),
                b(1, d0 * d2 * d4),
                (d0 * 4) as f64,
                (d0 * d2 * 4) as f64,
            ],
            b(4, d0 * d2),
            (d3 + d4).div_ceil(DS_THREADS) as f64,
        ),
        Kind::Branch => {
            let w2_rows = if k.strides[1] == 0 { 1 } else { d0 };
            let b_rows = if k.strides[0] == 0 { 1 } else { d0 };
            (
                vec![
                    (d0 * 4) as f64,
                    b(0, d0 * d2),
                    b(1, w2_rows * d1 * d2),
                    b(2, b_rows * d1),
                ],
                b(4, d0 * d1),
                (d1.div_ceil(DS_WARPS) * d2.div_ceil(256)) as f64,
            )
        }
    };
    let threads = k.threads();
    let (gx, gy) = k.grid();
    Some(Load {
        threads: gx * gy * threads,
        group: threads,
        group_bytes: k.smem_bytes(threads / 32, k.gumbel_k()) as f64,
        trips,
        trip: Ops {
            float: 16.0,
            loads: 1.0,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        },
        reads,
        written,
        flight: 32.0,
    })
}

fn opt_u32(v: Option<usize>) -> Option<u32> {
    v.and_then(|x| u32::try_from(x).ok())
}

fn check_shortlist(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !is_shortlist_root(tree, at) {
        return None;
    }
    let rows_hint = tree.node(at).shape.first().copied().unwrap_or(1).max(1);
    let target = plan_target(tree, rows_hint);
    let st = ShortlistTune::at(&tree.knobs, target);
    if st.enabled() == 0 {
        return None;
    }
    let m = match_shortlist(tree, at, MAX_DIM)?;
    let fast_math = st.fast_math() != 0;
    let mut flags = m.flags;
    let (cfg, ok) = match m.kind {
        Kind::Walk => {
            let [picks, block_size, steps, k, rank, vocab] = m.dims;
            if flag_u16(m.flags, 10) && k > MAX_GUMBEL_K {
                return None;
            }
            if flag_u16(m.flags, 9)
                && rank.is_multiple_of(32)
                && tree.node(m.reads[2]).form.name() == "int4_g32"
            {
                flags |= FLAG_W2_INT4;
            }
            let cfg = ShortlistCfg {
                min_blocks: opt_u32(st.walk_min_blocks()),
                warps: st.walk_warps() as u32,
                k_tile: 0,
                fast_math,
            };
            let ok = grid_bounds_ok(
                picks,
                (cfg.warps as usize) * 32,
                &[picks, block_size, steps, k, rank, vocab, m.out_len],
                MAX_DIM,
            );
            (cfg, ok)
        }
        Kind::Conf => {
            let [picks, block_size, steps, hidden, rank, vocab] = m.dims;
            let cfg = ShortlistCfg {
                min_blocks: opt_u32(st.conf_min_blocks()),
                warps: DS_WARPS as u32,
                k_tile: 0,
                fast_math,
            };
            let ok = grid_bounds_ok(
                m.out_len,
                DS_THREADS,
                &[
                    picks,
                    block_size,
                    steps,
                    hidden,
                    rank,
                    hidden + rank,
                    vocab,
                    m.out_len,
                ],
                MAX_DIM,
            );
            (cfg, ok)
        }
        Kind::Branch => {
            let [branches, k, rank, vocab, _, _] = m.dims;
            let [base_stride, w2_stride] = m.strides;
            let cfg = ShortlistCfg {
                min_blocks: opt_u32(st.branch_min_blocks()),
                warps: st.branch_warps() as u32,
                k_tile: st.branch_k_tile() as u32,
                fast_math,
            };
            let ok = grid_bounds_ok(
                branches,
                (cfg.warps as usize) * 32,
                &[branches, k, rank, vocab, base_stride, w2_stride, m.out_len],
                MAX_DIM,
            );
            (cfg, ok)
        }
    };
    if !ok {
        return None;
    }
    let kernel = DSparkShortlist {
        kind: m.kind,
        dims: m.dims,
        strides: m.strides,
        flags,
        mult_bits: m.mult_bits,
        cap_bits: m.cap_bits,
        cfg,
    };
    Some(vec![Draft::new(kernel, m.reads, m.out_len)])
}

cuda_rule!("cuda_dspark_shortlist", check_shortlist);
