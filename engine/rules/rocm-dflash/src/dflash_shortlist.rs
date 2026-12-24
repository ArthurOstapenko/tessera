//! Fused ROCm DSpark Top-K shortlist Markov and branch scorer rules.

use tessera_composites::dflash_shortlist::{
    Kind, Matched, flag_u16, flag_u16_bytes, is_shortlist_root, match_shortlist,
};
use tessera_device::{ROCM_LACKS, cuda_prefixed, form_bf16, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Lanes, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree,
    load_key, plan_target,
};

/// Lowering rule name for ROCm DSpark shortlist kernels.
pub const SHORTLIST_RULE: &str = "rocm_dspark_shortlist";

/// Kernel entry points exposed by `rocm_dspark_shortlist`.
pub const SHORTLIST_ENTRIES: [&str; 3] = [
    "rocm_dspark_shortlist_walk",
    "rocm_dspark_shortlist_conf",
    "rocm_dspark_branch_score",
];

const RDS_SMEM_RANK: usize = 1024;
const MAX_DIM: usize = (u32::MAX as usize) - 8192;

tessera_device::device_module!(
    rocm_shortlist_text = Rocm(
        "rocm_dflash_shortlist.kernel",
        include_str!("dflash_shortlist.cu");
        lanes = Lanes::OneOf(&[32, 64])
    )
);

tessera_lower::knob_table! {
    kernel "rocm_dspark_shortlist" as ShortlistTune;
    enabled = 1, knob 0..=1;
    walk_waves = 8, knob 1..=32;
    conf_waves = 8, knob 1..=32;
    branch_waves = 8, knob 1..=32;
    branch_k_tile = 32, knob 0..=4096;
    waves_per_eu, knob 1..=16, unset;
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = SHORTLIST_ENTRIES[self.kind as usize],
    sizes = [self.dims[0], self.dims[1], self.dims[2], self.dims[3]],
    work = self.work_elems(),
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    accepts = rds_accepts,
    emits = rds_emits,
    needs = rds_needs(self),
    source = rds_source(self),
    launches = rds_launches,
    load = rds_load,
    load_key = load_key((
        self.kind,
        self.dims,
        self.strides,
        self.flags,
        self.mult_bits,
        self.cap_bits,
        self.lanes,
        self.waves,
        self.k_tile,
        self.waves_per_eu,
    )),
)]
struct RocmShortlist {
    kind: Kind,
    dims: [usize; 6],
    strides: [usize; 2],
    flags: u16,
    mult_bits: u32,
    cap_bits: u32,
    lanes: usize,
    waves: usize,
    k_tile: usize,
    waves_per_eu: Option<usize>,
}

impl RocmShortlist {
    fn gumbel_k(&self) -> usize {
        if self.kind == Kind::Walk && flag_u16(self.flags, 10) {
            self.dims[3].next_power_of_two().max(32)
        } else {
            0
        }
    }

    fn threads(&self) -> usize {
        self.waves * self.lanes
    }

    fn smem_bytes(&self) -> usize {
        match self.kind {
            Kind::Walk => {
                let gk = self.gumbel_k();
                let scratch = (RDS_SMEM_RANK * 4).max(gk * 8);
                scratch + gk * 8 + self.waves * 8 + 16
            }
            Kind::Conf => self.waves * 4,
            Kind::Branch => RDS_SMEM_RANK * 4,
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

    fn grid(&self) -> (usize, usize) {
        match self.kind {
            Kind::Walk => (self.dims[0], 1),
            Kind::Conf => (self.dims[0] * self.dims[2], 1),
            Kind::Branch => {
                let gy = if self.k_tile > 0 {
                    self.dims[1].div_ceil(self.k_tile)
                } else {
                    1
                };
                (self.dims[0], gy)
            }
        }
    }
}

fn rds_needs(k: &RocmShortlist) -> Needs {
    Needs {
        lanes: Lanes::Exactly(k.lanes),
        group_bytes: k.smem_bytes(),
        group_threads: k.threads(),
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn rds_source(k: &RocmShortlist) -> Source {
    let mut defs = Vec::with_capacity(3);
    match k.kind {
        Kind::Walk => {
            defs.push(("RDS_WALK_WAVES", k.waves));
            let gk = k.gumbel_k();
            if gk > 0 {
                defs.push(("RDS_GUMBEL_K", gk));
            }
        }
        Kind::Conf => defs.push(("RDS_CONF_WAVES", k.waves)),
        Kind::Branch => defs.push(("RDS_BRANCH_WAVES", k.waves)),
    }
    if let Some(v) = k.waves_per_eu {
        defs.push(("RDS_WAVES_PER_EU", v));
    }
    Source::rocm(
        cuda_prefixed(rocm_shortlist_text(k.lanes), defs),
        SHORTLIST_ENTRIES[k.kind as usize],
    )
}

fn rds_accepts(k: &RocmShortlist, i: usize, f: &dyn Stored) -> bool {
    let is_u32 = f.name() == "u32";
    let bf_bit = |bit| form_bf16(f) == Some(flag_u16(k.flags, bit));
    match (k.kind, i) {
        (Kind::Walk, 0 | 4) => is_u32,
        (Kind::Walk, 1) => bf_bit(0),
        (Kind::Walk, 2) => bf_bit(1),
        (Kind::Walk, 3) => bf_bit(2),
        (Kind::Walk, 5) => flag_u16(k.flags, 10) && is_u32,
        (Kind::Conf, 0) => bf_bit(0),
        (Kind::Conf, 1) => bf_bit(2),
        (Kind::Conf, 2) => bf_bit(3),
        (Kind::Conf, 3) => bf_bit(1),
        (Kind::Conf, 4 | 5) => is_u32,
        (Kind::Branch, 0) => is_u32,
        (Kind::Branch, 1) => bf_bit(0),
        (Kind::Branch, 2) => bf_bit(1),
        (Kind::Branch, 3) => bf_bit(2),
        _ => false,
    }
}

fn rds_emits(k: &RocmShortlist, f: &dyn Stored) -> bool {
    if k.kind == Kind::Walk {
        f.name() == "u32"
    } else {
        form_bf16(f) == Some(flag_u16(k.flags, 4))
    }
}

fn rds_launches(k: &RocmShortlist, step: &Step) -> Vec<Launch> {
    let [d0, d1, d2, d3, d4, d5] = k.dims;
    let (fl, m, c) = (
        usize::from(k.flags),
        k.mult_bits as usize,
        k.cap_bits as usize,
    );
    let (n_in, tail): (usize, &[usize]) = match k.kind {
        Kind::Walk => (5, &[d0, d1, d2, d3, d4, d5, fl, m, c]),
        Kind::Conf => (6, &[d0, d1, d2, d3, d4, d5, fl]),
        Kind::Branch => (
            4,
            &[
                d0,
                d1,
                d2,
                d3,
                k.strides[0],
                k.strides[1],
                k.k_tile,
                fl,
                m,
                c,
            ],
        ),
    };
    let mut args = Vec::with_capacity(n_in + tail.len() + 2);
    for i in 0..n_in {
        args.push(step.read(i));
    }
    if k.kind == Kind::Walk {
        args.push(step.read(if flag_u16(k.flags, 10) { 5 } else { 0 }));
    }
    args.push(step.out());
    for &v in tail {
        args.push(Arg::count(v));
    }
    vec![Launch {
        args,
        shape: Shape::grid(k.grid(), k.threads()),
    }]
}

fn rds_load(k: &RocmShortlist, _: usize) -> Option<Load> {
    let [d0, d1, d2, d3, d4, _] = k.dims;
    let threads = k.threads();
    let (gx, gy) = k.grid();
    let stride = k.lanes * 8;
    let b = |bit, elems| flag_u16_bytes(k.flags, bit, elems);
    let (reads, written, trips) = match k.kind {
        Kind::Walk => {
            let mut r = vec![
                (d0 * 4) as f64,
                b(0, d0 * d2 * d4),
                b(1, d0 * d2 * d3 * d4),
                b(2, d0 * d2 * d3),
                (d0 * d2 * d3 * 4) as f64,
            ];
            if flag_u16(k.flags, 10) {
                r.push((d0 * 32) as f64);
            }
            let t = d2 * d3.div_ceil(k.waves) * d4.div_ceil(stride);
            (r, (d0 * d2 * 4) as f64, t as f64)
        }
        Kind::Conf => {
            let r = vec![
                b(0, d0 * d2 * d3),
                b(2, d3 + d4),
                b(3, 1),
                b(1, d0 * d2 * d4),
                (d0 * 4) as f64,
                (d0 * d2 * 4) as f64,
            ];
            (r, b(4, d0 * d2), (d3 + d4).div_ceil(threads) as f64)
        }
        Kind::Branch => {
            let b_rows = if k.strides[0] == 0 { 1 } else { d0 };
            let w2_rows = if k.strides[1] == 0 { 1 } else { d0 };
            let r = vec![
                (d0 * 4) as f64,
                b(0, d0 * d2),
                b(1, w2_rows * d1 * d2),
                b(2, b_rows * d1),
            ];
            let span = if k.k_tile > 0 { k.k_tile.min(d1) } else { d1 };
            let t = span.div_ceil(k.waves) * d2.div_ceil(stride);
            (r, b(4, d0 * d1), t as f64)
        }
    };
    Some(Load {
        threads: gx * gy * threads,
        group: threads,
        group_bytes: k.smem_bytes() as f64,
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
        flight: k.lanes as f64,
    })
}

fn bounds_ok(k: &RocmShortlist, m: &Matched, group_bytes: usize) -> bool {
    let (gx, gy) = k.grid();
    let threads = k.threads();
    if gx == 0 || gy == 0 || threads == 0 || threads > 1024 {
        return false;
    }
    if k.smem_bytes() > group_bytes {
        return false;
    }
    if u32::try_from(gy).is_err()
        || gx
            .checked_mul(threads)
            .and_then(|t| u32::try_from(t).ok())
            .is_none()
    {
        return false;
    }
    let extra = if m.kind == Kind::Conf {
        m.dims[3].saturating_add(m.dims[4])
    } else {
        k.k_tile
    };
    let counts = [
        m.dims[0],
        m.dims[1],
        m.dims[2],
        m.dims[3],
        m.dims[4],
        m.dims[5],
        m.strides[0],
        m.strides[1],
        m.out_len,
        extra,
    ];
    counts.iter().all(|&v| v <= MAX_DIM)
}

fn propose_shortlist(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let lanes = tree.lanes;
    if (lanes != 32 && lanes != 64) || !is_shortlist_root(tree, at) {
        return None;
    }
    let rows_hint = tree.node(at).shape.first().copied().unwrap_or(1).max(1);
    let tune = ShortlistTune::at(&tree.knobs, plan_target(tree, rows_hint));
    if tune.enabled() == 0 {
        return None;
    }
    let m = match_shortlist(tree, at, MAX_DIM)?;
    if m.kind == Kind::Walk
        && flag_u16(m.flags, 10)
        && m.dims[3].checked_next_power_of_two().is_none()
    {
        return None;
    }
    let cap = 1024 / lanes;
    let raw_waves = match m.kind {
        Kind::Walk => tune.walk_waves(),
        Kind::Conf => tune.conf_waves(),
        Kind::Branch => tune.branch_waves(),
    };
    let k_tile = if m.kind == Kind::Branch {
        tune.branch_k_tile()
    } else {
        0
    };
    let kernel = RocmShortlist {
        kind: m.kind,
        dims: m.dims,
        strides: m.strides,
        flags: m.flags,
        mult_bits: m.mult_bits,
        cap_bits: m.cap_bits,
        lanes,
        waves: raw_waves.clamp(1, cap),
        k_tile,
        waves_per_eu: tune.waves_per_eu(),
    };
    if !bounds_ok(&kernel, &m, tree.group_bytes) {
        return None;
    }
    Some(vec![Draft::new(kernel, m.reads, m.out_len)])
}

rocm_rule!("rocm_dspark_shortlist", propose_shortlist);
