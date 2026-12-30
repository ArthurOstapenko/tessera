//! Fused Metal DSpark Top-K shortlist Markov and branch scorer rules.

use tessera_composites::dflash_bridge::form_bf16;
use tessera_composites::dflash_shortlist::{
    Kind, Matched, flag_u16, flag_u16_bytes, is_shortlist_root, match_shortlist,
};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::{Module, Target, included_text};
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree,
    load_key, plan_target,
};

/// Lowering rule name registered for Metal DSpark shortlist kernels.
pub const SHORTLIST_RULE: &str = "metal_dspark_shortlist";

/// Metal entry names for the three DSpark shortlist kernels.
pub const SHORTLIST_ENTRIES: [&str; 3] = [
    "metal_dspark_shortlist_walk",
    "metal_dspark_shortlist_conf",
    "metal_dspark_branch_score",
];

const LANES: usize = 32;
const MAX_WARPS: usize = 8;
const DS_SMEM_RANK: usize = 5120;
const WALK_STATIC_SMEM: usize = MAX_WARPS * 20 + 16;
const CONF_STATIC_SMEM: usize = MAX_WARPS * 4;
const MAX_DIM: usize = (u32::MAX as usize) - 8192;
const FLAG_W2_INT4: u16 = 1 << 11;
const FLAG_W1_INT4: u16 = 1 << 12;
const FLAG_USE_SMEM: u16 = 1 << 13;
const LACKS: &[Backend] = Backend::Metal.others();
const RAW_SRC: &str = include_str!("dspark_shortlist.metal");

static SHORTLIST_MODULE: Module = Module {
    krate: "metal-ds41",
    file: "dspark_shortlist.metal",
    rule: SHORTLIST_RULE,
    raw: RAW_SRC,
    flat: included_text,
    needs: Needs::NONE,
    defines: &[],
    entries: [&[], &[]],
};

tessera_lower::knob_table! {
    kernel "metal_dspark_shortlist" as ShortlistTune;
    enabled = 1, knob 0..=1;
    width = 0, knob 0..=usize::MAX as u64;
    shift = 0, knob 0..=1;
    walk_warps = 8, knob 1..=8;
    conf_warps = 8, knob 1..=8;
    branch_warps = 8, knob 1..=8;
    branch_k_tile = 0, knob 0..=4096;
}

fn pick_knob(tree: &Tree, target: &Target<'_>, name: &str, metal_val: usize) -> usize {
    if tree.knobs.lookup_at(SHORTLIST_RULE, name, target).is_some() {
        return metal_val;
    }
    tree.knobs
        .lookup_at("dspark_shortlist", name, target)
        .unwrap_or(metal_val)
}

#[derive(Clone, Copy, Debug, Hash, Kernel)]
#[launch(
    crate = tessera_lower,
    name = SHORTLIST_ENTRIES[self.kind as usize],
    sizes = [self.dims[0], self.dims[1], self.dims[2], self.dims[3]],
    work = self.work_elems(),
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    accepts = ds_accepts,
    emits = ds_emits,
    needs = ds_needs(self),
    source = Source::metal(SHORTLIST_MODULE.text(), SHORTLIST_ENTRIES[self.kind as usize]),
    launches = ds_launches,
    load = ds_load,
    load_key = load_key(*self),
)]
struct MetalShortlist {
    kind: Kind,
    dims: [usize; 6],
    strides: [usize; 2],
    flags: u16,
    mult_bits: u32,
    cap_bits: u32,
    warps: u8,
    k_tile: u16,
    gumbel_k: u16,
}

impl MetalShortlist {
    fn warps_usize(&self) -> usize {
        usize::from(self.warps.clamp(1, MAX_WARPS as u8))
    }

    fn threads(&self) -> usize {
        self.warps_usize() * LANES
    }

    fn use_smem(&self) -> bool {
        flag_u16(self.flags, 13)
    }

    fn static_smem(&self) -> usize {
        match self.kind {
            Kind::Walk => WALK_STATIC_SMEM,
            Kind::Conf => CONF_STATIC_SMEM,
            Kind::Branch => 0,
        }
    }

    fn dyn_smem(&self) -> usize {
        match self.kind {
            Kind::Walk => {
                let rank = self.dims[4];
                let gk = usize::from(self.gumbel_k);
                let x_bytes = if self.use_smem() { rank * 4 } else { 0 };
                let base = x_bytes.max(gk * 8).next_multiple_of(16);
                (base + gk * 8).max(16)
            }
            Kind::Conf => 0,
            Kind::Branch => {
                let rank = self.dims[2];
                if self.use_smem() {
                    (rank * 4).next_multiple_of(16).max(16)
                } else {
                    16
                }
            }
        }
    }

    fn work_elems(&self) -> usize {
        let d = self.dims;
        [
            d[0] * d[2] * d[3] * d[4],
            d[0] * d[2] * (d[3] + d[4]),
            d[0] * d[1] * d[2],
        ][self.kind as usize]
    }

    fn grid(&self) -> (usize, usize) {
        match self.kind {
            Kind::Walk => (self.dims[0], 1),
            Kind::Conf => (self.dims[0] * self.dims[2], 1),
            Kind::Branch => {
                let kt = usize::from(self.k_tile);
                let gy = if kt > 0 { self.dims[1].div_ceil(kt) } else { 1 };
                (self.dims[0], gy)
            }
        }
    }
}

fn ds_needs(k: &MetalShortlist) -> Needs {
    Needs {
        dynamic_shared: k.dyn_smem(),
        ..Needs::metal(k.threads(), k.static_smem())
    }
}

fn ds_accepts(k: &MetalShortlist, i: usize, f: &dyn Stored) -> bool {
    let is_u32 = f.name() == "u32";
    let bf = |bit| form_bf16(f) == Some(flag_u16(k.flags, bit));
    let w1_ok = |bit| {
        if flag_u16(k.flags, 12) {
            f.name() == "int4_g32"
        } else {
            bf(bit)
        }
    };
    let w2_ok = |bit| {
        if flag_u16(k.flags, 11) {
            f.name() == "int4_g32"
        } else {
            bf(bit)
        }
    };
    match (k.kind, i) {
        (Kind::Walk, 0 | 4) => is_u32,
        (Kind::Walk, 1) => w1_ok(0),
        (Kind::Walk, 2) => w2_ok(1),
        (Kind::Walk, 3) => bf(2),
        (Kind::Walk, 5) => flag_u16(k.flags, 10) && is_u32,
        (Kind::Conf, 0) => bf(0),
        (Kind::Conf, 1) => bf(2),
        (Kind::Conf, 2) => bf(3),
        (Kind::Conf, 3) => w1_ok(1),
        (Kind::Conf, 4 | 5) => is_u32,
        (Kind::Branch, 0) => is_u32,
        (Kind::Branch, 1) => w1_ok(0),
        (Kind::Branch, 2) => w2_ok(1),
        (Kind::Branch, 3) => bf(2),
        _ => false,
    }
}

fn ds_emits(k: &MetalShortlist, f: &dyn Stored) -> bool {
    if k.kind == Kind::Walk {
        f.name() == "u32"
    } else {
        form_bf16(f) == Some(flag_u16(k.flags, 4))
    }
}

fn ds_launches(k: &MetalShortlist, step: &Step) -> Vec<Launch> {
    let [d0, d1, d2, d3, d4, d5] = k.dims;
    let fl = usize::from(k.flags);
    let (mb, cb) = (k.mult_bits as usize, k.cap_bits as usize);
    let mut args = Vec::with_capacity(18);
    match k.kind {
        Kind::Walk => {
            for i in 0..5 {
                args.push(step.read(i));
            }
            args.push(step.read(if flag_u16(k.flags, 10) { 5 } else { 0 }));
            args.push(step.out());
            let tail = [d0, d1, d2, d3, d4, d5, fl, mb, cb, usize::from(k.gumbel_k)];
            args.extend(tail.into_iter().map(Arg::count));
        }
        Kind::Conf => {
            for i in 0..6 {
                args.push(step.read(i));
            }
            args.push(step.out());
            args.extend([d0, d1, d2, d3, d4, d5, fl].into_iter().map(Arg::count));
        }
        Kind::Branch => {
            for i in 0..4 {
                args.push(step.read(i));
            }
            args.push(step.out());
            let kt = usize::from(k.k_tile);
            let tail = [d0, d1, d2, d3, k.strides[0], k.strides[1], kt, fl, mb, cb];
            args.extend(tail.into_iter().map(Arg::count));
        }
    }
    vec![Launch {
        args,
        shape: Shape::grid(k.grid(), k.threads()),
    }]
}

impl MetalShortlist {
    fn table_bytes(&self, bf_bit: u8, int4_bit: u8, rows: usize, rank: usize) -> f64 {
        if flag_u16(self.flags, int4_bit) {
            (rows * (rank / 32) * 18) as f64
        } else {
            flag_u16_bytes(self.flags, bf_bit, rows * rank)
        }
    }

    fn read_bytes(&self) -> Vec<f64> {
        let [d0, d1, d2, d3, d4, _] = self.dims;
        let fb = |bit, n| flag_u16_bytes(self.flags, bit, n);
        match self.kind {
            Kind::Walk => {
                let mut reads = Vec::with_capacity(6);
                reads.extend([
                    (d0 * 4) as f64,
                    self.table_bytes(0, 12, d0 * d2, d4),
                    self.table_bytes(1, 11, d0 * d2 * d3, d4),
                    fb(2, d0 * d2 * d3),
                    (d0 * d2 * d3 * 4) as f64,
                ]);
                if flag_u16(self.flags, 10) {
                    reads.push((d0 * 32) as f64);
                }
                reads
            }
            Kind::Conf => vec![
                fb(0, d0 * d2 * d3),
                fb(2, d3 + d4),
                fb(3, 1),
                self.table_bytes(1, 12, d0 * d2, d4),
                (d0 * 4) as f64,
                (d0 * d2 * 4) as f64,
            ],
            Kind::Branch => {
                let b_rows = if self.strides[0] == 0 { 1 } else { d0 };
                let w2_rows = if self.strides[1] == 0 { 1 } else { d0 };
                vec![
                    (d0 * 4) as f64,
                    self.table_bytes(0, 12, d0, d2),
                    self.table_bytes(1, 11, w2_rows * d1, d2),
                    fb(2, b_rows * d1),
                ]
            }
        }
    }

    fn written_bytes(&self) -> f64 {
        let [d0, d1, d2, ..] = self.dims;
        match self.kind {
            Kind::Walk => (d0 * d2 * 4) as f64,
            Kind::Conf => flag_u16_bytes(self.flags, 4, d0 * d2),
            Kind::Branch => flag_u16_bytes(self.flags, 4, d0 * d1),
        }
    }

    fn trip_stats(&self) -> (f64, Ops) {
        let [_, d1, d2, d3, d4, _] = self.dims;
        let w2_int4 = flag_u16(self.flags, 11);
        let stride = if w2_int4 { 128 } else { 256 };
        let warps = self.warps_usize();
        let trips = match self.kind {
            Kind::Walk => d2 * d3.div_ceil(warps) * d4.div_ceil(stride),
            Kind::Conf => (d3 + d4).div_ceil(self.threads() * 4),
            Kind::Branch => {
                let kt = usize::from(self.k_tile);
                let span = if kt > 0 { kt.min(d1) } else { d1 };
                span.div_ceil(warps) * d2.div_ceil(stride)
            }
        };
        let (float, width) = if w2_int4 && self.kind != Kind::Conf {
            (64.0, 18.0)
        } else {
            (16.0, 16.0)
        };
        let trip = Ops {
            float,
            loads: 1.0,
            fresh: 1.0,
            width,
            ..Ops::default()
        };
        (trips as f64, trip)
    }
}

fn ds_load(k: &MetalShortlist, _: usize) -> Option<Load> {
    let ((gx, gy), threads) = (k.grid(), k.threads());
    let (trips, trip) = k.trip_stats();
    Some(Load {
        threads: gx * gy * threads,
        group: threads,
        group_bytes: (k.static_smem() + k.dyn_smem()) as f64,
        trips,
        trip,
        reads: k.read_bytes(),
        written: k.written_bytes(),
        flight: LANES as f64,
    })
}

impl MetalShortlist {
    fn fits_metal(&self, m: &Matched, smem_cap: usize) -> bool {
        let ((gx, gy), tg) = (self.grid(), self.threads());
        let valid_launch = gx > 0
            && gy > 0
            && tg > 0
            && tg <= MAX_WARPS * LANES
            && u32::try_from(gx).is_ok()
            && u32::try_from(gy).is_ok()
            && gx.checked_mul(tg).is_some_and(|n| u32::try_from(n).is_ok());
        if !valid_launch || self.static_smem().saturating_add(self.dyn_smem()) > smem_cap {
            return false;
        }
        let extra = match self.kind {
            Kind::Conf => m.dims[3].saturating_add(m.dims[4]),
            Kind::Walk => usize::from(self.gumbel_k),
            Kind::Branch => usize::from(self.k_tile),
        };
        m.dims
            .into_iter()
            .chain(m.strides)
            .chain([m.out_len, extra])
            .all(|v| v <= MAX_DIM)
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !is_shortlist_root(tree, at) {
        return None;
    }
    let rows_hint = tree.node(at).shape.first().copied().unwrap_or(1).max(1);
    let target = plan_target(tree, rows_hint);
    let st = ShortlistTune::at(&tree.knobs, target);
    if pick_knob(tree, &target, "enabled", st.enabled()) == 0 {
        return None;
    }
    let m = match_shortlist(tree, at, MAX_DIM)?;
    let (w1_idx, w2_idx, rank) = match m.kind {
        Kind::Walk => (1, Some(2), m.dims[4]),
        Kind::Conf => (3, None, m.dims[4]),
        Kind::Branch => (1, Some(2), m.dims[2]),
    };
    let mut flags = m.flags;
    if rank.is_multiple_of(32) {
        if tree.node(m.reads[w1_idx]).form.name() == "int4_g32" {
            flags |= FLAG_W1_INT4;
        }
        if let Some(i) = w2_idx
            && tree.node(m.reads[i]).form.name() == "int4_g32"
        {
            flags |= FLAG_W2_INT4;
        }
    }
    let gumbel_k = if m.kind == Kind::Walk && flag_u16(flags, 10) {
        let gk = m.dims[3].checked_next_power_of_two()?.max(32);
        u16::try_from(gk).ok()?
    } else {
        0
    };
    if m.kind != Kind::Conf && rank <= DS_SMEM_RANK {
        let gk = usize::from(gumbel_k);
        let static_smem = if m.kind == Kind::Walk {
            WALK_STATIC_SMEM
        } else {
            0
        };
        let x_bytes = rank.checked_mul(4)?;
        let dyn_with_x = if m.kind == Kind::Walk {
            (x_bytes.max(gk * 8).next_multiple_of(16) + gk * 8).max(16)
        } else {
            x_bytes.next_multiple_of(16).max(16)
        };
        if static_smem.saturating_add(dyn_with_x) <= tree.group_bytes {
            flags |= FLAG_USE_SMEM;
        }
    }
    let warps = match m.kind {
        Kind::Walk => pick_knob(tree, &target, "walk_warps", st.walk_warps()),
        Kind::Conf => pick_knob(tree, &target, "conf_warps", st.conf_warps()),
        Kind::Branch => pick_knob(tree, &target, "branch_warps", st.branch_warps()),
    }
    .clamp(1, MAX_WARPS) as u8;
    let k_tile = if m.kind == Kind::Branch {
        u16::try_from(pick_knob(
            tree,
            &target,
            "branch_k_tile",
            st.branch_k_tile(),
        ))
        .unwrap_or(4096)
    } else {
        0
    };
    let kernel = MetalShortlist {
        kind: m.kind,
        dims: m.dims,
        strides: m.strides,
        flags,
        mult_bits: m.mult_bits,
        cap_bits: m.cap_bits,
        warps,
        k_tile,
        gumbel_k,
    };
    if !kernel.fits_metal(&m, tree.group_bytes) {
        return None;
    }
    Some(vec![Draft::new(kernel, m.reads, m.out_len)])
}

tessera_lower::rule!("metal_dspark_shortlist", propose, lacks = LACKS);
