//! Scalar `nr <= 3` companion PSOs for split-nr grouped k3 decode.

use crate::pg_group::indirect_meta_offset;
use crate::pg_meta::{PG_SWIZ_TX_SMEM, pg_sg_nblk, pg_sg_threads, pg_swiz_entry, pg_swiz_name};
use crate::pg_rule::{pg_sk_launch_for, pg_sk_load_for, pg_sk_load_key};
use crate::split_source;
use tessera_graph::Order;
use tessera_linear::io::BLOCK;
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step};
use tessera_metal_trellis::{GUESS, ScaleForm, grouped_accepts, grouped_load};

/// Shared `load_key` for fused gate+up split-K PSOs.
pub(crate) fn gusk_load_key(
    up: Coded,
    splits: usize,
    bm: usize,
    indirect: bool,
    tag: (u8, bool, bool),
) -> u64 {
    tessera_lower::load_key((
        up.rows,
        up.n,
        up.k,
        up.count,
        splits,
        bm,
        indirect,
        tag,
        up.form.name(),
    ))
}

/// Shared load model for fused gate+up split-K PSOs.
pub(crate) fn gusk_load_for(
    up: Coded,
    gate: Coded,
    (splits, bm, ws32): (usize, usize, u8),
    scale: f64,
    pre_reads: &[f64],
) -> Option<Load> {
    let out = up.rows * up.n;
    let tiles = max_tiles(up.rows, up.count, bm);
    let (blk, th) = (pg_sg_nblk(true, ws32), pg_sg_threads(bm, true, ws32));
    let mut reads = Vec::with_capacity(pre_reads.len() + 4);
    reads.extend_from_slice(pre_reads);
    reads.extend([
        up.form.bytes(out * up.k) as f64 * scale,
        gate.form.bytes(out * up.k) as f64 * scale,
        (4 * (1 + 3 * tiles + up.rows)) as f64 * scale,
        (4 * up.rows * up.k) as f64 * scale,
    ]);
    let mut load = Load {
        threads: 2 * (up.n / blk) * splits * tiles * th,
        group: th,
        trips: (up.k / BLOCK).div_ceil(splits) as f64,
        reads,
        written: (4 * 2 * splits * out) as f64 * scale,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

/// Shared launch builder for fused gate+up split-K and scalar companion.
pub(crate) fn gusk_launch_with(
    s: Coded,
    (splits, bm, ws32, indirect): (usize, usize, u8, bool),
    (slot, shift): (usize, usize),
    step: &Step,
) -> Vec<Launch> {
    let (blk, th) = (pg_sg_nblk(true, ws32), pg_sg_threads(bm, true, ws32));
    let shape = if indirect {
        Shape::indirect(
            step.reads[2 + shift],
            indirect_meta_offset(s.rows, s.count, bm, slot),
            th,
        )
    } else {
        Shape::grid(
            (2 * (s.n / blk) * splits, max_tiles(s.rows, s.count, bm)),
            th,
        )
    };
    let mut args = vec![
        step.read(shift),
        step.read(1 + shift),
        step.read(2 + shift),
        step.read(3 + shift),
        step.out(),
    ];
    args.extend([s.rows, s.n, s.k, s.count, splits].map(Arg::count));
    vec![Launch { args, shape }]
}

/// Zero-SMEM scalar `nr <= 3` fused gate+up split-K k3 decode.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.up.form.suffixed(pg_swiz_name(self.bm, self.ws32, 0)),
    sizes = [self.up.rows, self.up.n, self.up.k, self.splits],
    work = self.up.rows * self.up.n * self.up.k,
    guess = GUESS,
    accepts = gusk_swiz_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(pg_sg_threads(self.bm, true, self.ws32), 0),
    order = Order::PerConfig,
    source = split_source(pg_swiz_entry(self.bm, self.ws32, 0)),
    launches = gusk_swiz_launches,
    load = gusk_swiz_load,
    load_key = gusk_load_key(
        self.up,
        self.splits,
        self.bm,
        self.indirect,
        (self.ws32, false, true),
    ),
    overwrites,
)]
pub(crate) struct PickGuSkSwizMetal {
    pub(crate) up: Coded,
    pub(crate) gate: Coded,
    pub(crate) splits: usize,
    pub(crate) bm: usize,
    pub(crate) indirect: bool,
    pub(crate) ws32: u8,
}

fn gusk_swiz_accepts(k: &PickGuSkSwizMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 3 | 4 => form.name() == "f32",
        1 => form.name() == k.up.form.name(),
        2 => form.name() == k.gate.form.name(),
        _ => false,
    }
}

fn gusk_swiz_load(k: &PickGuSkSwizMetal, _: usize) -> Option<Load> {
    let out = k.up.rows * k.up.n;
    gusk_load_for(
        k.up,
        k.gate,
        (k.splits, k.bm, k.ws32),
        0.24,
        &[(4 * 2 * k.splits * out) as f64 * 0.01],
    )
}

fn gusk_swiz_launches(k: &PickGuSkSwizMetal, step: &Step) -> Vec<Launch> {
    gusk_launch_with(k.up, (k.splits, k.bm, k.ws32, k.indirect), (4, 1), step)
}

/// Zero-SMEM scalar `nr <= 3` grouped split-K k3 decode.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(pg_swiz_name(self.bm, self.ws32, 1)),
    sizes = [self.site.rows, self.site.n, self.site.k, self.splits],
    work = self.site.rows * self.site.n * self.site.k / 2,
    guess = GUESS,
    accepts = sk_swiz_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(pg_sg_threads(self.bm, true, self.ws32), 0),
    order = Order::PerConfig,
    source = split_source(pg_swiz_entry(self.bm, self.ws32, 1)),
    launches = sk_swiz_launches,
    load = sk_swiz_load,
    load_key = sk_swiz_key(self),
    overwrites,
)]
pub(crate) struct PickedTrellisSkSwizMetal {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) splits: usize,
    pub(crate) su: ScaleForm,
    pub(crate) bm: usize,
    pub(crate) indirect: bool,
    pub(crate) xh_off: usize,
    pub(crate) ind_slot: usize,
    pub(crate) ws32: u8,
}

fn sk_swiz_key(k: &PickedTrellisSkSwizMetal) -> u64 {
    pg_sk_load_key(k.site, k.splits, k.su, k.bm, (5, k.ws32, false, k.indirect))
}

fn sk_swiz_accepts(k: &PickedTrellisSkSwizMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 | 3 | 5 => form.name() == "f32",
        2 => form.name() == k.site.form.name(),
        4 => k.su.matches(form),
        _ => false,
    }
}

fn sk_swiz_load(k: &PickedTrellisSkSwizMetal, _: usize) -> Option<Load> {
    let out = k.site.rows * k.site.n;
    let layout = (pg_sg_nblk(true, k.ws32), pg_sg_threads(k.bm, true, k.ws32));
    pg_sk_load_for(
        k.site,
        (k.splits, k.bm),
        k.su,
        layout,
        0.25,
        &[(4 * k.splits * out) as f64 * 0.01],
        true,
    )
}

fn sk_swiz_launches(k: &PickedTrellisSkSwizMetal, step: &Step) -> Vec<Launch> {
    let layout = (pg_sg_nblk(true, k.ws32), pg_sg_threads(k.bm, true, k.ws32));
    pg_sk_launch_for(
        k.site,
        (k.splits, k.bm, k.bits),
        k.su,
        layout,
        (k.indirect, k.ind_slot, 1),
        Some((5, k.xh_off)),
        step,
    )
}

/// Scalar `nr <= 3` non-split grouped k3 decode (1,536 B SMEM).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(pg_swiz_name(
        self.bm,
        self.ws32,
        if self.rot_out.is_some() { 3 } else { 2 },
    )),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k / 2,
    guess = GUESS,
    accepts = pf_swiz_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(pg_sg_threads(self.bm, false, self.ws32), PG_SWIZ_TX_SMEM),
    order = Order::PerConfig,
    source = split_source(pg_swiz_entry(
        self.bm,
        self.ws32,
        if self.rot_out.is_some() { 3 } else { 2 },
    )),
    launches = pf_swiz_launches,
    load = pf_swiz_load,
    overwrites,
)]
pub(crate) struct PickedTrellisPfSwizMetal {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) bm: usize,
    pub(crate) scales: [ScaleForm; 2],
    pub(crate) turned_at: usize,
    pub(crate) indirect: bool,
    pub(crate) xh_off: usize,
    pub(crate) ind_slot: usize,
    pub(crate) rot_out: Option<(usize, usize, ScaleForm)>,
    pub(crate) ws32: u8,
}

fn pf_swiz_accepts(p: &PickedTrellisPfSwizMetal, input: usize, form: &dyn Stored) -> bool {
    let Some(orig) = input.checked_sub(1) else {
        return form.name() == "f32";
    };
    if let Some((at, _, su)) = p.rot_out
        && orig == at
    {
        return su.matches(form);
    }
    grouped_accepts(&p.site, p.scales, Some(p.turned_at), orig, form)
}

fn pf_swiz_load(p: &PickedTrellisPfSwizMetal, _: usize) -> Option<Load> {
    let mut load = grouped_load(&p.site, p.scales, 4, false);
    let tiles = max_tiles(p.site.rows, p.site.count, p.bm);
    let th = pg_sg_threads(p.bm, false, p.ws32);
    load.threads = (p.site.n / BLOCK) * tiles * th;
    load.group = th;
    load.reads[2] = (4 * (1 + 3 * tiles + p.site.rows)) as f64;
    for r in &mut load.reads {
        *r *= 0.25;
    }
    load.written *= 0.25;
    load.flight = 512.0;
    Some(load)
}

fn pf_swiz_launches(p: &PickedTrellisPfSwizMetal, step: &Step) -> Vec<Launch> {
    let s = p.site;
    let th = pg_sg_threads(p.bm, false, p.ws32);
    let shape = if p.indirect {
        Shape::indirect(
            step.reads[3],
            indirect_meta_offset(s.rows, s.count, p.bm, p.ind_slot),
            th,
        )
    } else {
        Shape::grid((s.n / BLOCK, max_tiles(s.rows, s.count, p.bm)), th)
    };
    let flags = 1 | ((p.scales[0].code() as usize) << 1) | ((p.scales[1].code() as usize) << 3);
    let mut args = vec![
        step.read(1),
        step.read(2),
        step.read(3),
        s.su_arg(step, 4),
        s.sv_arg(step, 5),
        step.read(if s.has_extra() { 6 } else { 1 }),
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.k),
        Arg::count(s.count),
        Arg::count(s.repeat),
        Arg::count(s.first),
        Arg::value(&p.bits),
        Arg::value(&p.book),
        Arg::count(flags),
        Arg::value(&s.post),
        Arg::value(&s.cap),
        Arg::at(step.reads[p.turned_at + 1], p.xh_off),
    ];
    if let Some((at, su_first, su)) = p.rot_out {
        args.push(Arg::at(step.reads[at + 1], su_first * s.n));
        let mode = su.code();
        args.push(Arg::value(&mode));
    }
    vec![Launch { args, shape }]
}

/// Builds a companion `overwrites` draft prepending `Read::Draft(nax_idx)`.
fn with_nax_read(nax_idx: usize, reads: &[Read]) -> Vec<Read> {
    let mut out = Vec::with_capacity(reads.len() + 1);
    out.push(Read::Draft(nax_idx));
    out.extend_from_slice(reads);
    out
}

/// Companion `PickGuSkSwizMetal` draft writing over `nax_idx`.
pub(crate) fn gusk_swiz_draft(
    nax_idx: usize,
    k: PickGuSkSwizMetal,
    reads: &[Read],
    len: usize,
) -> Draft {
    Draft::new(k, with_nax_read(nax_idx, reads), len)
}

/// Companion `PickedTrellisSkSwizMetal` draft writing over `nax_idx`.
pub(crate) fn sk_swiz_draft(
    nax_idx: usize,
    k: PickedTrellisSkSwizMetal,
    reads: &[Read],
    len: usize,
) -> Draft {
    Draft::new(k, with_nax_read(nax_idx, reads), len)
}

/// Companion `PickedTrellisPfSwizMetal` draft writing over `nax_idx`.
pub(crate) fn pf_swiz_draft(
    nax_idx: usize,
    k: PickedTrellisPfSwizMetal,
    reads: &[Read],
    len: usize,
) -> Draft {
    Draft::new(k, with_nax_read(nax_idx, reads), len)
}
