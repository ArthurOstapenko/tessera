//! Fused MoE chain lowering for pre-turned grouped decode (`s10 = 5`).

use crate::pg_group::{GroupMode, group_draft_chain, indirect_meta_offset};
use crate::pg_meta::{
    pg_guact_entry, pg_guact_name, pg_gusk_entry, pg_nax_entry, pg_nax_name, pg_sg_nblk,
    pg_sg_threads, pg_split_on, pg_split_order, pg_swiz4_on, pg_tx_smem, pg_ws_name, pg_ws32_for,
};
use crate::pg_rule::{
    PgKnobs, PickedTrellisPgMetal, PickedTrellisPgSkMetal, dn_splits_for, split_k_width,
};
use crate::pg_split::{
    PickGuSkSwizMetal, PickedTrellisPfSwizMetal, PickedTrellisSkSwizMetal, gusk_launch_with,
    gusk_load_for, gusk_load_key, gusk_swiz_draft, pf_swiz_draft, sk_swiz_draft,
};
use crate::{split_source, turn_source, tx_source};
use tessera_graph::Order;
use tessera_linear::io::BLOCK;
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree};
use tessera_mem::trellis::parse_form_any;
use tessera_metal_trellis::{GUESS, ScaleForm, pick_reduce_draft};

const PG_TURN_THREADS: usize = 128;

fn pg_aux_load(
    [rows, cols, count, bm]: [usize; 4],
    trips: f64,
    reads: Vec<f64>,
    written: f64,
) -> Option<Load> {
    let tiles = max_tiles(rows, count, bm);
    Some(Load {
        threads: (cols / BLOCK) * tiles * PG_TURN_THREADS,
        group: PG_TURN_THREADS,
        trips,
        reads,
        written,
        flight: 512.0,
        ..Load::default()
    })
}

fn pg_aux_shape(
    meta: tessera_lower::Slot,
    [rows, cols, count, bm]: [usize; 4],
    slot: usize,
    indirect: bool,
) -> Shape {
    if indirect {
        Shape::indirect(
            meta,
            indirect_meta_offset(rows, count, bm, slot),
            PG_TURN_THREADS,
        )
    } else {
        Shape::grid((cols / BLOCK, max_tiles(rows, count, bm)), PG_TURN_THREADS)
    }
}

/// Dual compact Hadamard pre-turn for sibling gate and up projections.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.swiz4 { "picked_metal_turn_pg2_4" } else { "picked_metal_turn_pg2" },
    sizes = [self.rows, self.k, self.count, self.repeat, self.bm],
    work = 2 * self.rows * self.k,
    guess = GUESS,
    accepts = turn2_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(PG_TURN_THREADS, 0),
    order = Order::PerConfig,
    source = turn_source("tm_pick_turn_pg2"),
    launches = turn2_launches,
    load = turn2_load,
    shared,
)]
struct PickTurnPg2 {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    bm: usize,
    su_firsts: [usize; 2],
    su: [ScaleForm; 2],
    indirect: bool,
    swiz4: bool,
}

fn turn2_accepts(t: &PickTurnPg2, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 => t.su[0].matches(form),
        3 => t.su[1].matches(form),
        _ => form.name() == "f32",
    }
}

fn turn2_load(t: &PickTurnPg2, _: usize) -> Option<Load> {
    let tiles = max_tiles(t.rows, t.count, t.bm);
    let reads = vec![
        (4 * (t.rows / t.repeat) * t.k) as f64 * 0.25,
        (4 * (1 + 3 * tiles + t.rows)) as f64 * 0.25,
        t.su[0].bytes(t.count * t.k) * 0.25,
        t.su[1].bytes(t.count * t.k) * 0.25,
    ];
    pg_aux_load(
        [t.rows, t.k, t.count, t.bm],
        1.0,
        reads,
        (2 * t.rows * t.k) as f64,
    )
}

fn turn2_launches(t: &PickTurnPg2, step: &Step) -> Vec<Launch> {
    let su_modes = t.su[0].code() | (t.su[1].code() << 2) | (u32::from(t.swiz4) << 4);
    let mut args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], t.su_firsts[0] * t.k),
        Arg::at(step.reads[3], t.su_firsts[1] * t.k),
        step.out(),
    ];
    args.extend([t.rows, t.k, t.count, t.repeat, t.bm].map(Arg::count));
    args.push(Arg::value(&su_modes));
    let shape = pg_aux_shape(step.reads[1], [t.rows, t.k, t.count, t.bm], 1, t.indirect);
    vec![Launch { args, shape }]
}

/// Fused up + gate grouped split-K k3 decode (single indirect launch).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.up.form.suffixed(if self.split_nr {
        pg_nax_name(self.ws32, 0)
    } else {
        pg_ws_name(self.ws32, self.swiz4, 0)
    }),
    sizes = [self.up.rows, self.up.n, self.up.k, self.splits],
    work = if self.split_nr { self.up.rows * self.up.n * self.up.k } else { 2 * self.up.rows * self.up.n * self.up.k },
    guess = GUESS,
    accepts = gusk_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs {
        tensor_ops: true,
        ..Needs::metal(
            pg_sg_threads(self.bm, true, self.ws32),
            pg_tx_smem(self.bm, 5, self.ws32, true),
        )
    },
    order = Order::PerConfig,
    source = if self.split_nr {
        split_source(pg_nax_entry(self.bm, self.ws32, 0))
    } else {
        tx_source(pg_gusk_entry(self.bm, self.ws32, self.swiz4))
    },
    launches = gusk_launches,
    load = gusk_load,
    load_key = gusk_load_key(
        self.up,
        self.splits,
        self.bm,
        self.indirect,
        (self.ws32, self.swiz4, self.split_nr),
    ),
)]
struct PickGuSkMetal {
    up: Coded,
    gate: Coded,
    splits: usize,
    bm: usize,
    indirect: bool,
    ws32: u8,
    swiz4: bool,
    split_nr: bool,
}

fn gusk_accepts(k: &PickGuSkMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.up.form.name(),
        1 => form.name() == k.gate.form.name(),
        2 | 3 => form.name() == "f32",
        _ => false,
    }
}

fn gusk_load(k: &PickGuSkMetal, _: usize) -> Option<Load> {
    let scale = if k.split_nr { 0.24 } else { 0.48 };
    gusk_load_for(k.up, k.gate, (k.splits, k.bm, k.ws32), scale, &[])
}

fn gusk_launches(k: &PickGuSkMetal, step: &Step) -> Vec<Launch> {
    gusk_launch_with(k.up, (k.splits, k.bm, k.ws32, k.indirect), (0, 0), step)
}

/// Fused inline `ks = 1` up + gate + gated activation + down pre-turn.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.up.form.suffixed(pg_guact_name(self.ws32)),
    sizes = [self.up.rows, self.up.n, self.up.k, self.gate.post as usize + 1],
    work = 2 * self.up.rows * self.up.n * self.up.k,
    guess = GUESS,
    accepts = guact_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs {
        tensor_ops: true,
        ..Needs::metal(256, pg_tx_smem(32, 5, self.ws32, false))
    },
    order = Order::PerConfig,
    source = tx_source(pg_guact_entry(self.ws32)),
    launches = guact_launches,
    load = guact_load,
    load_key = tessera_lower::load_key((
        self.up.rows,
        self.up.n,
        self.up.k,
        self.up.count,
        self.up.post,
        self.gate.post,
        self.scales,
        (self.bm, self.indirect, self.ws32),
        self.up.form.name(),
    )),
)]
struct PickGuActMetal {
    up: Coded,
    gate: Coded,
    down_su_first: usize,
    bm: usize,
    scales: [ScaleForm; 3],
    indirect: bool,
    ws32: u8,
}

fn guact_accepts(k: &PickGuActMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.up.form.name(),
        1 => form.name() == k.gate.form.name(),
        2 | 3 => form.name() == "f32",
        4..=6 => k.scales[input - 4].matches(form),
        _ => false,
    }
}

fn guact_load(k: &PickGuActMetal, _: usize) -> Option<Load> {
    let s = k.up;
    let out = s.rows * s.n;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let mut load = Load {
        threads: (s.n / BLOCK) * tiles * 256,
        group: 256,
        trips: (2 * s.k / BLOCK) as f64,
        reads: vec![
            s.form.bytes(out * s.k) as f64 * 0.45,
            k.gate.form.bytes(out * s.k) as f64 * 0.45,
            (4 * (1 + 3 * tiles + s.rows)) as f64 * 0.45,
            (4 * s.rows * s.k) as f64 * 0.45,
            k.scales[0].bytes(s.count * s.n) * 0.45,
            k.scales[1].bytes(s.count * s.n) * 0.45,
            k.scales[2].bytes(s.count * s.n) * 0.45,
        ],
        written: (2 * out) as f64 * 0.45,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn guact_launches(k: &PickGuActMetal, step: &Step) -> Vec<Launch> {
    let s = k.up;
    let posts = s.post | (k.gate.post << 4);
    let modes = k.scales[0].code() | (k.scales[1].code() << 2) | (k.scales[2].code() << 4);
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        s.sv_arg(step, 4),
        k.gate.sv_arg(step, 5),
        Arg::at(step.reads[6], k.down_su_first * s.n),
        step.out(),
    ];
    args.extend([s.rows, s.n, s.k, s.count].map(Arg::count));
    args.extend([
        Arg::value(&posts),
        Arg::value(&s.cap),
        Arg::value(&k.gate.cap),
        Arg::value(&modes),
    ]);
    let shape = if k.indirect {
        Shape::indirect(
            step.reads[2],
            indirect_meta_offset(s.rows, s.count, k.bm, 0),
            256,
        )
    } else {
        Shape::grid((s.n / BLOCK, max_tiles(s.rows, s.count, k.bm)), 256)
    };
    vec![Launch { args, shape }]
}

/// Fused dual split-K reduce, gated post-op, and down compact pre-turn.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_redturn2",
    sizes = [self.up.rows, self.up.n, self.ks, self.gate.post as usize + 1],
    work = 2 * self.up.rows * self.up.n * self.ks,
    guess = GUESS,
    accepts = redturn2_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(PG_TURN_THREADS, 0),
    order = Order::PerConfig,
    source = turn_source("tm_pick_redturn2"),
    launches = redturn2_launches,
    load = redturn2_load,
    load_key = tessera_lower::load_key((
        self.up.rows,
        self.up.n,
        self.up.count,
        self.bm,
        self.ks,
        self.up.post,
        self.gate.post,
        self.scales,
        self.indirect,
        self.single_part,
        self.swiz4,
    )),
)]
struct PickRedTurn2 {
    up: Coded,
    gate: Coded,
    down_su_first: usize,
    bm: usize,
    ks: usize,
    scales: [ScaleForm; 3],
    indirect: bool,
    single_part: bool,
    swiz4: bool,
}

fn redturn2_accepts(r: &PickRedTurn2, input: usize, form: &dyn Stored) -> bool {
    let base = if r.single_part { 2 } else { 3 };
    let slot = input.checked_sub(base);
    slot.and_then(|i| r.scales.get(i))
        .map_or(form.name() == "f32", |s| s.matches(form))
}

fn redturn2_load(r: &PickRedTurn2, _: usize) -> Option<Load> {
    let (rows, n, count) = (r.up.rows, r.up.n, r.up.count);
    let tiles = max_tiles(rows, count, r.bm);
    let part = (4 * r.ks * rows * n) as f64;
    let mut reads = if r.single_part {
        vec![2.0 * part]
    } else {
        vec![part, part]
    };
    reads.extend([
        (4 * (1 + 3 * tiles + rows)) as f64,
        r.scales[0].bytes(count * n),
        r.scales[1].bytes(count * n),
        r.scales[2].bytes(count * n),
    ]);
    pg_aux_load(
        [rows, n, count, r.bm],
        r.ks as f64,
        reads,
        (2 * rows * n) as f64,
    )
}

fn redturn2_launches(r: &PickRedTurn2, step: &Step) -> Vec<Launch> {
    let (rows, n, count) = (r.up.rows, r.up.n, r.up.count);
    let posts = r.up.post | (r.gate.post << 4);
    let modes = r.scales[0].code()
        | (r.scales[1].code() << 2)
        | (r.scales[2].code() << 4)
        | (u32::from(r.swiz4) << 6);
    let (up_part, gate_part, ids_i) = if r.single_part {
        (
            step.read(0),
            Arg::at(step.reads[0], r.ks * rows * n),
            1usize,
        )
    } else {
        (step.read(0), step.read(1), 2usize)
    };
    let mut args = vec![
        up_part,
        gate_part,
        step.read(ids_i),
        r.up.sv_arg(step, ids_i + 1),
        r.gate.sv_arg(step, ids_i + 2),
        Arg::at(step.reads[ids_i + 3], r.down_su_first * n),
        step.out(),
    ];
    args.extend([rows, n, count, r.bm, r.ks].map(Arg::count));
    args.extend([
        Arg::value(&posts),
        Arg::value(&r.up.cap),
        Arg::value(&r.gate.cap),
        Arg::value(&modes),
    ]);
    let shape = pg_aux_shape(step.reads[ids_i], [rows, n, count, r.bm], 3, r.indirect);
    vec![Launch { args, shape }]
}

struct PgChain {
    up: Coded,
    up_reads: Vec<T>,
    up_scales: [ScaleForm; 2],
    gate: Coded,
    gate_reads: Vec<T>,
    gate_scales: [ScaleForm; 2],
}

fn site_scales(tree: &Tree, reads: &[T]) -> [ScaleForm; 2] {
    [
        ScaleForm::of(tree.node(reads[3]).form),
        ScaleForm::of(tree.node(reads[4]).form),
    ]
}

fn walk_pg_chain(tree: &Tree, down_at: T, down: Coded, down_reads: &[T]) -> Option<PgChain> {
    if !down.turned || !matches!(down.post, 0 | 1) || down.repeat != 1 || down.any_bf16() {
        return None;
    }
    let gate_t = down_reads[0];
    if tree.root(gate_t) || tree.compute_at(gate_t) != tree.compute_at(down_at) {
        return None;
    }
    let (gate, gate_reads) = Coded::find_capped(tree, gate_t, BLOCK)?;
    if !gate.turned
        || gate.any_bf16()
        || !matches!(gate.post, 2 | 4 | 7)
        || parse_form_any(gate.form.name()) != Some((6, 3))
        || (gate.rows, gate.n, gate.count, gate.first, gate_reads[2])
            != (down.rows, down.k, down.count, down.first, down_reads[2])
    {
        return None;
    }
    let up_t = *gate_reads.get(5)?;
    if tree.root(up_t) || tree.compute_at(up_t) != tree.compute_at(down_at) {
        return None;
    }
    let (up, up_reads) = Coded::find_capped(tree, up_t, BLOCK)?;
    let key = |c: &Coded, r: &[T]| (c.rows, c.n, c.k, c.count, c.first, c.repeat, r[0], r[2]);
    if !up.turned
        || up.any_bf16()
        || !matches!(up.post, 0 | 3 | 6)
        || parse_form_any(up.form.name()) != Some((6, 3))
        || key(&up, &up_reads) != key(&gate, &gate_reads)
    {
        return None;
    }
    let up_scales = site_scales(tree, &up_reads);
    let gate_scales = site_scales(tree, &gate_reads);
    Some(PgChain {
        up,
        up_reads,
        up_scales,
        gate,
        gate_reads,
        gate_scales,
    })
}

/// Fuses `up`, `gate`, and `down` for `s10 = 5` decode.
pub(crate) fn try_pg_chain(
    tree: &Tree,
    down_at: T,
    down: Coded,
    down_scales: [ScaleForm; 2],
    down_reads: &[T],
    knobs: PgKnobs<'_>,
    (mode, bm): (GroupMode, usize),
) -> Option<Vec<Draft>> {
    let c = walk_pg_chain(tree, down_at, down, down_reads)?;
    let tune = knobs.pg;
    let fuse_mode = tune.pg_gu_fuse();
    let gu_width = if fuse_mode >= 2 && tune.grp_split_gu() != 0 {
        2
    } else {
        1
    };
    let ks_gu = split_k_width(
        knobs,
        c.gate.rows,
        c.gate.count,
        c.gate.n,
        c.gate.k,
        gu_width,
    );
    let ks_dn = dn_splits_for(knobs, tree, down, c.gate.repeat);
    let ws32 = pg_ws32_for(tune, tree, down.rows);
    let swiz4 = pg_swiz4_on(bm, 5, ws32, tune.pg_swiz4() != 0);
    let split_nr = pg_split_on(bm, 5, swiz4, tune.pg_split_nr() != 0);
    let use_guact = fuse_mode == 3
        && ks_gu == 1
        && bm == 32
        && !swiz4
        && !split_nr
        && ws32 == 4
        && c.gate.rows < tune.pg_ws32_max_rows();
    let use_gusk = !use_guact && (fuse_mode >= 2 || (fuse_mode == 1 && ks_gu > 1));
    let order = if split_nr {
        pg_split_order(tune.pg_lpt())
    } else {
        mode.order
    };
    let gu_blk = if use_gusk || ks_gu > 1 {
        pg_sg_nblk(true, ws32)
    } else {
        BLOCK
    };
    let dn_blk = if ks_dn > 1 {
        pg_sg_nblk(true, ws32)
    } else {
        BLOCK
    };
    let gu_grid_x = (c.gate.n / gu_blk) * ks_gu * if use_gusk { 2 } else { 1 };
    let slots = mode.indirect.then_some([
        gu_grid_x,
        c.gate.k / BLOCK,
        (down.n / dn_blk) * ks_dn,
        if use_gusk || ks_gu > 1 {
            c.gate.n / BLOCK
        } else {
            0
        },
    ]);
    let mut drafts = Vec::with_capacity(if split_nr { 10 } else { 7 });
    drafts.push(group_draft_chain(
        down.rows,
        down.count,
        down.first,
        bm,
        Read::Node(down_reads[2]),
        slots,
        order,
    ));
    let turn2 = PickTurnPg2 {
        rows: c.gate.rows,
        k: c.gate.k,
        count: c.gate.count,
        repeat: c.gate.repeat,
        bm,
        su_firsts: [c.up.su_first, c.gate.su_first],
        su: [c.up_scales[0], c.gate_scales[0]],
        indirect: mode.indirect,
        swiz4,
    };
    drafts.push(Draft::new(
        turn2,
        [
            Read::Node(c.up_reads[0]),
            Read::Draft(0),
            Read::Node(c.up_reads[3]),
            Read::Node(c.gate_reads[3]),
        ],
        2 * c.gate.rows * c.gate.k,
    ));
    let gate_xh_off = c.gate.rows * c.gate.k;
    let mk_red2 = |single_part, parts: &[Read]| {
        let red2 = PickRedTurn2 {
            up: c.up,
            gate: c.gate,
            down_su_first: down.su_first,
            bm,
            ks: ks_gu,
            scales: [c.up_scales[1], c.gate_scales[1], down_scales[0]],
            indirect: mode.indirect,
            single_part,
            swiz4,
        };
        let mut r = parts.to_vec();
        r.extend([
            Read::Draft(0),
            Read::Node(c.up_reads[4]),
            Read::Node(c.gate_reads[4]),
            Read::Node(down_reads[3]),
        ]);
        Draft::new(red2, r, down.rows * down.k)
    };
    let push_sk = |drafts: &mut Vec<Draft>,
                   site: Coded,
                   su,
                   xh_off,
                   (nax_slot, swiz_slot),
                   splits,
                   reads: Vec<Read>| {
        let sk = PickedTrellisPgSkMetal {
            site,
            bits: 6,
            splits,
            su,
            bm,
            indirect: mode.indirect,
            s10: 5,
            turned_at: Some(4),
            xh_off,
            ind_slot: nax_slot,
            ws32,
            swiz4,
            split_nr,
        };
        let len = splits * site.rows * site.n;
        let idx = drafts.len();
        drafts.push(Draft::new(sk, reads.clone(), len));
        if split_nr {
            let swiz = PickedTrellisSkSwizMetal {
                site,
                bits: 6,
                splits,
                su,
                bm,
                indirect: mode.indirect,
                xh_off,
                ind_slot: swiz_slot,
                ws32,
            };
            drafts.push(sk_swiz_draft(idx, swiz, &reads, len));
        }
        drafts.len() - 1
    };
    let push_pf = |drafts: &mut Vec<Draft>,
                   site: Coded,
                   scales,
                   turned_at,
                   xh_off,
                   (nax_slot, swiz_slot),
                   rot_out,
                   reads: Vec<Read>,
                   len: usize| {
        let pf = PickedTrellisPgMetal {
            site,
            bits: 6,
            book: 3,
            bm,
            scales,
            turned_at: Some(turned_at),
            indirect: mode.indirect,
            s10: 5,
            xh_off,
            ind_slot: nax_slot,
            rot_out,
            ws32,
            swiz4,
            split_nr,
        };
        let idx = drafts.len();
        drafts.push(Draft::new(pf, reads.clone(), len));
        if split_nr {
            let swiz = PickedTrellisPfSwizMetal {
                site,
                bits: 6,
                book: 3,
                bm,
                scales,
                turned_at,
                indirect: mode.indirect,
                xh_off,
                ind_slot: swiz_slot,
                rot_out,
                ws32,
            };
            drafts.push(pf_swiz_draft(idx, swiz, &reads, len));
        }
        drafts.len() - 1
    };
    let down_xh_draft = if use_guact {
        let guact = PickGuActMetal {
            up: c.up,
            gate: c.gate,
            down_su_first: down.su_first,
            bm,
            scales: [c.up_scales[1], c.gate_scales[1], down_scales[0]],
            indirect: mode.indirect,
            ws32,
        };
        let guact_reads = [
            Read::Node(c.up_reads[1]),
            Read::Node(c.gate_reads[1]),
            Read::Draft(0),
            Read::Draft(1),
            Read::Node(c.up_reads[4]),
            Read::Node(c.gate_reads[4]),
            Read::Node(down_reads[3]),
        ];
        drafts.push(Draft::new(guact, guact_reads, down.rows * down.k));
        drafts.len() - 1
    } else if use_gusk {
        let gusk = PickGuSkMetal {
            up: c.up,
            gate: c.gate,
            splits: ks_gu,
            bm,
            indirect: mode.indirect,
            ws32,
            swiz4,
            split_nr,
        };
        let gusk_reads = [
            Read::Node(c.up_reads[1]),
            Read::Node(c.gate_reads[1]),
            Read::Draft(0),
            Read::Draft(1),
        ];
        let part_len = 2 * ks_gu * c.up.rows * c.up.n;
        let idx = drafts.len();
        drafts.push(Draft::new(gusk, gusk_reads, part_len));
        if split_nr {
            let swiz = PickGuSkSwizMetal {
                up: c.up,
                gate: c.gate,
                splits: ks_gu,
                bm,
                indirect: mode.indirect,
                ws32,
            };
            drafts.push(gusk_swiz_draft(idx, swiz, &gusk_reads, part_len));
        }
        let gu_done = drafts.len() - 1;
        drafts.push(mk_red2(true, &[Read::Draft(gu_done)]));
        drafts.len() - 1
    } else if ks_gu > 1 {
        let up_done = push_sk(
            &mut drafts,
            c.up,
            c.up_scales[0],
            0,
            (0, 4),
            ks_gu,
            vec![
                Read::Node(c.up_reads[0]),
                Read::Node(c.up_reads[1]),
                Read::Draft(0),
                Read::Node(c.up_reads[3]),
                Read::Draft(1),
            ],
        );
        let gate_done = push_sk(
            &mut drafts,
            c.gate,
            c.gate_scales[0],
            gate_xh_off,
            (0, 4),
            ks_gu,
            vec![
                Read::Node(c.gate_reads[0]),
                Read::Node(c.gate_reads[1]),
                Read::Draft(0),
                Read::Node(c.gate_reads[3]),
                Read::Draft(1),
            ],
        );
        drafts.push(mk_red2(
            false,
            &[Read::Draft(up_done), Read::Draft(gate_done)],
        ));
        drafts.len() - 1
    } else {
        let up_done = push_pf(
            &mut drafts,
            c.up,
            c.up_scales,
            5,
            0,
            (0, 4),
            None,
            vec![
                Read::Node(c.up_reads[0]),
                Read::Node(c.up_reads[1]),
                Read::Draft(0),
                Read::Node(c.up_reads[3]),
                Read::Node(c.up_reads[4]),
                Read::Draft(1),
            ],
            c.up.rows * c.up.n,
        );
        push_pf(
            &mut drafts,
            c.gate,
            c.gate_scales,
            6,
            gate_xh_off,
            (0, 4),
            Some((7, down.su_first, down_scales[0])),
            vec![
                Read::Node(c.gate_reads[0]),
                Read::Node(c.gate_reads[1]),
                Read::Draft(0),
                Read::Node(c.gate_reads[3]),
                Read::Node(c.gate_reads[4]),
                Read::Draft(up_done),
                Read::Draft(1),
                Read::Node(down_reads[3]),
            ],
            down.rows * down.k,
        )
    };
    if ks_dn > 1 {
        let sk_done = push_sk(
            &mut drafts,
            down,
            down_scales[0],
            0,
            (2, 5),
            ks_dn,
            vec![
                Read::Draft(down_xh_draft),
                Read::Node(down_reads[1]),
                Read::Draft(0),
                Read::Node(down_reads[3]),
                Read::Draft(down_xh_draft),
            ],
        );
        let mut red_reads = vec![
            Read::Draft(sk_done),
            Read::Node(down_reads[2]),
            Read::Node(down_reads[4]),
        ];
        if down.has_extra() {
            red_reads.push(Read::Node(down_reads[5]));
        }
        drafts.push(pick_reduce_draft(down, ks_dn, down_scales[1], red_reads));
    } else {
        let mut dn_reads = vec![
            Read::Draft(down_xh_draft),
            Read::Node(down_reads[1]),
            Read::Draft(0),
            Read::Node(down_reads[3]),
            Read::Node(down_reads[4]),
        ];
        if down.has_extra() {
            dn_reads.push(Read::Node(down_reads[5]));
        }
        let turned_at = dn_reads.len();
        dn_reads.push(Read::Draft(down_xh_draft));
        push_pf(
            &mut drafts,
            down,
            down_scales,
            turned_at,
            0,
            (2, 5),
            None,
            dn_reads,
            down.rows * down.n,
        );
    }
    Some(drafts)
}
