//! Fused CUDA decode rotated trellis MoE (`rows=1..8`).

use super::moe_decode_pick::{
    DEC_BM, DEC_DSU_SHIFT, DEC_DSV_SHIFT, DEC_FIXED_MIX, DEC_GROUPED, DEC_GSU_SHIFT, DEC_GSV_SHIFT,
    DEC_HAS_SIGNS_IN, DEC_HAS_SIGNS_OUT, DEC_NO_MIX, DEC_OUT_BF16, DEC_PLAIN_RELU2,
    DEC_SIGNS_IN_BF16, DEC_SIGNS_OUT_BF16, DEC_USU_SHIFT, DEC_USV_SHIFT, DEC_W_BF16, DEC_X_BF16,
    DEC_ZERO_PHASE, DecKnobs, DecodeMoeTune, btab_chunk_words, dec_pick, dec_smem_for, dec_source,
    decode_knob_sk, decode_slots, fused_gu_pick, fused_gu_ready, pick_split_k, pick_wt_words,
};
use super::moe_decode_plain::{DecodeChain, emit_decode_drafts, propose_plain_decode};
use super::moe_prefill::{PrefillMoeTune, chain_is_mx8};
use super::{
    CodedChain, MixSite, Pick, down_two_phase, dtr_needs, elem, match_mix, meta_len,
    prefill_min_rows, walk_chain,
};
use crate::{cuda_rule, f32_only, scale_accepts, scale_elem_bytes};
use tessera_device::io::{BLOCK, THREADS, x_accepts};
use tessera_device::trellis_form::{batched_sk_cap, exp_active_tiles, global_experts, is_batched};
use tessera_graph::{Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Shape, Step, T, Term, Tree};

/// Enables pre-wait static weight prefetch in `DecDown`.
pub(crate) const DEC_EARLY_PDL: u32 = 1 << 25;

fn fc1_pick(k: &DecFc1) -> Pick {
    let codes = [(k.gk2, k.gbook), (k.uk2, k.ubook)];
    if k.fused_gu
        && let Some(mut p) = fused_gu_pick(
            k.gk2,
            k.gbook,
            k.uk2,
            k.ubook,
            k.knobs.q7x_smem,
            k.knobs.fused_gu_all,
        )
    {
        if p.book == 6 && k.knobs.gu_par && matches!(k.gk2, 3 | 4) {
            let mult = if k.knobs.wide_par { 4 } else { 2 };
            p.smem = (2048 + 2 * mult * 128 * k.gk2 as usize) * 4;
        } else if k.knobs.eff_reg_gu(4, p) {
            p.smem = (2048 + 16) * 4;
        } else {
            let wt = pick_wt_words(p, &codes, k.knobs.q7x_smem);
            let tma = k.knobs.eff_tma(4, p);
            let btab = if tma && p.k2.is_none_or(|k2| k2 >= 8) {
                1024
            } else {
                2048
            };
            let mbar = if tma { 16 } else { 0 };
            p.smem = (btab + 2 * wt) * 4 + mbar;
        }
        return p;
    }
    let mut p = dec_pick(0, &codes);
    if k.knobs.fc1_par && k.knobs.q7x_smem && p.book == 6 && k.gk2 <= 4 {
        p.smem = dec_smem_for(2 * 128 * k.gk2 as usize, k.knobs.eff_chunk(), false, false)[0];
    } else {
        let wt = if k.knobs.eff_reg_fc1(1, p) {
            0
        } else {
            pick_wt_words(p, &codes, k.knobs.q7x_smem)
        };
        let chunk = k.knobs.eff_chunk_for(p, wt);
        p.smem = dec_smem_for(wt, chunk, k.knobs.eff_tma(1, p), false)[0];
    }
    p
}

/// Fused decode split-K rotated trellis gate, up, and SwiGLU prep.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_dec_fc1",
    order = Order::PerConfig,
    source = dec_source(if self.fused_gu { 4 } else { 1 }, fc1_pick(self), &[(self.gk2, self.gbook), (self.uk2, self.ubook)], self.knobs),
    launches = fc1_launches,
    load = fc1_load,
    load_key = tessera_lower::load_key((
        [self.rows, self.total_rows, self.hidden, self.ffn, self.count, self.repeat, self.max_slots, self.local_slots, self.split_k],
        (self.flags, self.fused_gu, self.knobs.q7x_smem, self.knobs.gu_par, self.knobs.fc1_par, self.knobs.wide_par, self.knobs.tma, self.knobs.reg_fc1, self.knobs.reg_gu, self.knobs.eff_chunk(), self.gate_form.name(), self.up_form.name()),
    )),
    sizes = [self.rows, self.hidden, self.ffn, self.split_k],
    work = self.max_slots * (2 - usize::from((self.flags & DEC_PLAIN_RELU2) != 0)) * self.hidden * self.ffn,
    accepts = fc1_accepts,
    emits = f32_only,
    needs = dtr_needs(fc1_pick(self).smem),
    unproven,
    pdl,
)]
pub(crate) struct DecFc1 {
    pub(crate) rows: usize,
    pub(crate) total_rows: usize,
    pub(crate) hidden: usize,
    pub(crate) ffn: usize,
    pub(crate) count: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
    pub(crate) scale_firsts: [usize; 5],
    pub(crate) max_slots: usize,
    pub(crate) local_slots: usize,
    pub(crate) split_k: usize,
    pub(crate) fused_gu: bool,
    pub(crate) gk2: u32,
    pub(crate) gbook: u32,
    pub(crate) uk2: u32,
    pub(crate) ubook: u32,
    pub(crate) flags: u32,
    pub(crate) up_cap: f32,
    pub(crate) gate_cap: f32,
    pub(crate) gate_form: &'static dyn Stored,
    pub(crate) up_form: &'static dyn Stored,
    pub(crate) knobs: DecKnobs,
}
fn fc1_accepts(k: &DecFc1, input: usize, form: &dyn Stored) -> bool {
    const SHIFTS: [(usize, u32); 5] = [
        (3, DEC_GSU_SHIFT),
        (4, DEC_GSV_SHIFT),
        (6, DEC_USU_SHIFT),
        (7, DEC_USV_SHIFT),
        (8, DEC_DSU_SHIFT),
    ];
    if let Some(&(_, s)) = SHIFTS.iter().find(|&&(i, _)| i == input) {
        return scale_accepts(k.flags, s, form);
    }
    match input {
        0 => x_accepts((k.flags & DEC_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == k.gate_form.name(),
        5 => form.name() == k.up_form.name(),
        9 if (k.flags & DEC_HAS_SIGNS_IN) != 0 => {
            x_accepts((k.flags & DEC_SIGNS_IN_BF16) != 0, form)
        }
        _ => false,
    }
}
fn fc1_launches(k: &DecFc1, step: &Step) -> Vec<Launch> {
    let scale_at = |read_idx: usize, sf_idx: usize, dim: usize| {
        Arg::at(step.reads[read_idx], k.scale_firsts[sf_idx] * dim)
    };
    let sg_idx = if (k.flags & DEC_HAS_SIGNS_IN) != 0 {
        9
    } else {
        0
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        scale_at(3, 0, k.hidden),
        scale_at(4, 1, k.ffn),
        step.read(5),
        scale_at(6, 2, k.hidden),
        scale_at(7, 3, k.ffn),
        scale_at(8, 4, k.ffn),
        step.read(sg_idx),
        step.out(),
    ];
    if k.fused_gu {
        for n in [k.total_rows, k.hidden, k.ffn, k.count, k.repeat, k.first] {
            args.push(Arg::count(n));
        }
        args.extend([
            Arg::value(&k.flags),
            Arg::value(&k.up_cap),
            Arg::value(&k.gate_cap),
        ]);
        let shape = Shape::grid((k.ffn / BLOCK, k.max_slots), THREADS);
        return crate::one_launch(args, shape);
    }
    args.extend([step.out_at(1), step.out_at(2)]);
    let counts = [
        k.total_rows,
        k.hidden,
        k.ffn,
        k.count,
        k.repeat,
        k.first,
        k.split_k,
    ];
    args.extend(counts.map(Arg::count));
    args.extend(
        [k.gk2, k.gbook, k.uk2, k.ubook, k.flags]
            .iter()
            .map(Arg::value),
    );
    args.extend([Arg::value(&k.up_cap), Arg::value(&k.gate_cap)]);
    let mult = 2 - usize::from((k.flags & DEC_PLAIN_RELU2) != 0);
    let shape = Shape::grid(((k.ffn / BLOCK) * mult * k.split_k, k.max_slots), THREADS);
    crate::one_launch(args, shape)
}
fn fc1_load(k: &DecFc1, _: usize) -> Option<Load> {
    let x_elem = elem((k.flags & DEC_X_BF16) != 0);
    let x_rows = k.total_rows / k.repeat;
    let grouped = (k.flags & DEC_GROUPED) != 0;
    let plain = (k.flags & DEC_PLAIN_RELU2) != 0;
    let mats = if plain { 1 } else { 2 };
    let chunks = k.ffn / BLOCK;
    let bwords = btab_chunk_words(grouped);
    let slots = k.local_slots.min(k.max_slots).max(1);
    let gate_bytes = k.gate_form.bytes(slots * k.hidden * k.ffn) as f64;
    let up_bytes = k.up_form.bytes(slots * k.hidden * k.ffn) as f64;
    let ids_bytes = if grouped {
        4 * meta_len(k.total_rows, k.count, DEC_BM)
    } else {
        4 * k.total_rows
    };
    let mid_bytes = if k.fused_gu {
        0.0
    } else {
        (4 * mats * k.split_k * slots * k.ffn) as f64
    };
    let mid_dram = if plain { mid_bytes } else { 0.0 };
    let btab_bytes = (4 * slots * chunks * bwords) as f64;
    let su_bpe = scale_elem_bytes(k.flags, DEC_GSU_SHIFT)
        + if plain {
            0.0
        } else {
            scale_elem_bytes(k.flags, DEC_USU_SHIFT)
        };
    let sv_bpe = scale_elem_bytes(k.flags, DEC_GSV_SHIFT)
        + scale_elem_bytes(k.flags, DEC_DSU_SHIFT)
        + if plain {
            0.0
        } else {
            scale_elem_bytes(k.flags, DEC_USV_SHIFT)
        };
    let mut reads = vec![
        gate_bytes,
        (x_elem * x_rows * k.hidden) as f64,
        ids_bytes as f64,
        su_bpe * (slots * k.hidden) as f64,
        sv_bpe * (slots * k.ffn) as f64,
        mid_dram,
    ];
    if !plain {
        reads.push(up_bytes);
    }
    if (k.flags & DEC_HAS_SIGNS_IN) != 0 {
        let sg_elem = elem((k.flags & DEC_SIGNS_IN_BF16) != 0);
        reads.push((sg_elem * k.hidden) as f64);
    }
    // Grouped slots merge repeated experts into fewer CTAs.
    let active_slots = if grouped {
        (slots * 2 / 3).max(1)
    } else {
        slots
    };
    let cta_mats = if k.fused_gu { 1 } else { mats };
    let threads = chunks * cta_mats * k.split_k * active_slots * THREADS;
    let trips = (k.hidden / BLOCK).div_ceil(k.split_k) as f64;
    let mut load = Load {
        threads,
        group: THREADS,
        trips,
        reads,
        written: btab_bytes + mid_dram,
        flight: if grouped { 5.0 } else { 6.5 },
        group_bytes: fc1_pick(k).smem as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.loads = 1.0;
    load.trip.width = 4.0 + mid_bytes / (threads as f64 * trips).max(1.0);
    load.trip.held = 64.0;
    Some(load)
}
fn down_pick(k: &DecDown) -> Pick {
    let slot = 1 + usize::from(k.dual_ob);
    let kind = if k.dual_ob { 3 } else { 2 };
    let codes = [(k.dk2, k.dbook)];
    let mut p = dec_pick(slot, &codes);
    if !k.dual_ob && k.knobs.down_par && k.knobs.q7x_smem && p.book == 6 && matches!(k.dk2, 3 | 4) {
        let mult = if k.knobs.wide_par { 4 } else { 2 };
        let wt = mult * 128 * k.dk2 as usize;
        p.smem = (2 * wt + 2 * mult * 512) * 4;
    } else {
        let reg = k.knobs.eff_reg(kind, p);
        let wt = if reg {
            0
        } else {
            pick_wt_words(p, &codes, k.knobs.q7x_smem)
        };
        p.smem = dec_smem_for(wt, 4, k.knobs.eff_tma(kind, p), reg)[slot];
    }
    p
}
/// Fused decode trellis down projection, rows or atomic mix.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_dec_down",
    source = dec_source(if self.dual_ob { 3 } else { 2 }, down_pick(self), &[(self.dk2, self.dbook)], self.knobs),
    order = if (self.flags & (DEC_NO_MIX | DEC_FIXED_MIX)) != 0 { Order::PerConfig } else { Order::Any },
    launches = down_launches,
    load = down_load,
    needs = dtr_needs(down_pick(self).smem),
    accepts = down_accepts,
    emits = x_accepts((self.flags & DEC_OUT_BF16) != 0, form),
    sizes = [self.rows, self.out_dim, self.ffn],
    work = self.max_slots * self.out_dim * self.ffn,
    load_key = tessera_lower::load_key((
        [self.rows, self.total_rows, self.out_dim, self.ffn, self.count, self.k_top, self.max_slots],
        (self.dual_ob, self.flags, self.knobs.q7x_smem, self.knobs.down_par, self.knobs.wide_par, self.knobs.tma, self.knobs.reg8, self.knobs.reg12, self.down_form.name()),
    )),
    unproven,
    pdl,
)]
pub(crate) struct DecDown {
    pub(crate) rows: usize,
    pub(crate) total_rows: usize,
    pub(crate) out_dim: usize,
    pub(crate) ffn: usize,
    pub(crate) count: usize,
    pub(crate) k_top: usize,
    pub(crate) first: usize,
    pub(crate) sv_first: usize,
    pub(crate) max_slots: usize,
    pub(crate) dk2: u32,
    pub(crate) dbook: u32,
    pub(crate) dual_ob: bool,
    pub(crate) flags: u32,
    pub(crate) down_form: &'static dyn Stored,
    pub(crate) knobs: DecKnobs,
}

fn down_accepts(k: &DecDown, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & DEC_HAS_SIGNS_OUT) != 0;
    match input {
        0 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.down_form.name(),
        3 => scale_accepts(k.flags, DEC_DSV_SHIFT, form),
        4 => x_accepts((k.flags & DEC_W_BF16) != 0, form),
        5 if has_sg => x_accepts((k.flags & DEC_SIGNS_OUT_BF16) != 0, form),
        _ => false,
    }
}

fn down_launches(k: &DecDown, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & DEC_HAS_SIGNS_OUT) != 0;
    let fixed_mix = (k.flags & DEC_FIXED_MIX) != 0;
    let n_ob = k.out_dim / BLOCK;
    let make_args = |flags: u32| {
        let mut a = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.sv_first * k.out_dim),
            step.read(4),
            step.read(if has_sg { 5 } else { 0 }),
            step.out(),
            step.out_at(if fixed_mix { 1 } else { 0 }),
            step.out_at(if fixed_mix { 2 } else { 0 }),
        ];
        a.extend([k.total_rows, k.out_dim, k.ffn, k.count, k.k_top, k.first].map(Arg::count));
        a.extend([k.dk2, k.dbook, flags].iter().map(Arg::value));
        a
    };
    if (k.flags & (DEC_NO_MIX | DEC_FIXED_MIX)) != 0 {
        let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
        return crate::one_launch(
            make_args(k.flags),
            Shape::grid((across, k.max_slots), THREADS),
        );
    }
    down_two_phase(
        k.rows,
        k.out_dim,
        k.max_slots,
        k.dual_ob,
        make_args(k.flags | DEC_ZERO_PHASE),
        make_args(k.flags),
    )
}
fn down_load(k: &DecDown, _: usize) -> Option<Load> {
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let grouped = (k.flags & DEC_GROUPED) != 0;
    let no_mix = (k.flags & DEC_NO_MIX) != 0;
    let chunks = k.ffn / BLOCK;
    let ids_bytes = if grouped {
        4 * meta_len(k.total_rows, k.count, DEC_BM)
    } else {
        4 * k.total_rows
    };
    let mut reads = vec![
        k.down_form.bytes(k.max_slots * k.out_dim * k.ffn) as f64,
        (4 * k.max_slots * chunks * btab_chunk_words(grouped)) as f64,
        ids_bytes as f64,
        scale_elem_bytes(k.flags, DEC_DSV_SHIFT) * (k.max_slots * k.out_dim) as f64,
    ];
    if !no_mix {
        reads.push((elem((k.flags & DEC_W_BF16) != 0) * k.total_rows) as f64);
    }
    if (k.flags & DEC_HAS_SIGNS_OUT) != 0 {
        let sg_elem = elem((k.flags & DEC_SIGNS_OUT_BF16) != 0);
        reads.push((sg_elem * k.out_dim) as f64);
    }
    let out_elem = elem((k.flags & DEC_OUT_BF16) != 0);
    let out_rows = if no_mix { k.total_rows } else { k.rows };
    let mut load = Load {
        threads: across * k.max_slots * THREADS,
        group: THREADS,
        trips: chunks as f64,
        reads,
        written: (out_elem * out_rows * k.out_dim) as f64,
        flight: 1024.0,
        group_bytes: down_pick(k).smem as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}
fn match_signs_in(tree: &Tree, x_t: T, hidden: usize) -> Option<(T, bool, T, bool)> {
    if tree.root(x_t) {
        return None;
    }
    let node = tree.node(x_t);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let &[a, b] = node.args.as_slice() else {
        return None;
    };
    for (src, vec) in [(a, b), (b, a)] {
        let vn = tree.node(vec);
        let sn = tree.node(src);
        if tree.leaf(vec)
            && vn.shape == [hidden]
            && matches!(vn.form.name(), "f32" | "bf16")
            && matches!(sn.form.name(), "f32" | "bf16")
            && tree.elements(src) == tree.elements(x_t)
        {
            return Some((src, sn.form.name() == "bf16", vec, vn.form.name() == "bf16"));
        }
    }
    None
}
pub(crate) struct MoeChain {
    /// The Mix weights. A plain chain repeats `down_reads[4]`.
    pub(crate) w_t: T,
    pub(crate) rows: usize,
    pub(crate) k_top: usize,
    pub(crate) out_dim: usize,
    pub(crate) total_rows: usize,
    pub(crate) coded: CodedChain,
    pub(crate) x_in: T,
    pub(crate) x_bf16: bool,
    pub(crate) signs_in: Option<(T, bool)>,
    pub(crate) pre_min: usize,
}

impl std::ops::Deref for MoeChain {
    type Target = CodedChain;
    fn deref(&self) -> &CodedChain {
        &self.coded
    }
}

impl MoeChain {
    /// The chain for `coded` with Mix weights `w_t`.
    pub(crate) fn new(tree: &Tree, coded: CodedChain, w_t: T, rows: usize, k_top: usize) -> Self {
        let ex = global_experts(tree, coded.down_reads[1], coded.down.count);
        let (gate_x, gate_k) = (coded.gate_reads[0], coded.gate.k);
        let (x_in, x_bf16, signs_in) = match match_signs_in(tree, gate_x, gate_k) {
            Some((src, src_bf16, vec, vec_bf16)) => (src, src_bf16, Some((vec, vec_bf16))),
            None => (gate_x, coded.gate.x_bf16, None),
        };
        MoeChain {
            w_t,
            rows,
            k_top,
            out_dim: coded.down.n,
            total_rows: rows * k_top,
            x_in,
            x_bf16,
            signs_in,
            pre_min: prefill_min_rows(tree, rows, ex),
            coded,
        }
    }
}

pub(crate) fn match_moe_chain(tree: &Tree, at: T) -> Option<MoeChain> {
    let MixSite {
        down_at,
        w_t,
        rows,
        k_top,
        out_dim,
        ..
    } = match_mix(tree, at)?;
    let coded = walk_chain(tree, down_at)?;
    let total_rows = rows * k_top;
    if coded.compute != Compute::Bf16 || (coded.down.n, coded.down.rows) != (out_dim, total_rows) {
        return None;
    }
    Some(MoeChain::new(tree, coded, w_t, rows, k_top))
}
fn decode_rpe_cap(tree: &Tree, rows: usize, is_f16: bool) -> usize {
    let tgt = crate::plan_target(tree, rows);
    let tune = DecodeMoeTune::at(&tree.knobs, tgt);
    let base = if is_f16 {
        tune.max_rows_per_expert_f16(|| tune.max_rows_per_expert())
    } else {
        tune.max_rows_per_expert()
    };
    if base == 0 {
        return 0;
    }
    let set_in = |kernel, k| tree.knobs.lookup_at(kernel, k, &tgt).is_some();
    let dec_set = set_in("picked_trellis_decode", "max_rows_per_expert")
        || (is_f16 && set_in("picked_trellis_decode", "max_rows_per_expert_f16"));
    let pf_set = set_in("picked_trellis_moe_prefill", "min_rows_per_expert")
        || (is_f16 && set_in("picked_trellis_moe_prefill", "min_rows_per_expert_f16"));
    if dec_set || !pf_set {
        return base;
    }
    let pf = PrefillMoeTune::at(&tree.knobs, tgt);
    let pf_rpe = if is_f16 {
        pf.min_rows_per_expert_f16(|| pf.min_rows_per_expert())
    } else {
        pf.min_rows_per_expert()
    };
    base.max(pf_rpe)
}

/// True when `picked_trellis_decode` takes `rows` with `total_rows` routed.
pub(crate) fn decode_takes(tree: &Tree, rows: usize, total_rows: usize, experts: usize) -> bool {
    let tune = DecodeMoeTune::at(&tree.knobs, crate::plan_target(tree, rows));
    let max_rpe = tune.max_rows_per_expert();
    let rpe_cap =
        (rows > tune.rpe_cap_rows() && max_rpe > 0).then(|| experts.saturating_mul(max_rpe));
    rows > 0
        && rows <= tune.max_rows()
        && total_rows < prefill_min_rows(tree, rows, experts)
        && !rpe_cap.is_some_and(|cap| total_rows >= cap)
}

/// True when `picked_trellis_decode` takes `rows` for `codes`.
pub(crate) fn decode_takes_for(
    tree: &Tree,
    rows: usize,
    total_rows: usize,
    experts: usize,
    codes: [(u32, u32); 3],
) -> bool {
    let tune = DecodeMoeTune::at(&tree.knobs, crate::plan_target(tree, rows));
    let is_f16 = !chain_is_mx8(tree, rows, total_rows, experts, codes);
    let max_rpe = decode_rpe_cap(tree, rows, is_f16);
    let rpe_cap =
        (rows > tune.rpe_cap_rows() && max_rpe > 0).then(|| experts.saturating_mul(max_rpe));
    rows > 0
        && rows <= tune.max_rows()
        && total_rows < prefill_min_rows(tree, rows, experts)
        && !rpe_cap.is_some_and(|cap| total_rows >= cap)
}
/// True when ReLU^2 decode leaves K2 plain forms to decode.
pub fn relu2_defers(tree: &Tree, rows: usize, total_rows: usize, experts: usize) -> bool {
    let tune = DecodeMoeTune::at(&tree.knobs, crate::plan_target(tree, rows));
    rows <= tune.relu2_max_rows() && decode_takes(tree, rows, total_rows, experts)
}
/// Fuses decode rotated trellis MoE stages through Mix.
fn propose_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let Some(m) = match_moe_chain(tree, at) else {
        return propose_plain_decode(tree, at);
    };
    let tgt = crate::plan_target(tree, m.rows);
    let tune = DecodeMoeTune::at(&tree.knobs, tgt);
    let ex = global_experts(tree, m.down_reads[1], m.down.count);
    let codes = [(m.gk2, m.gbook), (m.uk2, m.ubook), (m.dk2, m.dbook)];
    if !decode_takes_for(tree, m.rows, m.total_rows, ex, codes) {
        return None;
    }
    let (grouped, max_slots) = decode_slots(&tune, m.rows, m.total_rows, m.down.count);
    let local_rows = m
        .total_rows
        .saturating_mul(m.down.count)
        .div_ceil(ex.max(1));
    let base_ctas = (m.gate.n / BLOCK) * 2 * max_slots;
    let dims = [m.gate.n, m.total_rows, m.down.count, ex, 2];
    let (knob_sk, u) = decode_knob_sk(tree, tgt, &tune, dims, base_ctas);
    let blk_per = m.gate.k / BLOCK;
    let user_reg = tree
        .knobs
        .at("picked_trellis_decode", "reg_fc1", &tgt)
        .is_some_and(|v| v != 0);
    let tma_fc1 = tune.tma() != 0 && !user_reg && (grouped || base_ctas <= 128);
    let knob_sk = if !u && tma_fc1 && tune.fc1_sk_target() == 0 && knob_sk > 2 && blk_per >= 8 {
        knob_sk.min(blk_per / 4)
    } else {
        knob_sk
    };
    let cap_sk = is_batched(tree) || (tune.sk_cap_rows() > 0 && m.rows >= tune.sk_cap_rows());
    let sk = batched_sk_cap(
        [m.gate.n, local_rows, m.down.count, max_slots, 2],
        [cap_sk, u],
        knob_sk,
        [tune.batch_sk_lo(), tune.batch_sk_hi()],
    );
    let exp_gu_ctas = (m.gate.n / BLOCK) * exp_active_tiles(local_rows, m.down.count, DEC_BM);
    let auto_gu = !u
        && tune.fused_gu_min_ctas() > 0
        && exp_gu_ctas >= tune.fused_gu_min_ctas()
        && fused_gu_ready(
            &tune,
            [(m.gk2, m.gbook), (m.uk2, m.ubook)],
            m.rows,
            exp_gu_ctas,
        );
    let split_k = if auto_gu {
        1
    } else {
        sk.map_or(1, |(slots, k)| {
            pick_split_k(&tune, [m.gate.k, m.gate.n, slots], k)
        })
    };
    let sk_ways: Vec<usize> = if knob_sk > 0 || split_k == 1 {
        vec![split_k]
    } else {
        vec![1, split_k]
    };
    let w_bf16 = tree.node(m.w_t).form.name() == "bf16";
    let out_bf16 = tree.node(at).form.name() == "bf16";
    let chain = DecodeChain {
        chain: m,
        mix: Some((w_bf16, out_bf16)),
        grouped,
        max_slots,
        sk_ways,
    };
    Some(emit_decode_drafts(tree, chain, &tune))
}
cuda_rule!("picked_trellis_decode", propose_decode);
