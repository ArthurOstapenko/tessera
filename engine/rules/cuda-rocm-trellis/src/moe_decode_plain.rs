//! Fused CUDA decode rotated trellis MoE for non-gated ReLU^2 blocks.

use super::PtrCastBf16;
use super::moe::{BLOCK, coded_compute, group_draft, parse_trellis, prefill_min_rows};
use super::moe_decode::{
    DEC_BM, DEC_DOWN_Y_BF16, DEC_GATE_CLAMP, DEC_GATE_SOFTCAP, DEC_GROUPED, DEC_HAS_SIGNS_IN,
    DEC_HAS_SIGNS_OUT, DEC_INNER_BF16, DEC_NO_MIX, DEC_OUT_BF16, DEC_PLAIN_RELU2,
    DEC_SIGNS_IN_BF16, DEC_SIGNS_OUT_BF16, DEC_UP_CLAMP, DEC_UP_SOFTCAP, DEC_UP_Y_BF16, DEC_W_BF16,
    DEC_X_BF16, DEC_X_ROUND_BF16, DecDown, DecFc1, DecKnobs, DecodeMoeTune, MoeChain,
    btab_chunk_words, decode_slots, match_signs_in,
};
use tessera_kernels::mean::Mean;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::sites::Coded;
use tessera_lower::{Compute, Draft, Extent, Read, T, Tree};

pub(crate) struct DecodeChain {
    pub(crate) chain: MoeChain,
    /// Mix weight and output BF16 flags. `None` is plain.
    pub(crate) mix: Option<(bool, bool)>,
    pub(crate) grouped: bool,
    pub(crate) max_slots: usize,
    pub(crate) sk_ways: Vec<usize>,
}

pub(crate) fn emit_decode_drafts(dc: DecodeChain, tune: &DecodeMoeTune<'_>) -> Vec<Draft> {
    let c = &dc.chain;
    let plain = dc.mix.is_none();
    let mut fc1_flags = if plain { DEC_PLAIN_RELU2 } else { 0 };
    if dc.grouped {
        fc1_flags |= DEC_GROUPED;
    }
    if c.x_bf16 {
        fc1_flags |= DEC_X_BF16;
    }
    if let Some((_, sg_bf16)) = c.signs_in {
        fc1_flags |= DEC_HAS_SIGNS_IN;
        if sg_bf16 {
            fc1_flags |= DEC_SIGNS_IN_BF16;
        }
        if c.gate.x_bf16 {
            fc1_flags |= DEC_X_ROUND_BF16;
        }
    }
    if !plain {
        if c.up.post == 3 {
            fc1_flags |= DEC_UP_SOFTCAP;
        } else if c.up.post == 6 {
            fc1_flags |= DEC_UP_CLAMP;
        }
        if c.gate.o_bf16 {
            fc1_flags |= DEC_UP_Y_BF16;
        }
        if c.gate.post == 4 {
            fc1_flags |= DEC_GATE_SOFTCAP;
        } else if c.gate.post == 7 {
            fc1_flags |= DEC_GATE_CLAMP;
        }
    }
    if c.down.x_bf16 {
        fc1_flags |= DEC_INNER_BF16;
    }

    let atomic = !plain && tune.atomic_mix() != 0;
    let mut down_flags = if atomic { 0 } else { DEC_NO_MIX };
    if dc.grouped {
        down_flags |= DEC_GROUPED;
    }
    if c.down.post == 1 {
        down_flags |= DEC_HAS_SIGNS_OUT;
        if c.down.o_bf16 {
            down_flags |= DEC_SIGNS_OUT_BF16;
        }
    }
    if c.down.y_bf16 {
        down_flags |= DEC_DOWN_Y_BF16;
        if !atomic {
            down_flags |= DEC_OUT_BF16;
        }
    }
    if let Some((true, _)) = dc.mix {
        down_flags |= DEC_W_BF16;
    }
    let form = |bf16: bool| if bf16 { BF16_FORM } else { F32_FORM };
    // Write rows once, then sum over k in order.
    let mix = dc.mix.filter(|_| !atomic).map(|(w_bf16, out_bf16)| Mean {
        outer: Extent::Fixed(c.rows),
        count: Extent::Fixed(c.k_top),
        count_b: 0,
        inner: c.out_dim,
        weighted: true,
        joined: false,
        x_form: form(c.down.y_bf16),
        w_form: form(w_bf16),
        out_form: form(out_bf16),
    });
    // BF16 pick rows fill half the f32 words.
    let out_len = match (atomic, mix.is_some() && c.down.y_bf16) {
        (true, _) => c.rows * c.out_dim,
        (false, true) => (c.total_rows * c.out_dim).div_ceil(2),
        (false, false) => c.total_rows * c.out_dim,
    };
    let cast_bf16 = atomic && matches!(dc.mix, Some((_, true)));

    let mut base_fc1_reads = vec![
        Read::Node(c.x_in),
        Read::Node(c.down_reads[2]),
        Read::Node(c.gate_reads[1]),
        Read::Node(c.gate_reads[3]),
        Read::Node(c.gate_reads[4]),
        Read::Node(c.up_reads[1]),
        Read::Node(c.up_reads[3]),
        Read::Node(c.up_reads[4]),
        Read::Node(c.down_reads[3]),
    ];
    if let Some((sg_t, _)) = c.signs_in {
        base_fc1_reads.push(Read::Node(sg_t));
    }
    let mut base_down_reads = vec![
        Read::Draft(0),
        Read::Node(c.down_reads[2]),
        Read::Node(c.down_reads[1]),
        Read::Node(c.down_reads[4]),
        Read::Node(c.w_t),
    ];
    if c.down.post == 1 {
        base_down_reads.push(Read::Node(c.down_reads[5]));
    }

    let knobs = DecKnobs::read(tune);
    let down_k = DecDown {
        rows: c.rows,
        total_rows: c.total_rows,
        out_dim: c.out_dim,
        ffn: c.down.k,
        count: c.down.count,
        k_top: c.k_top,
        first: c.down.first,
        sv_first: c.down.sv_first,
        max_slots: dc.max_slots,
        dk2: c.dk2,
        dbook: c.dbook,
        dual_ob: c.rows >= tune.dual_ob_min_rows(),
        flags: down_flags,
        down_form: c.down.form,
        knobs,
    };

    let chunks = c.gate.n / BLOCK;
    let btab_len = dc.max_slots * chunks * btab_chunk_words(dc.grouped);
    let mats = if plain { 1 } else { 2 };
    let mut drafts = Vec::with_capacity(4 * dc.sk_ways.len());
    for (way, &sk) in dc.sk_ways.iter().enumerate() {
        let mut local = 0usize;
        let ids_read = if dc.grouped {
            drafts.push(group_draft(&c.down, c.down_reads[2], DEC_BM).choice(way));
            local += 1;
            Read::Draft(0)
        } else {
            Read::Node(c.down_reads[2])
        };

        let fc1_idx = local;
        let mut fc1_reads = base_fc1_reads.clone();
        fc1_reads[1] = ids_read;
        let (g, u, d) = (c.gate, c.up, c.down);
        let fc1 = DecFc1 {
            rows: c.rows,
            total_rows: c.total_rows,
            hidden: g.k,
            ffn: g.n,
            count: d.count,
            repeat: g.repeat,
            first: d.first,
            scale_firsts: [g.su_first, g.sv_first, u.su_first, u.sv_first, d.su_first],
            max_slots: dc.max_slots,
            split_k: sk,
            gk2: c.gk2,
            gbook: c.gbook,
            uk2: c.uk2,
            ubook: c.ubook,
            flags: fc1_flags,
            up_cap: if plain { 0.0 } else { c.up.cap },
            gate_cap: if plain { 0.0 } else { c.gate.cap },
            gate_form: c.gate.form,
            up_form: c.up.form,
            knobs,
        };
        drafts.push(
            Draft::new(fc1, fc1_reads, btab_len)
                .scratch(mats * sk * c.total_rows * c.gate.n)
                .counters(dc.max_slots * chunks)
                .choice(way),
        );
        local += 1;

        let down_idx = local;
        let mut down_reads = base_down_reads.clone();
        down_reads[0] = Read::Draft(fc1_idx);
        down_reads[1] = ids_read;
        drafts.push(Draft::new(down_k, down_reads, out_len).choice(way));

        if let Some(mean) = mix {
            let rows = [down_idx, down_idx].map(Read::Draft);
            let reads = [rows[0], rows[1], Read::Node(c.w_t)];
            let mixed = Draft::new(mean, reads, c.rows * c.out_dim);
            drafts.push(mixed.choice(way));
        }
        if cast_bf16 {
            let cast = PtrCastBf16 { len: out_len };
            let draft = Draft::new(cast, [Read::Draft(down_idx)], out_len);
            drafts.push(draft.choice(way));
        }
    }
    drafts
}

fn pick_plain_split_k(hidden: usize, ffn: usize, max_slots: usize, knob_sk: usize) -> usize {
    let blk_per = hidden / BLOCK;
    if blk_per <= 1 {
        return 1;
    }
    if knob_sk > 0 {
        let k_per = blk_per.div_ceil(knob_sk.min(blk_per));
        return blk_per.div_ceil(k_per);
    }
    let base_ctas = (ffn / BLOCK) * max_slots;
    let target = if base_ctas <= 640 {
        8
    } else if base_ctas <= 1280 {
        4
    } else {
        2
    };
    let mut best = 1;
    for sk in [2usize, 4, 8] {
        if sk <= target && blk_per >= sk * 2 && blk_per.is_multiple_of(sk) {
            best = sk;
        }
    }
    best
}

/// Fuses non-gated decode rotated trellis `up(relu^2) -> down(+signs_out)`.
pub(crate) fn propose_plain_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (down, down_reads) = Coded::find_capped(tree, at, BLOCK)?;
    let (dk2, dbook) = parse_trellis(&down)?;
    if !down.turned || !matches!(down.post, 0 | 1) || down.repeat != 1 {
        return None;
    }
    let up_t = down_reads[0];
    if tree.root(up_t) {
        return None;
    }
    let (up, up_reads) = Coded::find_capped(tree, up_t, BLOCK)?;
    let (uk2, ubook) = parse_trellis(&up)?;
    if !up.turned
        || up.post != 5
        || up.repeat <= 1
        || !up.rows.is_multiple_of(up.repeat)
        || (up.rows, up.n, up.count, up.first, up_reads[2])
            != (down.rows, down.k, down.count, down.first, down_reads[2])
    {
        return None;
    }
    let total_rows = down.rows;
    let k_top = up.repeat;
    let rows = total_rows / k_top;
    let pre_min = prefill_min_rows(tree, rows, down.count);
    let tune = DecodeMoeTune::at(&tree.knobs, crate::plan_target(tree, rows));
    if rows == 0 || rows > tune.max_rows() || down.rows >= pre_min {
        return None;
    }
    if coded_compute(tree, at, down_reads.get(5).copied()) != Some(Compute::Bf16)
        || coded_compute(tree, up_t, None) != Some(Compute::Bf16)
    {
        return None;
    }

    let (x_in, x_bf16, signs_in) = match match_signs_in(tree, up_reads[0], up.k) {
        Some((src, src_bf16, vec, vec_bf16)) => (src, src_bf16, Some((vec, vec_bf16))),
        None => (up_reads[0], up.x_bf16, None),
    };
    let (grouped, max_slots) = decode_slots(&tune, rows, total_rows, down.count);
    let split_k = pick_plain_split_k(up.k, up.n, max_slots, tune.fc1_split_k());
    let chain = MoeChain {
        w_t: down_reads[4],
        rows,
        k_top,
        out_dim: down.n,
        total_rows,
        down,
        down_reads,
        dk2,
        dbook,
        gate: up,
        gate_reads: up_reads.clone(),
        gk2: uk2,
        gbook: ubook,
        up,
        up_reads,
        uk2,
        ubook,
        x_in,
        x_bf16,
        signs_in,
        pre_min,
    };
    let chain = DecodeChain {
        chain,
        mix: None,
        grouped,
        max_slots,
        sk_ways: vec![split_k],
    };
    Some(emit_decode_drafts(chain, &tune))
}
