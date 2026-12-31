//! Causal depthwise Conv1D lowering rule for AX8860P.

use crate::{MAX_SLOTS, Stream, WIDTH_STEP, shrink_fit, stream_draft};
use tessera_ax8860_axk::{Axk, IDS_AXK, LACKS, fp32_flag, pick_cores};
use tessera_graph::Op;
use tessera_lower::{Draft, Keeping, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("conv.axk"), &[("ids.axk", IDS_AXK)]);

tessera_lower::knob_table! {
    kernel "ax8860_conv" as ConvTune;
    tile_c = 2048, knob 16..=4096;
    row_tile = 256, knob 1..=1024;
    seg_slots = 4, knob 1..=1024;
    core_groups = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn compile_conv(
    tree: &Tree,
    params: &[(&'static str, usize)],
    tile_c: usize,
    row_tile: usize,
    seg_slots: usize,
) -> Option<&'static str> {
    shrink_fit(tile_c, seg_slots, |c, s| {
        let mut p = params.to_vec();
        p.extend([("tile_c", c), ("seg_slots", s)]);
        KERNEL
            .largest(tree, &p, "row_tile", row_tile)
            .map(|(text, _)| text)
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Conv(cfg)) = node.term else {
        return None;
    };
    if cfg.tree {
        return None;
    }
    let dilation = cfg.dilation as usize;
    let (&x, &w) = (node.args.first()?, node.args.get(1)?);
    let (xn, wn) = (tree.node(x), tree.node(w));
    let taps = *wn.shape.last()?;
    if taps < 2 || dilation == 0 {
        return None;
    }
    let dynamic = wn.shape.len() > 2;
    let (ragged, seqs, batch, width, state_idx, extra) = match cfg.state {
        Some(idx) => {
            let &[rows, c] = &xn.shape[..] else {
                return None;
            };
            let [slots, pos] = [*node.args.get(2)?, *node.args.get(3)?];
            if tree.node(slots).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
                return None;
            }
            let seqs = *tree.fixed_kept(idx)?.first()?;
            if seqs >= MAX_SLOTS {
                return None;
            }
            (true, seqs, rows, c, Some(idx), Some([slots, pos]))
        }
        None => {
            let &[s, ctx, c] = &xn.shape[..] else {
                return None;
            };
            (false, s, ctx, c, None, None)
        }
    };
    if width == 0 || seqs == 0 || batch == 0 {
        return None;
    }
    let (fx, fw, fo) = (
        fp32_flag(xn.form)?,
        fp32_flag(wn.form)?,
        fp32_flag(node.form)?,
    );
    let tune = ConvTune::at(&tree.knobs, plan_target(tree, batch));
    let groups = width.div_ceil(WIDTH_STEP);
    let cores = pick_cores(groups, tune.core_groups(), tune.max_cores());
    let keeping = state_idx.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let tile_c = tune.tile_c().min(width.next_multiple_of(WIDTH_STEP));
    let row_tile = tune.row_tile().min(batch);
    let seg_slots = if ragged {
        tune.seg_slots().min(seqs)
    } else {
        1
    };

    let base = [
        ("n_cores", cores),
        ("ragged", usize::from(ragged)),
        ("slots", seqs),
        ("batch", batch),
        ("width", width),
        ("taps", taps),
        ("dilation", dilation),
        ("dynamic", usize::from(dynamic)),
        ("fp32_x", fx),
        ("fp32_w", fw),
        ("fp32_out", fo),
        ("copy_state", copy_state),
    ];
    let text = compile_conv(tree, &base, tile_c, row_tile, seg_slots)?;
    let commit_text = if keeping == Some(Keeping::Peeks) {
        let mut commit_p = base;
        commit_p[11].1 = 0;
        Some(compile_conv(tree, &commit_p, tile_c, row_tile, seg_slots)?)
    } else {
        None
    };

    let total = if ragged { batch } else { seqs * batch } * width;
    let hist = (taps - 1) * dilation;
    Some(stream_draft(
        tree,
        Stream {
            name: "ax8860_conv",
            text,
            commit_text,
            keeping,
            sizes: vec![seqs, batch, width, taps, dilation],
            work: total * taps * 2,
            inputs: vec![x, w],
            streamed: vec![xn.form.bytes(total), wn.form.bytes(tree.elements(w))],
            state: state_idx.zip(extra),
            state_elems: seqs * hist * width,
            trip_float: 2 * taps * 8,
            lane_work: total * taps,
            cores,
            out: node.form,
            out_len: total,
        },
    ))
}

tessera_lower::rule!("ax8860_conv", propose, lacks = LACKS);
