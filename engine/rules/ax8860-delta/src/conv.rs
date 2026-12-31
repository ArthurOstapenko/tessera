//! Causal depthwise Conv1D lowering rule for AX8860P.

use crate::{BEAT_BYTES, MAX_SLOTS, WIDTH_STEP, kept_kernel};
use tessera_ax8860_axk::{AxKernel, Axk, IDS_AXK, LACKS, fp32_flag, pick_cores};
use tessera_graph::Op;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Term, Tree, plan_target};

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
    let mut c = tile_c.next_multiple_of(WIDTH_STEP);
    while c >= WIDTH_STEP {
        let mut s = seg_slots.max(1);
        loop {
            let mut p = params.to_vec();
            p.extend([("tile_c", c), ("seg_slots", s)]);
            if let Some((text, _)) = KERNEL.largest(tree, &p, "row_tile", row_tile) {
                return Some(text);
            }
            if s == 1 {
                break;
            }
            s /= 2;
        }
        c = (c / 2 / WIDTH_STEP) * WIDTH_STEP;
    }
    None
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

    let mut reads = vec![Read::Node(x), Read::Node(w)];
    let mut read_forms = vec![xn.form, wn.form];
    if let (Some([sl, pos]), Some(idx)) = (extra, state_idx) {
        reads.extend([Read::Node(sl), Read::Node(pos), Read::Kept(idx)]);
        read_forms.extend([tree.node(sl).form, tree.node(pos).form, F32_FORM]);
    }
    let total = if ragged { batch } else { seqs * batch } * width;
    let hist = (taps - 1) * dilation;
    let state_bytes = if ragged {
        F32_FORM.bytes(seqs * hist * width)
    } else {
        0
    };
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            xn.form.bytes(total) as f64,
            wn.form.bytes(tree.elements(w)) as f64,
            state_bytes as f64,
        ],
        trip: Ops {
            float: (2 * taps * 8) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (total * taps).div_ceil(8 * cores) as f64,
        group: 1,
        threads: cores,
        written: (node.form.bytes(total) + state_bytes) as f64,
        ..Load::default()
    };
    let writes = if ragged {
        vec![node.form, F32_FORM]
    } else {
        vec![node.form]
    };
    let base = AxKernel {
        name: "ax8860_conv",
        text,
        sizes: vec![seqs, batch, width, taps, dilation],
        work: total * taps * 2,
        reads: read_forms,
        writes,
        load,
    };
    let kernel = kept_kernel(base, keeping, commit_text);
    Some(vec![Draft::new(kernel, reads, total)])
}

tessera_lower::rule!("ax8860_conv", propose, lacks = LACKS);
