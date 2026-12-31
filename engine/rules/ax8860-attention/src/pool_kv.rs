//! Softmax-gated KV pooling lowering rule for the NPU.

use crate::{ATTEND_INCLUDES, BEAT_BYTES};
use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, fp32_flag, pick_cores};
use tessera_graph::Op;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("pool_kv.axk"), ATTEND_INCLUDES);
/// Minimum vector width alignment in elements.
const DIM_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_pool_kv" as PoolTune;
    // Rows of one pass.
    row_tile = 64, knob 1..=u32::MAX as u64;
    // Minimum work units to split across cores.
    core_rows = 4, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::PoolKv(cfg)) = &node.term else {
        return None;
    };
    let ratio = cfg.ratio as usize;
    if ratio < 2 || !cfg.eps.is_finite() {
        return None;
    }
    let (&kv, &gate, &norm) = (node.args.first()?, node.args.get(1)?, node.args.get(2)?);
    let (kvn, gn, nn) = (tree.node(kv), tree.node(gate), tree.node(norm));
    if gn.shape != kvn.shape {
        return None;
    }
    let (fv, fnm, fo) = (
        fp32_flag(kvn.form)?,
        fp32_flag(nn.form)?,
        fp32_flag(node.form)?,
    );
    if fp32_flag(gn.form)? != fv {
        return None;
    }
    let (ragged, seqs, batch, dim, state_idx, extra) = match cfg.state {
        Some(idx) => {
            let &[rows, d] = &kvn.shape[..] else {
                return None;
            };
            let [sl, pos] = [*node.args.get(3)?, *node.args.get(4)?];
            if tree.node(sl).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
                return None;
            }
            let seqs = *tree.fixed_kept(idx)?.first()?;
            (true, seqs, rows, d, Some(idx), Some([sl, pos]))
        }
        None => {
            let &[s, ctx, d] = &kvn.shape[..] else {
                return None;
            };
            (false, s, ctx, d, None, None)
        }
    };
    if seqs == 0 || batch == 0 || dim == 0 || !dim.is_multiple_of(DIM_STEP) || nn.shape != [dim] {
        return None;
    }
    let tune = PoolTune::at(&tree.knobs, plan_target(tree, batch));
    let work_units = if ragged {
        batch
    } else {
        seqs * (batch / ratio)
    };
    let mut cores = pick_cores(work_units, tune.core_rows(), tune.max_cores());
    let keeping = state_idx.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let consts = [
        ("inv_dim", Const::Value(1.0 / dim as f32)),
        ("eps_val", Const::Value(cfg.eps)),
    ];
    let max_tile = tune.row_tile().min(batch);
    let make_base = |nc: usize, cs: usize| {
        [
            ("n_cores", nc),
            ("ragged", usize::from(ragged)),
            ("slots", seqs),
            ("batch", batch),
            ("dim", dim),
            ("ratio", ratio),
            ("fp32_val", fv),
            ("fp32_norm", fnm),
            ("fp32_out", fo),
            ("copy_state", cs),
        ]
    };
    let (text, tile_used) = if let Some(hit) = KERNEL.largest_with(
        tree,
        &make_base(cores, copy_state),
        &consts,
        "row_tile",
        max_tile,
    ) {
        hit
    } else if cores > 1 {
        cores = 1;
        KERNEL.largest_with(
            tree,
            &make_base(1, copy_state),
            &consts,
            "row_tile",
            max_tile,
        )?
    } else {
        return None;
    };
    let commit_text = if keeping == Some(Keeping::Peeks) {
        Some(
            KERNEL
                .largest_with(tree, &make_base(cores, 0), &consts, "row_tile", tile_used)?
                .0,
        )
    } else {
        None
    };

    let mut reads = vec![Read::Node(kv), Read::Node(gate), Read::Node(norm)];
    let mut read_forms = vec![kvn.form, gn.form, nn.form];
    if let (Some([sl, pos]), Some(idx)) = (extra, state_idx) {
        reads.extend([Read::Node(sl), Read::Node(pos), Read::Kept(idx)]);
        read_forms.extend([tree.node(sl).form, tree.node(pos).form, F32_FORM]);
    }
    let out_len = if ragged { batch } else { seqs * batch } * dim;
    let state_bytes = if ragged {
        F32_FORM.bytes(seqs * 2 * ratio * dim)
    } else {
        0
    };
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            kvn.form.bytes(out_len) as f64,
            gn.form.bytes(out_len) as f64,
            state_bytes as f64,
        ],
        trip: Ops {
            float: (ratio * 16) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (out_len * ratio).div_ceil(8 * cores) as f64,
        group: 1,
        threads: cores,
        written: (node.form.bytes(out_len) + state_bytes) as f64,
        ..Load::default()
    };
    let writes = if ragged {
        vec![node.form, F32_FORM]
    } else {
        vec![node.form]
    };
    let kernel = KeptKernel {
        base: AxKernel {
            name: "ax8860_pool_kv",
            text,
            sizes: vec![seqs, batch, dim, ratio, cores],
            work: out_len * ratio * 6,
            reads: read_forms,
            writes,
            load,
        },
        kept_out: keeping.map_or(KeptOut::None, KeptOut::Single),
        skip_tail: 0,
        commit_text,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_pool_kv", propose, lacks = LACKS);
