//! Compressed KV cache append (`Op::CacheComp`) rule for the NPU.

use crate::{ATTEND_INCLUDES, BEAT_BYTES};
use tessera_ax8860_axk::{AxKernel, Axk, KeptKernel, KeptOut, LACKS, fp32_flag};
use tessera_graph::Op;
use tessera_lower::form::{kv_read, plain};
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("cache_comp.axk"), ATTEND_INCLUDES);

tessera_lower::knob_table! {
    kernel "ax8860_cache_comp" as CacheCompTune;
    // Rows of one pass.
    row_tile = 32, knob 1..=u32::MAX as u64;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::CacheComp(cfg)) = &node.term else {
        return None;
    };
    let [src, slots, pos] = node.args[..] else {
        return None;
    };
    if tree.node(slots).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
        return None;
    }
    let src_n = tree.node(src);
    let &[batch, dim] = &src_n.shape[..] else {
        return None;
    };
    let ratio = cfg.ratio as usize;
    if batch == 0 || dim == 0 || ratio == 0 || !dim.is_multiple_of(ratio) {
        return None;
    }
    let (_, layout, context) = tree.kept_layout(cfg.kept)?;
    if layout.name() != "dense" || context == 0 || !context.is_multiple_of(ratio) {
        return None;
    }
    let seqs = *tree.fixed_kept(cfg.kept)?.first()?;
    if seqs == 0 {
        return None;
    }
    let src_form = plain(src_n.form);
    let kept_form = kv_read(tree.kept_row_form(cfg.kept));
    let (fs, fk, ft) = (
        fp32_flag(src_form)?,
        fp32_flag(kept_form)?,
        fp32_flag(node.form)?,
    );
    if !src_form.bytes(dim).is_multiple_of(BEAT_BYTES)
        || !kept_form.bytes(dim).is_multiple_of(BEAT_BYTES)
    {
        return None;
    }
    let tune = CacheCompTune::at(&tree.knobs, plan_target(tree, batch));
    let params = [
        ("slots", seqs),
        ("context", context),
        ("batch", batch),
        ("dim", dim),
        ("ratio", ratio),
        ("fp32_src", fs),
        ("fp32_kept", fk),
        ("fp32_tok", ft),
    ];
    let (text, _) = KERNEL.largest(tree, &params, "row_tile", tune.row_tile().min(batch))?;
    let elems = batch * dim;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![src_form.bytes(elems) as f64 / ratio as f64],
        trip: Ops {
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: kept_form.bytes(elems).div_ceil(BEAT_BYTES * ratio) as f64,
        group: 1,
        threads: 1,
        written: kept_form.bytes(elems) as f64 / ratio as f64,
        ..Load::default()
    };
    let kernel = KeptKernel {
        base: AxKernel {
            name: "ax8860_cache_comp",
            text,
            sizes: vec![seqs, batch, dim, ratio],
            work: elems,
            reads: vec![
                src_form,
                tree.node(slots).form,
                tree.node(pos).form,
                kept_form,
            ],
            writes: vec![node.form, kept_form],
            load,
        },
        kept_out: KeptOut::Single(Keeping::Stores),
        skip_tail: 0,
        commit_text: None,
    };
    let reads = [
        Read::Node(src),
        Read::Node(slots),
        Read::Node(pos),
        Read::Kept(cfg.kept),
    ];
    Some(vec![Draft::new(kernel, reads, 1)])
}

tessera_lower::rule!("ax8860_cache_comp", propose, lacks = LACKS);
