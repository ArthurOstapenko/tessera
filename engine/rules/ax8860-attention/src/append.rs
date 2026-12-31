//! Writes rows into kept rows by slot and position.

use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_graph::Op;
use tessera_lower::{Draft, Load, Ops, T, Term, Tree};

static KERNEL: Axk = Axk::including(
    include_str!("append.axk"),
    &[("ids.axk", tessera_ax8860_axk::IDS_AXK)],
);
/// Bytes of one OCM beat.
const BEAT_BYTES: usize = 32;

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, layout, context) = tree.kept_layout(index)?;
    // The kernel calculates the row from the slot and position.
    if layout.name() != "dense" {
        return None;
    }
    let &[x, slots, positions] = &node.args[..] else {
        return None;
    };
    let (x_form, form) = (tree.node(x).form, node.form);
    let width: usize = node.shape[2..].iter().product();
    if width == 0 || !form.bytes(width).is_multiple_of(BEAT_BYTES) {
        return None;
    }
    let ids = [slots, positions].map(|t| tree.node(t).form);
    if ids.iter().any(|f| f.name() != "u32") {
        return None;
    }
    let len = tree.elements(x);
    let batch = len / width;
    let params = [
        ("batch", batch),
        ("width", width),
        ("slots", node.shape[0]),
        ("context", context),
        ("fp32_rows", usize::from(!is_bf16(x_form)?)),
        ("fp32_kept", usize::from(!is_bf16(form)?)),
    ];
    let (text, _) = KERNEL.largest(tree, &params, "rows", batch)?;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![x_form.bytes(len) as f64, (8 * batch) as f64],
        trip: Ops {
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: form.bytes(len).div_ceil(BEAT_BYTES) as f64,
        group: 1,
        threads: 1,
        written: form.bytes(len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name: "ax8860_append",
        text,
        sizes: vec![batch, width],
        work: len,
        reads: vec![x_form, ids[0], ids[1]],
        writes: vec![form],
        load,
    };
    Some(vec![Draft::new(kernel, [x, slots, positions], len)])
}

tessera_lower::rule!("ax8860_append", propose, lacks = LACKS);
