//! Axis reduction rules (`Mix`, `Mean`, `Max`) for AX8860P.

use crate::pick_cores;
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::Op;
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("reduce.axk"));
/// Bytes of one OCM beat.
const BEAT_BYTES: usize = 32;
/// Inner tile alignment in elements.
const INNER_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_reduce" as ReduceTune;
    // Outer rows per segment on one core.
    tile_o = 16, knob 1..=1024;
    // Inner elements per segment.
    tile_i = 2048, knob 16..=65536;
    // Outer rows needed to split across 4 cores.
    core_rows = 4, knob 1..=1024;
    // Maximum Neutron cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let (axis, mode, name, w_opt) = match node.term {
        Term::Op(Op::Mix(ax)) => (ax as usize, 0usize, "ax8860_mix", Some(*node.args.get(1)?)),
        Term::Op(Op::Mean(ax)) => (ax as usize, 1usize, "ax8860_mean", None),
        Term::Op(Op::Max(ax)) => (ax as usize, 2usize, "ax8860_max", None),
        _ => return None,
    };
    let x = node.args[0];
    let xn = tree.node(x);
    if axis >= xn.shape.len() {
        return None;
    }
    let outer: usize = xn.shape[..axis].iter().product();
    let count = xn.shape[axis];
    let inner: usize = xn.shape[axis + 1..].iter().product();
    if outer == 0 || count == 0 || inner == 0 {
        return None;
    }
    let fp32 = |form| is_bf16(form).map(|short| usize::from(!short));
    let (fx, fo) = (fp32(xn.form)?, fp32(node.form)?);
    let fw = match w_opt {
        Some(w) => {
            let wn = tree.node(w);
            if wn.shape.len() != axis + 1 || wn.shape != xn.shape[..=axis] {
                return None;
            }
            fp32(wn.form)?
        }
        None => 1,
    };
    let inv = 1.0f32 / count as f32;
    if !inv.is_finite() {
        return None;
    }
    let tune = ReduceTune::at(&tree.knobs, plan_target(tree, outer));
    let cores = pick_cores(outer, tune.core_rows(), tune.max_cores());
    let base = [
        ("n_cores", cores),
        ("outer", outer),
        ("count", count),
        ("inner", inner),
        ("mode", mode),
        ("fp32_x", fx),
        ("fp32_w", fw),
        ("fp32_out", fo),
    ];
    let consts = [("inv_count", Const::Value(inv))];
    let max_o = tune.tile_o().min(outer.div_ceil(cores)).max(1);
    let mut tile_i = tune.tile_i().min(inner.next_multiple_of(INNER_STEP));
    let text = loop {
        let mut params = base.to_vec();
        params.push(("tile_i", tile_i));
        if let Some((text, _)) = KERNEL.largest_with(tree, &params, &consts, "tile_o", max_o) {
            break text;
        }
        if tile_i <= INNER_STEP {
            return None;
        }
        tile_i = (tile_i / 2).next_multiple_of(INNER_STEP);
    };

    let mut reads = vec![x];
    let mut read_forms = vec![xn.form];
    let mut read_bytes = vec![xn.form.bytes(outer * count * inner) as f64];
    if let Some(w) = w_opt {
        let wf = tree.node(w).form;
        reads.push(w);
        read_forms.push(wf);
        read_bytes.push(wf.bytes(outer * count) as f64);
    }
    let out_len = outer * inner;
    let work = out_len * count * if mode == 0 { 2 } else { 1 };
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: read_bytes,
        trip: Ops {
            float: if mode == 0 { 16.0 } else { 8.0 },
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (out_len * count).div_ceil(8 * cores) as f64,
        group: 1,
        threads: cores,
        written: node.form.bytes(out_len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name,
        text,
        sizes: vec![outer, count, inner, mode],
        work,
        reads: read_forms,
        writes: vec![node.form],
        load,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_reduce", propose, lacks = LACKS);
