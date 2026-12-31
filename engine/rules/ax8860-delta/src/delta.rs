//! Gated DeltaNet lowering rule for AX8860P.

use crate::{BEAT_BYTES, MAX_SLOTS, WIDTH_STEP, kept_kernel};
use tessera_ax8860_axk::{AxKernel, Axk, Const, IDS_AXK, LACKS, fp32_flag, pick_cores};
use tessera_graph::Op;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Term, Tree, plan_target};
use tessera_sites::Delta;

static KERNEL: Axk = Axk::including(include_str!("delta.axk"), &[("ids.axk", IDS_AXK)]);

tessera_lower::knob_table! {
    kernel "ax8860_delta" as DeltaTune;
    tile_dv = 128, knob 16..=1024;
    row_tile = 16, knob 1..=1024;
    seg_heads = 4, knob 1..=1024;
    chunk_t = 64, knob 16..=64;
    core_heads = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn compile_wy(
    tree: &Tree,
    params: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    batch: usize,
    max_chunk: usize,
) -> Option<&'static str> {
    for c in [64usize, 32, 16] {
        if c <= max_chunk && batch.is_multiple_of(c) {
            let mut p = params.to_vec();
            p.extend([
                ("wy", 1),
                ("tile_dv", 128),
                ("seg_heads", 1),
                ("chunk_t", c),
            ]);
            if let Some((text, _)) = KERNEL.largest_with(tree, &p, consts, "row_tile", 1) {
                return Some(text);
            }
        }
    }
    None
}

fn compile_delta(
    tree: &Tree,
    params: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    tile_dv: usize,
    row_tile: usize,
    seg_heads: usize,
) -> Option<&'static str> {
    let mut dv = tile_dv.next_multiple_of(WIDTH_STEP);
    while dv >= WIDTH_STEP {
        let mut sh = seg_heads.max(1);
        loop {
            let mut p = params.to_vec();
            p.extend([
                ("wy", 0),
                ("tile_dv", dv),
                ("seg_heads", sh),
                ("chunk_t", 16),
            ]);
            if let Some((text, _)) = KERNEL.largest_with(tree, &p, consts, "row_tile", row_tile) {
                return Some(text);
            }
            if sh == 1 {
                break;
            }
            sh /= 2;
        }
        dv = (dv / 2 / WIDTH_STEP) * WIDTH_STEP;
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Delta(cfg)) = &node.term else {
        return None;
    };
    if cfg.tree {
        return None;
    }
    let site: Delta = tree.site(at)?;
    let batch = site.rows.most();
    if site.seqs == 0
        || batch == 0
        || site.heads == 0
        || site.kv_heads == 0
        || site.key_width == 0
        || site.width == 0
        || site.householder == 0
        || !site.heads.is_multiple_of(site.kv_heads)
        || !site.scale.is_finite()
    {
        return None;
    }
    let [q, k, v, g, b] = site.reads;
    let forms = [q, k, v, g, b].map(|t| tree.node(t).form);
    let flags = [
        fp32_flag(forms[0])?,
        fp32_flag(forms[1])?,
        fp32_flag(forms[2])?,
        fp32_flag(forms[3])?,
        fp32_flag(forms[4])?,
        fp32_flag(node.form)?,
    ];
    if let Some((_, [sl, pos])) = site.state
        && (site.seqs >= MAX_SLOTS
            || tree.node(sl).form.name() != "u32"
            || tree.node(pos).form.name() != "u32")
    {
        return None;
    }
    let tune = DeltaTune::at(&tree.knobs, plan_target(tree, batch));
    let ragged = site.state.is_some();
    let keeping = site.state.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let cores = pick_cores(site.heads, tune.core_heads(), tune.max_cores());
    let consts = [("scale", Const::Value(site.scale))];
    let base = [
        ("n_cores", cores),
        ("ragged", usize::from(ragged)),
        ("slots", site.seqs),
        ("batch", batch),
        ("heads", site.heads),
        ("kv_heads", site.kv_heads),
        ("dk", site.key_width),
        ("dv", site.width),
        ("hh", site.householder),
        ("vec_decay", usize::from(site.vector_decay)),
        ("fp32_q", flags[0]),
        ("fp32_k", flags[1]),
        ("fp32_v", flags[2]),
        ("fp32_g", flags[3]),
        ("fp32_b", flags[4]),
        ("fp32_out", flags[5]),
        ("copy_state", copy_state),
    ];

    let wy_ok = !ragged
        && !site.vector_decay
        && site.householder == 1
        && site.key_width == 128
        && site.width == 128
        && batch >= 16;
    let tile_dv = tune.tile_dv().min(site.width.next_multiple_of(WIDTH_STEP));
    let row_tile = tune.row_tile().min(batch);
    let h_own = site.heads.div_ceil(cores);
    let seg_heads = tune.seg_heads().min(h_own).max(1);

    let text = if wy_ok {
        compile_wy(tree, &base, &consts, batch, tune.chunk_t())
            .or_else(|| compile_delta(tree, &base, &consts, tile_dv, row_tile, seg_heads))?
    } else {
        compile_delta(tree, &base, &consts, tile_dv, row_tile, seg_heads)?
    };
    let commit_text = if keeping == Some(Keeping::Peeks) {
        let mut commit_p = base;
        commit_p[16].1 = 0;
        Some(compile_delta(
            tree, &commit_p, &consts, tile_dv, row_tile, seg_heads,
        )?)
    } else {
        None
    };

    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    let mut read_forms = forms.to_vec();
    if let Some((idx, [sl, pos])) = site.state {
        reads.extend([Read::Node(sl), Read::Node(pos), Read::Kept(idx)]);
        read_forms.extend([tree.node(sl).form, tree.node(pos).form, F32_FORM]);
    }
    let out_len = site.out();
    let rows_total = if ragged { batch } else { site.seqs * batch };
    let state_bytes = if ragged {
        F32_FORM.bytes(site.seqs * site.heads * site.key_width * site.width)
    } else {
        0
    };
    let work = rows_total * site.heads * site.key_width * site.width * (2 + 4 * site.householder);
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            forms[0].bytes(tree.elements(q)) as f64,
            forms[1].bytes(tree.elements(k)) as f64,
            forms[2].bytes(tree.elements(v)) as f64,
            state_bytes as f64,
        ],
        trip: Ops {
            float: (6 * site.householder * 8) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: work.div_ceil(8 * cores) as f64,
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
    let base = AxKernel {
        name: "ax8860_delta",
        text,
        sizes: vec![site.seqs, batch, site.heads, site.key_width, site.width],
        work,
        reads: read_forms,
        writes,
        load,
    };
    let kernel = kept_kernel(base, keeping, commit_text);
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_delta", propose, lacks = LACKS);
