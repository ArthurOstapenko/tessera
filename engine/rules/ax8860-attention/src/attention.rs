//! Attention of ragged rows over kept rows, in key blocks.

use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::Mask;
use tessera_lower::{Draft, Load, Ops, T, Tree, plan_target};
use tessera_sites::Attend;

static KERNEL: Axk = Axk::including(
    include_str!("attention.axk"),
    &[("ids.axk", tessera_ax8860_axk::IDS_AXK)],
);
/// Keys of one product.
const PRODUCT_KEYS: usize = 128;
/// Bytes of one OCM beat.
const BEAT_BYTES: usize = 32;

tessera_lower::knob_table! {
    kernel "ax8860_attention" as AttentionTune;
    // Products of one segment, if OCM has space.
    products = 16, knob 1..=1024;
    // Cores split the rows up to this many per slot.
    slot_rows = 1, knob 0..=1024;
    // Lines with the cost of one segment.
    pass_lines = 80, knob 0..=65536;
    // Most rows of one pass.
    max_rows = u32::MAX as usize, knob 1..=u32::MAX as u64;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: Attend = tree.site(at)?;
    let rows = site.rows?;
    let a = &site.sizes;
    // The kernel calculates the row from the slot and position.
    if a.mask != Mask::Causal || a.kept.name() != "dense" {
        return None;
    }
    if rows.iter().any(|&t| tree.node(t).form.name() != "u32") {
        return None;
    }
    let from = [site.q, site.k, site.v, rows[0], rows[1]];
    let reads = from.map(|t| tree.node(t).form);
    let form = tree.node(at).form;
    let fp32 = |form| is_bf16(form).map(|short| usize::from(!short));
    let keys = a.keys.most().min(a.context);
    let tune = AttentionTune::at(&tree.knobs, plan_target(tree, a.queries));
    let by_row = a.seqs > 1 && a.queries >= 4 && a.queries <= tune.slot_rows() * a.seqs;
    let cores = if by_row || a.heads >= 4 { 4 } else { 1 };
    let params = [
        ("n_cores", cores),
        ("by_row", usize::from(by_row)),
        ("batch", a.queries),
        ("heads", a.heads),
        ("kv_heads", a.kv_heads),
        ("width", a.width),
        ("slots", a.seqs),
        ("context", a.context),
        ("keys", keys),
        ("fp32_queries", fp32(reads[0])?),
        ("fp32_keys", fp32(reads[1])?),
        ("fp32_values", fp32(reads[2])?),
        ("fp32_results", fp32(form)?),
    ];
    let consts = [("scale", Const::Value(site.scale))];
    let products = keys.div_ceil(PRODUCT_KEYS).min(tune.products());
    let own_rows = if by_row {
        a.queries.div_ceil(cores)
    } else {
        a.queries
    };
    // More rows share reads, but leave less OCM.
    let heads = if by_row { a.heads } else { a.heads / cores };
    let mut best: Option<(f64, &'static str)> = None;
    let mut rows = own_rows.min(tune.max_rows());
    while rows > 0 {
        let pass = tune.pass_lines() as f64 / (rows * heads) as f64;
        if best.is_some_and(|(cost, _)| cost <= pass) {
            break;
        }
        let mut params = params.to_vec();
        params.push(("rows", rows));
        if let Some((text, fit)) = KERNEL.largest_with(tree, &params, &consts, "products", products)
        {
            let cost = pass + 1.0 / fit as f64;
            if best.is_none_or(|(least, _)| cost < least) {
                best = Some((cost, text));
            }
            // Fewer rows cannot give larger segments.
            if fit == products {
                break;
            }
        }
        rows /= 2;
    }
    let (_, text) = best?;
    let kept = a.segments * keys * a.kv_heads * a.width;
    let len = site.out();
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            reads[0].bytes(len) as f64,
            reads[1].bytes(kept) as f64,
            reads[2].bytes(kept) as f64,
        ],
        trip: Ops {
            float: (4 * PRODUCT_KEYS) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (len * keys).div_ceil(PRODUCT_KEYS * cores) as f64,
        group: 1,
        threads: cores,
        written: form.bytes(len) as f64,
        ..Load::default()
    };
    let kernel = AxKernel {
        name: "ax8860_attention",
        text,
        sizes: a.sizes(),
        work: len * keys,
        reads: reads.to_vec(),
        writes: vec![form],
        load,
    };
    Some(vec![Draft::new(kernel, from, len)])
}

tessera_lower::rule!("ax8860_attention", propose, lacks = LACKS);
