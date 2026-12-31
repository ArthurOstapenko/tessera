//! Attention in key blocks over kept rows or whole sequences.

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
/// Limit for exact 24-bit ID decoding.
const MAX_ID: usize = 1 << 23;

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

tessera_lower::knob_table! {
    kernel "ax8860_forward_attention" as ForwardAttentionTune;
    // Products of one segment, if OCM has space.
    products = 16, knob 1..=1024;
    // Lines with the cost of one segment.
    pass_lines = 80, knob 0..=65536;
    // Most rows of one pass.
    max_rows = u32::MAX as usize, knob 1..=u32::MAX as u64;
}

/// Knobs for one launch.
struct Knobs {
    products: usize,
    pass_lines: usize,
    max_rows: usize,
    by_row: bool,
}

/// Where each query row gets its slot and position.
#[derive(Clone, Copy)]
enum Places {
    /// Two inputs.
    Listed([T; 2]),
    /// Whole sequences. Row `r` sees keys to `first + step * r`.
    Whole { first: usize, step: usize },
}

fn kept(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
    let tune = AttentionTune::at(&tree.knobs, plan_target(tree, a.queries));
    let by_row = a.seqs > 1 && a.queries >= 4 && a.queries <= tune.slot_rows() * a.seqs;
    let knobs = Knobs {
        products: tune.products(),
        pass_lines: tune.pass_lines(),
        max_rows: tune.max_rows(),
        by_row,
    };
    propose(tree, at, &site, Places::Listed(rows), &knobs)
}

fn whole(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: Attend = tree.site(at)?;
    let a = &site.sizes;
    if site.rows.is_some() || site.packed.is_some() || a.keys.runtime() {
        return None;
    }
    let keys = a.keys.most();
    if a.seqs == 0 || a.queries == 0 || a.seqs > MAX_ID || keys > MAX_ID {
        return None;
    }
    // Causal ends align. Other rows see each key.
    let places = match a.mask {
        Mask::Causal => Places::Whole {
            first: keys.checked_sub(a.queries)?,
            step: 1,
        },
        Mask::Bidirectional => Places::Whole {
            first: keys.checked_sub(1)?,
            step: 0,
        },
        _ => return None,
    };
    let tune = ForwardAttentionTune::at(&tree.knobs, plan_target(tree, a.queries));
    let knobs = Knobs {
        products: tune.products(),
        pass_lines: tune.pass_lines(),
        max_rows: tune.max_rows(),
        by_row: false,
    };
    propose(tree, at, &site, places, &knobs)
}

/// Slot and position words for each pass of `rows`.
fn places(batch: usize, queries: usize, [first, step]: [usize; 2], rows: usize) -> Vec<i32> {
    let block = rows.div_ceil(8) * 8;
    let mut words = Vec::with_capacity(2 * block * batch.div_ceil(rows));
    for from in (0..batch).step_by(rows) {
        let count = rows.min(batch - from);
        let all = count.div_ceil(8) * 8;
        // Padding rows repeat the first row of the pass.
        let row = |i: usize| if i < count { from + i } else { from };
        let start = words.len();
        for i in 0..all {
            words.push((row(i) / queries) as i32);
        }
        for i in 0..all {
            words.push((first + step * (row(i) % queries)) as i32);
        }
        words.resize(start + 2 * block, 0);
    }
    words
}

fn propose(
    tree: &Tree,
    at: T,
    site: &Attend,
    places_at: Places,
    knobs: &Knobs,
) -> Option<Vec<Draft>> {
    let a = &site.sizes;
    let keys = a.keys.most().min(a.context);
    let (name, listed, batch, slots_read) = match places_at {
        Places::Listed(_) => ("ax8860_attention", 1, a.queries, a.segments),
        Places::Whole { .. } => ("ax8860_forward_attention", 0, a.seqs * a.queries, a.seqs),
    };
    if !site.scale.is_finite() || batch == 0 || a.heads == 0 || a.kv_heads == 0 || keys == 0 {
        return None;
    }
    let mut from = vec![site.q, site.k, site.v];
    if let Places::Listed(rows) = places_at {
        from.extend(rows);
    }
    let reads: Vec<_> = from.iter().map(|&t| tree.node(t).form).collect();
    let form = tree.node(at).form;
    let fp32 = |form| is_bf16(form).map(|short| usize::from(!short));
    let by_row = knobs.by_row;
    let cores = if by_row || a.heads >= 4 { 4 } else { 1 };
    let params = [
        ("n_cores", cores),
        ("by_row", usize::from(by_row)),
        ("batch", batch),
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
        ("listed", listed),
    ];
    let products = keys.div_ceil(PRODUCT_KEYS).min(knobs.products);
    let own_rows = if by_row { batch.div_ceil(cores) } else { batch };
    // More rows share reads, but leave less OCM.
    let heads = if by_row { a.heads } else { a.heads / cores };
    let mut best: Option<(f64, &'static str)> = None;
    let mut rows = own_rows.min(knobs.max_rows);
    while rows > 0 {
        let pass = knobs.pass_lines as f64 / (rows * heads) as f64;
        if best.is_some_and(|(cost, _)| cost <= pass) {
            break;
        }
        let mut consts = vec![("scale", Const::Value(site.scale))];
        if let Places::Whole { first, step } = places_at {
            let words = places(batch, a.queries, [first, step], rows);
            consts.push(("places", Const::Words(words)));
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
    let kept = slots_read * keys * a.kv_heads * a.width;
    let len = batch * a.heads * a.width;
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
        name,
        text,
        sizes: a.sizes(),
        work: len * keys,
        reads,
        writes: vec![form],
        load,
    };
    Some(vec![Draft::new(kernel, from, len)])
}

tessera_lower::rule!("ax8860_attention", kept, lacks = LACKS);
tessera_lower::rule!("ax8860_forward_attention", whole, lacks = LACKS);
