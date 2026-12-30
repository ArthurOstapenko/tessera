//! Peak bytes a drafter needs, probed over row buckets.

use tessera_run::Run;
use tessera_run::sizer::{kept_grow_overlap, plan_parts};

/// Peak bytes a drafter needs across solo and batched launches.
pub(crate) fn probe_draft_peak(
    runner: &dyn Run,
    graph: &tessera_graph::Graph,
    wants: tessera_lower::Wants,
    device: &tessera_lower::Device,
    (slots, context, block, max_prefill): (usize, usize, usize, Option<usize>),
) -> u64 {
    use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
    let pending = runner.held().pending_var_bytes();
    let beside = runner.base().beside + runner.base().stage + runner.base().host_pool;
    let peak = runner.base().planned().saturating_add(pending).max(
        runner
            .held()
            .total()
            .saturating_add(pending)
            .saturating_add(beside),
    );
    let base = plan_parts(runner.plan());
    let mut max = base;
    let mut kept_ov = 0u64;
    max[0] = max[0].saturating_add(pending);
    let chip = &device.platform.arch;
    let knob_rows = (0..=slots)
        .map(|rows| {
            let target = tessera_lower::module::Target {
                rows: rows as u64,
                chip,
            };
            device
                .knobs
                .at("batch", "rows", &target)
                .unwrap_or(tessera_lower::FAST_MAX_ROWS)
        })
        .max()
        .unwrap_or(tessera_lower::FAST_MAX_ROWS);
    let prefill = max_prefill
        .map_or(knob_rows, |floor| floor.max(knob_rows))
        .min(context)
        .max(1);
    let max_rows = context.max(slots.saturating_mul(block.saturating_add(1)));
    let dim_cap = |name, fallback: usize| {
        graph
            .dims
            .iter()
            .find(|d| d.name == name)
            .map_or(fallback, |d| {
                (d.size.max().min(fallback as u64) as usize).max(1)
            })
    };
    let row_cap = dim_cap(Rows, max_rows);
    let seg_cap = dim_cap(Segments, slots.max(1));
    let pick_cap = dim_cap(Picks, slots.max(1).next_power_of_two());
    let has_dim = |name| graph.dims.iter().any(|d| d.name == name);
    let bucket = |n: usize| {
        if n <= block {
            block
        } else {
            n.next_power_of_two().min(row_cap)
        }
        .min(row_cap)
        .max(1)
    };
    let solo = bucket(prefill.clamp(block.min(row_cap), row_cap));
    let batch = bucket(slots.saturating_mul(block.saturating_add(1)).min(row_cap));
    let dev = device.clone().with_kept_alloc(None);
    let combined = solo.max(batch);
    let jobs = slots.max(1);
    let mut rows_list = vec![block.min(row_cap).max(1), solo, batch, combined];
    let mut r = 1usize;
    while r <= combined {
        let b = if r <= 9 {
            r
        } else if r <= 16 {
            r.div_ceil(4) * 4
        } else if r <= 64 {
            r.div_ceil(8) * 8
        } else if r <= 256 {
            r.div_ceil(32) * 32
        } else if r <= 2048 {
            r.div_ceil(256) * 256
        } else {
            r.next_power_of_two()
        }
        .min(row_cap);
        rows_list.push(b);
        if b == row_cap {
            break;
        }
        r = b.saturating_add(1);
    }
    rows_list.sort_unstable();
    rows_list.dedup();
    let has_wide = graph.entries.len() >= 4
        && graph.entries[3]
            .inputs
            .iter()
            .any(|p| p.role == tessera_graph::Role::Taps);
    let mut probe = |entry: usize, rows: usize, j: usize| {
        let picks = j.next_power_of_two().min(rows).min(pick_cap).max(1);
        let segs = j.min(rows).min(seg_cap).max(1);
        let mut sizes = vec![
            (Seqs, slots as u64),
            (Rows, rows as u64),
            (Context, context as u64),
            (Segments, segs as u64),
        ];
        if has_dim(Picks) {
            sizes.push((Picks, picks as u64));
        }
        let mut cache = tessera_lower::Cache::default();
        if let Ok((plan, _)) =
            cache.wanting(graph, entry, wants, &sizes, &[Context, Segments], &dev)
        {
            let p = plan_parts(plan);
            max = std::array::from_fn(|i| max[i].max(p[i]));
            kept_ov = kept_ov.max(kept_grow_overlap(runner.plan(), plan));
        }
    };
    for rows in rows_list {
        probe(0, rows, jobs);
        if has_wide {
            probe(3, rows, jobs);
        }
        if jobs > 1 && rows == solo {
            probe(0, rows, 1);
            if has_wide {
                probe(3, rows, 1);
            }
        }
    }
    // Non-zoned scratch drops before growing, avoiding overlap spikes.
    let zoned = runner.plan().zoned();
    let peak_of = |i: usize, max: u64, base: u64| {
        if max > base && i == 1 {
            max.saturating_add(kept_ov.min(max))
        } else if max > base && (zoned || i < 4) {
            max.saturating_mul(2)
        } else {
            max
        }
    };
    let high = (1..6)
        .fold(max[0], |a, i| a.saturating_add(peak_of(i, max[i], base[i])))
        .saturating_add(beside);
    peak.max(high)
}
