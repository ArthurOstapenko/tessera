//! Shared listed GQA-256 graph and parity helpers.

#![allow(dead_code)]

pub mod qsa;

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Graph, Mask, Op};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::Load;
use tessera_lower::{Compute, Pins, Plan, Source, lower};
use tessera_rule_cases::testing::cuda::{cuda_dev, find_step};
use tessera_testkit::graphs::{Listed, Queries, listed};

pub const SKIP: u32 = u32::MAX;
pub const SCALE: f32 = 1.0 / 16.0;
/// The host-tier bit of a page table entry.
pub const HOST_BIT: u32 = 1 << 30;

/// A listed GQA-256 graph with scale `SCALE`.
fn gqa256(
    queries: Queries,
    mask: Mask,
    sinks: bool,
    [seqs, ctx, heads, kv, picks]: [u64; 5],
) -> Graph {
    listed(&Listed {
        queries,
        seqs,
        context: ctx,
        heads,
        kv_heads: kv,
        head_dim: 256,
        picks,
        sinks,
        scale: SCALE,
        mask,
    })
}

pub fn ragged_gqa256_graph(
    seqs: u64,
    ctx: u64,
    rows: u64,
    heads: u64,
    kv_heads: u64,
    picks: u64,
    with_sinks: bool,
) -> Graph {
    let dims = [seqs, ctx, heads, kv_heads, picks];
    gqa256(Queries::Step(rows), Mask::Causal, with_sinks, dims)
}

pub fn forward_gqa256_graph(
    mask: Mask,
    seqs: u64,
    queries: Option<u64>,
    keys: u64,
    heads: u64,
    kv_heads: u64,
    picks: u64,
) -> Graph {
    let queries = match queries {
        Some(rows) => Queries::Rows(rows),
        None => Queries::Whole,
    };
    gqa256(queries, mask, false, [seqs, keys, heads, kv_heads, picks])
}

pub fn whole_gqa256_graph(seqs: u64, ctx: u64, heads: u64, kv_heads: u64, picks: u64) -> Graph {
    forward_gqa256_graph(Mask::Causal, seqs, None, ctx, heads, kv_heads, picks)
}

pub fn make_ids(positions: &[u32], picks: usize, ctx: usize) -> Vec<u32> {
    let mut ids = vec![SKIP; positions.len() * picks];
    for (r, &pos) in positions.iter().enumerate() {
        let avail = (pos as usize + 1).min(ctx);
        let take = avail.min(picks);
        let row = &mut ids[r * picks..(r + 1) * picks];
        for (i, dst) in row.iter_mut().take(take).enumerate() {
            let k = if avail <= take {
                i
            } else {
                (i * 13 + r * 7) % avail
            };
            *dst = k as u32;
        }
    }
    ids
}

/// The testkit `max_abs_diff`. Panics on a non-finite value.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    let most = tessera_testkit::max_abs_diff(a, b);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite at {i}: {x} vs {y}"
        );
    }
    most
}

pub fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    let worst = max_abs_diff(got, want);
    assert!(worst <= tol, "{label}: max_abs={worst:.5} > {tol}");
}

/// `assert_close` on the first output of `got` and `want`.
pub fn assert_out(label: &str, got: &[Tensor], want: &[Tensor], tol: f32) {
    assert_close(
        label,
        got[0].floats().unwrap(),
        want[0].floats().unwrap(),
        tol,
    );
}

/// Step feeds: q, k, v, picked ids, slots and positions.
pub fn pack_feeds(
    [q, k, v]: [Tensor; 3],
    ids: Vec<u32>,
    slots: Vec<u32>,
    positions: Vec<u32>,
    picks: usize,
) -> [Tensor; 6] {
    let r = slots.len();
    [
        q,
        k,
        v,
        Tensor::u32(vec![r, picks], ids),
        Tensor::u32(vec![r], slots),
        Tensor::u32(vec![r], positions),
    ]
}

pub struct EmptySinkCase {
    pub graph: Graph,
    pub weight: Tensor,
    pub f0: [Tensor; 6],
    pub f1: [Tensor; 6],
    pub w0: Vec<Tensor>,
    pub w1: Vec<Tensor>,
}

/// Two sink calls: one key, then id `late` or none.
fn sink_calls(graph: Graph, [heads, kv, width]: [usize; 3], late: Option<usize>) -> EmptySinkCase {
    let z1 = |h, val| Tensor::f32(vec![1, h, width], vec![val; h * width]);
    let weight = Tensor::f32(vec![heads], vec![0.0f32; heads]);
    let mut ids0 = vec![SKIP; 32];
    ids0[0] = 0;
    let mut ids1 = vec![SKIP; 32];
    if let Some(i) = late {
        ids1[i] = 0;
    }
    let qkv = || [z1(heads, 0.0), z1(kv, 2.0), z1(kv, 2.0)];
    let f0 = pack_feeds(qkv(), ids0, vec![0], vec![0], 32);
    let f1 = pack_feeds(qkv(), ids1, vec![0], vec![1], 32);
    let mut store = Store::default();
    let w0 = run_kept(&graph, std::slice::from_ref(&weight), &mut store, 0, &f0).unwrap();
    let w1 = run_kept(&graph, std::slice::from_ref(&weight), &mut store, 0, &f1).unwrap();
    EmptySinkCase {
        graph,
        weight,
        f0,
        f1,
        w0,
        w1,
    }
}

pub fn empty_sink_case() -> EmptySinkCase {
    let graph = ragged_gqa256_graph(1, 64, 1, 24, 2, 32, true);
    sink_calls(graph, [24, 2, 256], Some(23))
}

/// A listed MLA step with sinks. Keys are values.
pub fn mla_sink_case(heads: u64) -> EmptySinkCase {
    let mut graph = listed(&Listed {
        queries: Queries::Step(1),
        seqs: 1,
        context: 64,
        heads,
        kv_heads: 1,
        head_dim: 576,
        picks: 32,
        sinks: true,
        scale: SCALE,
        mask: Mask::Causal,
    });
    for node in &mut graph.nodes {
        if matches!(node.op, Op::Attend(_)) {
            node.args[2] = node.args[1];
        }
    }
    sink_calls(graph, [heads as usize, 1, 576], None)
}

/// The fixed entry and load key of step `kernel`.
pub fn find_entry(plan: &Plan, kernel: &str) -> (&'static str, Option<u64>) {
    let step = find_step(plan, kernel);
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected fixed source for {kernel}");
    };
    (entry, step.kernel.load_key())
}

/// One I/O variant: q dtype, output form, splits, entry prefix.
pub type IoVariant = (DType, &'static dyn Load, usize, &'static str);

/// Quantizes tensor values to an exact FP8 grid.
pub fn snap_fp8(t: Tensor) -> Tensor {
    let vals = t.floats().unwrap().iter();
    let snapped = vals.map(|&x| (x.clamp(-3.0, 3.0) * 4.0).round() * 0.25);
    Tensor::f32(t.shape.clone(), snapped.collect())
}

/// Uploads `vals` to `slot` as little-endian words.
pub fn upload_u32(r: &mut dyn tessera_run::Run, slot: tessera_lower::Slot, vals: &[u32]) {
    let bytes: Vec<u8> = vals.iter().copied().flat_map(u32::to_le_bytes).collect();
    r.held_mut().upload(slot, &bytes).unwrap();
}

/// `upload_u32` to both page tables of `plan`.
pub fn upload_pages(r: &mut dyn tessera_run::Run, plan: &Plan, pages: &[u32]) {
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        upload_u32(r, slot, pages);
    }
}

/// Checks each variant's sm_121 entry. Returns distinct entries and keys.
pub fn io_entries(kv: &'static dyn Load, picks: u64, variants: &[IoVariant]) -> (usize, usize) {
    let (mut entries, mut keys) = (Vec::new(), Vec::new());
    for &(q_dt, y_form, splits, prefix) in variants {
        let mut g = ragged_gqa256_graph(1, 64, 4, 24, 2, picks, false);
        (g.entries[0].inputs[0].ty.dtype, g.nodes[0].ty.dtype) = (q_dt, q_dt);
        let pins = Pins::default().kept(kv).outputs(y_form);
        let mut dev = cuda_dev("sm_121", Compute::Bf16).pinned(pins);
        let spec = format!("fast_gqa256_attend:splits={splits}");
        dev.knobs.parse(&spec).unwrap();
        let plan = lower(&g, 0, &[(Seqs, 1), (Context, 64), (Rows, 4)], &dev).unwrap();
        let (entry, key) = find_entry(&plan, "fast_gqa256_attend");
        assert_eq!(
            entry,
            format!("{prefix}tessera_gqa256_attend_{}", kv.name())
        );
        if splits == 1 {
            entries.push(entry);
            keys.push(key.unwrap());
        } else {
            let reduce = find_entry(&plan, "fast_gqa256_reduce").0;
            assert_eq!(reduce, "bf16_tessera_gqa256_reduce");
        }
    }
    entries.sort_unstable();
    entries.dedup();
    keys.sort_unstable();
    keys.dedup();
    (entries.len(), keys.len())
}
