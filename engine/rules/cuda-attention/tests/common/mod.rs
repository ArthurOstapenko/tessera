//! Shared listed GQA-256 graph and parity helpers.

#![allow(dead_code)]

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::Load;
use tessera_lower::{Compute, Device, Limits, Pins, Plan, Settings, Source, lower};
use tessera_rule_cases::testing::reverse_pages;
use tessera_run::{Run, open};
use tessera_testkit::graphs::QsaIndex;

pub const SKIP: u32 = u32::MAX;
pub const SCALE: f32 = 1.0 / 16.0;
/// The host-tier bit of a page table entry.
pub const HOST_BIT: u32 = 1 << 30;

fn port(role: Role, ty: TensorType) -> Port {
    Port { role, ty }
}

fn f32_ty<const N: usize>(dims: [tessera_graph::DimName; N]) -> TensorType {
    TensorType::new(dims, DType::F32)
}

pub fn gqa_model(
    seqs: u64,
    ctx: u64,
    rows: Option<u64>,
    heads: u64,
    kv_heads: u64,
    picks: u64,
) -> tessera_trace::Model {
    let mut dims = vec![
        Dim::fixed(HeadDim, 256),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(Picks, picks),
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
    ];
    if let Some(r) = rows {
        dims.push(Dim::bounded(Rows, r));
    }
    tessera_trace::Model::new(dims)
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
    let m = gqa_model(seqs, ctx, Some(rows), heads, kv_heads, picks);
    let kept = || m.kept(f32_ty([Seqs, Context, KvHeads, HeadDim]));
    let (kk, vk) = (kept(), kept());
    let [q, k, v, ids, slots, pos] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, f32_ty([Rows, Heads, HeadDim])),
            port(Role::Tokens, f32_ty([Rows, KvHeads, HeadDim])),
            port(Role::Tokens, f32_ty([Rows, KvHeads, HeadDim])),
            port(Role::Keys, TensorType::new([Rows, Picks], DType::U32)),
            port(Role::Slots, TensorType::new([Rows], DType::U32)),
            port(Role::Positions, TensorType::new([Rows], DType::U32)),
        ],
    );
    let ka = k.append(&kk, [&slots, &pos]);
    let va = v.append(&vk, [&slots, &pos]);
    let out = if with_sinks {
        let sinks = m.weight(
            &[PathSeg::Field("sinks".into())],
            TensorType::new([Heads], DType::F32),
        );
        m.attend_rows_sinks(
            Mask::Causal,
            SCALE,
            [&q, &ka, &va],
            [&slots, &pos],
            Some(&ids),
            &sinks,
        )
    } else {
        m.attend_rows(
            Mask::Causal,
            SCALE,
            [&q, &ka, &va],
            [&slots, &pos],
            Some(&ids),
        )
    };
    m.finish([(Role::Tokens, &out)])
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
    let q_dim = if queries.is_some() { Rows } else { Context };
    let m = gqa_model(seqs, keys, queries, heads, kv_heads, picks);
    let kv = || port(Role::Tokens, f32_ty([Seqs, Context, KvHeads, HeadDim]));
    let [q, k, v, ids] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, f32_ty([Seqs, q_dim, Heads, HeadDim])),
            kv(),
            kv(),
            port(
                Role::Keys,
                TensorType::new([Seqs, q_dim, Picks], DType::U32),
            ),
        ],
    );
    let out = m.attend(mask, SCALE, [&q, &k, &v], Some(&ids));
    m.finish([(Role::Tokens, &out)])
}

pub fn whole_gqa256_graph(seqs: u64, ctx: u64, heads: u64, kv_heads: u64, picks: u64) -> Graph {
    forward_gqa256_graph(Mask::Causal, seqs, None, ctx, heads, kv_heads, picks)
}

pub fn make_ids(positions: &[u32], picks: usize, ctx: usize, scatter: bool) -> Vec<u32> {
    let mut ids = vec![SKIP; positions.len() * picks];
    for (r, &pos) in positions.iter().enumerate() {
        let row = &mut ids[r * picks..(r + 1) * picks];
        if scatter && r == positions.len() - 1 {
            continue;
        }
        let avail = (pos as usize + 1).min(ctx);
        let take = if scatter && r % 3 == 1 {
            avail.min(picks / 2)
        } else {
            avail.min(picks)
        };
        for (i, dst) in row.iter_mut().take(take).enumerate() {
            let k = if avail <= take {
                i
            } else {
                (i * 13 + r * 7) % avail
            };
            *dst = k as u32;
        }
        if scatter && r == 0 && picks >= 4 && pos + 2 < ctx as u32 {
            row[1] = pos + 2;
        }
    }
    ids
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> (f32, usize) {
    assert_eq!(a.len(), b.len());
    let mut best = 0.0f32;
    let mut at = 0usize;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite at {i}: {x} vs {y}"
        );
        let d = (x - y).abs();
        if d > best {
            best = d;
            at = i;
        }
    }
    (best, at)
}

pub fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    let (worst, at) = max_abs_diff(got, want);
    assert!(worst <= tol, "{label}: max_abs={worst:.5} > {tol} at {at}");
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

pub fn empty_sink_case() -> EmptySinkCase {
    let graph = ragged_gqa256_graph(1, 64, 1, 24, 2, 32, true);
    let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);
    let weight = Tensor::f32(vec![24], vec![0.0f32; 24]);
    let mut ids0 = vec![SKIP; 32];
    ids0[0] = 0;
    let mut ids1 = vec![SKIP; 32];
    ids1[23] = 0;
    let qkv = || [z1(24, 0.0), z1(2, 0.0), z1(2, 2.0)];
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

pub fn cuda_dev(arch: &str, compute: Compute) -> Device {
    let mut lim = Limits::assumed();
    lim.group_bytes = 96 * 1024;
    Device::default()
        .on(Platform::new(Asked {
            backend: "cuda",
            arch: arch.into(),
            name: arch.into(),
            driver: String::new(),
            limits: lim,
            units: 48,
            bandwidth: 273e9,
            integrated: true,
            memory: 128 << 30,
        }))
        .with_compute(compute)
}

/// The CUDA run settings of this machine.
pub fn cuda_runs() -> Vec<Settings> {
    let mut out = tessera_run_device::testing::runs();
    out.retain(|s| s.gpu() == Some(tessera_device::Backend::Cuda));
    out
}

/// A QSA graph with `[compress, budget, rotary]` and theta `1e4`.
pub fn qsa(seqs: u64, ctx: u64, rows: Option<u64>, [c, b, r]: [u32; 3]) -> QsaIndex {
    QsaIndex {
        seqs,
        context: ctx,
        max_rows: rows,
        row_scale: 1,
        heads: 4,
        dim: 128,
        compress: c,
        budget: b,
        rotary: r,
        theta: 1e4,
        eps: 1e-6,
        mrope: None,
        block_cache: false,
    }
}

/// Opens `plan` with reversed page tables and `w` loaded.
pub fn opened(plan: Plan, settings: &Settings, w: &[Tensor]) -> Box<dyn Run> {
    let mut runner = open(plan, settings).unwrap();
    reverse_pages(runner.as_mut()).unwrap();
    for (i, t) in w.iter().enumerate() {
        runner.load(i as u32, t.view()).unwrap();
    }
    runner
}

pub fn step_named<'a>(p: &'a Plan, name: &str) -> &'a tessera_lower::Step {
    p.steps.iter().find(|s| s.kernel.name() == name).unwrap()
}

/// The fixed entry and load key of step `kernel`.
pub fn find_entry(plan: &Plan, kernel: &str) -> (&'static str, Option<u64>) {
    let step = step_named(plan, kernel);
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected fixed source for {kernel}");
    };
    (entry, step.kernel.load_key())
}

/// One I/O variant: q dtype, output form, splits, entry prefix.
pub type IoVariant = (DType, &'static dyn Load, usize, &'static str);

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
