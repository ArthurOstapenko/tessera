//! Lowering and CUDA parity tests for `fast_group_index`.

use tessera_attention as _;
use tessera_cuda_attention as _;

mod common;

use std::collections::BTreeSet;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, GroupIndex, Node, NodeId, Op, Output, Port, Role,
    TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM, Load, Pins};
use tessera_lower::{Device, Limits, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, x_pair_of};

const HEADS: u64 = 16;
const DIM: u64 = 128;
const RATIO: u64 = 4;
const ROPE: u64 = 64;

fn index_graph(seqs: u64, capacity: u64, group_topk: u64, cand_topk: u64) -> Graph {
    index_graph_heads(HEADS, seqs, capacity, group_topk, cand_topk)
}

fn index_graph_heads(
    heads: u64,
    seqs: u64,
    capacity: u64,
    group_topk: u64,
    cand_topk: u64,
) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Rows, 4096),
        Dim::bounded(Context, capacity),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, DIM),
    ]);
    let rows_dim = TensorType::new(vec![Rows.into(), DimExpr::Const(DIM)], DType::F32);
    let ids = TensorType::new([Rows], DType::U32);
    let spec_tys = [
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
        TensorType::new(vec![Rows.into(), DimExpr::Const(heads)], DType::F32),
        rows_dim.clone(),
        rows_dim,
        TensorType::new(vec![DimExpr::Const(RATIO), DimExpr::Const(DIM)], DType::F32),
        TensorType::new([HeadDim], DType::F32),
        ids.clone(),
        ids,
    ];
    let mut inputs = Vec::with_capacity(spec_tys.len());
    let mut args = Vec::with_capacity(spec_tys.len());
    for (port_idx, ty) in spec_tys.into_iter().enumerate() {
        args.push(NodeId(g.nodes.len() as u32));
        g.nodes.push(Node {
            op: Op::Input {
                entry: 0,
                port: port_idx as u32,
            },
            args: Vec::new(),
            ty: ty.clone(),
            numerics: None,
        });
        inputs.push(Port {
            role: Role::Tokens,
            ty,
        });
    }
    g.kept = vec![
        TensorType::new(
            vec![Seqs.into(), DimExpr::Const(RATIO), DimExpr::Const(2 * DIM)],
            DType::F32,
        ),
        TensorType::new(
            vec![Seqs.into(), Context.into(), DimExpr::Const(DIM / RATIO)],
            DType::F32,
        ),
    ];
    let out = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::GroupIndex(GroupIndex {
            ratio: RATIO as u32,
            rope: ROPE as u32,
            theta: 1e4,
            eps: 1e-5,
            group_topk: group_topk as u32,
            candidate_topk: cand_topk as u32,
            raw_state: Some(0),
            group_cache: Some(1),
        }),
        args,
        ty: TensorType::new(vec![Rows.into(), DimExpr::Const(cand_topk)], DType::U32),
        numerics: None,
    });
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs,
        outputs: vec![Output {
            role: Role::Candidates,
            node: out,
        }],
    });
    g
}

fn cuda_sm120() -> Device {
    let p = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_120".into(),
        name: "RTX PRO 6000".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        },
        units: 188,
        bandwidth: 1792e9,
        integrated: false,
        memory: 96 << 30,
    });
    let mut pins = Pins::default().kept(BF16_FORM);
    pins.activations = BF16_FORM;
    Device::default().on(p).pinned(pins)
}

#[test]
fn group_index_long_context() {
    let g = index_graph(1, 1_048_576, 512, 2048);
    for (kept, rows) in [(BF16_FORM, 2048), (BF16_FORM, 1), (FP8_FORM, 128)] {
        let mut dev = cuda_sm120();
        dev.pins = dev.pins.kept(kept);
        let sz = [(Rows, rows), (Seqs, 1), (Context, 8192)];
        let plan = lower(&g, 0, &sz, &dev).unwrap();
        assert_eq!(plan.kept[1].1.form.name(), kept.name());
        for name in ["fast_group_pool", "fast_group_index"] {
            common::step_named(&plan, name);
        }
    }
}

fn fill_bf16_exact(shape: Vec<usize>, rng: &mut Noise, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let raw = (0..n).map(|_| rng.draw() * scale).collect();
    x_pair_of(shape, raw, true).0
}

#[test]
fn tc_heads32_launch() {
    let g = index_graph_heads(32, 1, 1_048_576, 512, 2048);
    let dev = cuda_sm120();
    let plan = lower(&g, 0, &[(Rows, 128), (Seqs, 1), (Context, 8192)], &dev).unwrap();
    let batch = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_group_index")
        .expect("fast_group_index");
    assert_eq!(batch.kernel.sizes(), &[128, 2048, 32, 128]);
    assert!(batch.kernel.needs().fp16_tile);
}

#[test]
fn group_index_cuda_parity() {
    check_group_index_parity(HEADS, BF16_FORM, 0.99);
}

#[test]
fn tc_heads32_parity() {
    check_group_index_parity(32, BF16_FORM, 0.99);
}

#[test]
fn fp8_cuda_parity() {
    check_group_index_parity(HEADS, FP8_FORM, 0.95);
}

fn check_group_index_parity(heads: u64, kept_form: &'static dyn Load, min_overlap: f64) {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let (seqs, ctx, group_topk, cand_topk) = (2u64, 256u64, 6u64, 24usize);
    let g = index_graph_heads(heads, seqs, ctx, group_topk, cand_topk as u64);
    let sizes = |rows: usize| [(Rows, rows as u64), (Seqs, seqs), (Context, ctx)];

    let probe = lower(&g, 0, &sizes(1), &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    if platform.fp16_tile().is_none() {
        return;
    }
    let mut pins = Pins::default().kept(kept_form);
    pins.activations = BF16_FORM;
    let dev = Device::guess(&settings).on(platform).pinned(pins);

    let mut rng = Noise(9001);
    let ape = fill_bf16_exact(vec![RATIO as usize, DIM as usize], &mut rng, 0.25);
    let kn = fill_bf16_exact(vec![DIM as usize], &mut rng, 0.5);
    let mut feeds = |slots: Vec<u32>, pos: Vec<u32>| {
        let rows = slots.len();
        vec![
            fill_bf16_exact(vec![rows, heads as usize, DIM as usize], &mut rng, 0.4),
            fill_bf16_exact(vec![rows, heads as usize], &mut rng, 0.5),
            fill_bf16_exact(vec![rows, DIM as usize], &mut rng, 0.4),
            fill_bf16_exact(vec![rows, DIM as usize], &mut rng, 0.4),
            ape.clone(),
            kn.clone(),
            Tensor::u32(vec![rows], slots),
            Tensor::u32(vec![rows], pos),
        ]
    };
    let check = |r: &mut dyn Run, store: &mut Store, inputs: &[Tensor], tag: &str| {
        let want = run_kept(&g, &[], store, 0, inputs).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = r.run(&views).unwrap();
        let (want, got) = (want[0].indices().unwrap(), got[0].indices().unwrap());
        check_candidates(&want, &got, inputs[6].len(), cand_topk, tag, min_overlap);
    };

    // Single-slot and mixed-slot prefill parity.
    let cases: Vec<(&str, Vec<u32>, Vec<u32>)> = vec![
        ("single_slot_48", vec![0u32; 48], (0u32..48).collect()),
        (
            "mixed_2slot_64",
            (0..64).map(|i| (i % 2) as u32).collect(),
            (0..64).map(|i| (i / 2) as u32).collect(),
        ),
    ];
    for (tag, slots_v, pos_v) in cases {
        let plan = lower(&g, 0, &sizes(slots_v.len()), &dev).unwrap();
        common::step_named(&plan, "fast_group_index");
        common::step_named(&plan, "fast_group_pool");
        let inputs = feeds(slots_v, pos_v);
        check(
            open(plan, &settings).unwrap().as_mut(),
            &mut Store::default(),
            &inputs,
            tag,
        );
    }

    // Multi-step boundary prefill and decode.
    let rows = 22usize; // Non-multiple of 4 spans raw_state boundary.
    let mut r = open(lower(&g, 0, &sizes(rows), &dev).unwrap(), &settings).unwrap();
    let mut store = Store::default();
    for step_i in 0..3usize {
        let base = (step_i * rows) as u32;
        let inputs = feeds(vec![0u32; rows], (base..base + rows as u32).collect());
        check(
            r.as_mut(),
            &mut store,
            &inputs,
            &format!("boundary_step_{step_i}"),
        );
    }
}

fn check_candidates(
    ref_ids: &[usize],
    got_ids: &[usize],
    rows: usize,
    cand_topk: usize,
    tag: &str,
    min_overlap: f64,
) {
    assert_eq!(ref_ids.len(), got_ids.len());
    let sentinel = u32::MAX as usize;
    let valid = |ids: &[usize], r: usize| -> BTreeSet<usize> {
        let row = &ids[r * cand_topk..(r + 1) * cand_topk];
        row.iter().copied().filter(|&x| x != sentinel).collect()
    };
    let mut total_valid = 0usize;
    let mut matched = 0usize;
    for r in 0..rows {
        let (rs, gs) = (valid(ref_ids, r), valid(got_ids, r));
        assert_eq!(
            rs.len(),
            gs.len(),
            "{tag} row {r}: valid count mismatch {} vs {}",
            rs.len(),
            gs.len()
        );
        total_valid += rs.len();
        matched += rs.intersection(&gs).count();
    }
    let overlap = matched as f64 / total_valid.max(1) as f64;
    assert!(
        overlap >= min_overlap,
        "{tag}: candidate overlap {overlap:.4} ({matched}/{total_valid}) below {min_overlap}"
    );
}

#[test]
fn group_index_pool_knob() {
    assert!(tessera_lower::knob_faults().is_empty());
    assert_eq!(
        tessera_registry::module::bare_bounds(include_str!("../src/group_index.cu"), Backend::Cuda),
        0
    );
    let dev = cuda_sm120();
    for bad in [
        "fast_group_index:pool_min_blocks=0",
        "fast_group_index:pool_min_blocks=13",
    ] {
        assert!(dev.clone().knobs.parse(bad).is_err(), "{bad} should fail");
    }
}
