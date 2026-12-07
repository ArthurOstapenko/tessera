//! Parity tests for native Metal simdgroup_matrix Lightning Indexer.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;

use std::collections::BTreeSet;
use tessera_graph::DimName::{Context, HeadDim, Heads, Hidden, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, GroupIndex, Node, NodeId, Op, Output, Port, Role,
    TensorType,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Backend, Device, Knobs, Limits, Pins, Platform, Settings, Shape, View, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::Noise;
use tessera_trace::{Act, Mask, Model};

fn metal_settings() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal))
}

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

fn token_port<const N: usize>(dims: [tessera_graph::DimName; N]) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, DType::F32),
    }
}

fn build_step_graph(heads: u64, dim: u64, max_ctx: u64, causal: bool) -> Graph {
    let model = Model::new(vec![
        Dim::fixed(Hidden, 1),
        Dim::fixed(HeadDim, dim),
        Dim::fixed(Heads, heads),
        Dim::bounded(Context, max_ctx),
        Dim::bounded(Rows, 64),
        Dim::bounded(Seqs, 4),
    ]);
    let u32_row = TensorType::new([Rows], DType::U32);
    let [q, k, w, slots, positions] = model.entry(
        EntryKind::Step,
        [
            token_port([Rows, Heads, HeadDim]),
            token_port([Rows, HeadDim]),
            token_port([Rows, Hidden, Heads]),
            Port {
                role: Role::Slots,
                ty: u32_row.clone(),
            },
            Port {
                role: Role::Positions,
                ty: u32_row,
            },
        ],
    );
    let cache = model.kept(TensorType::new([Seqs, Context, HeadDim], DType::F32));
    let keys = k.append(&cache, [&slots, &positions]).gather(&slots);
    let scores = q
        .matmul_rows(&keys)
        .act(Act::Relu)
        .permute(&[0, 2, 1])
        .matmul_rows(&w);
    let out = if causal {
        scores.reshape([Rows, Context]).causal(&positions)
    } else {
        scores
    };
    model.finish([(Role::Logits, &out)])
}

fn assert_close_scores(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: size mismatch");
    let mut worst = 0.0f32;
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if b.is_infinite() {
            assert_eq!(a, b, "{tag}[{i}]: masked mismatch {a} vs {b}");
            continue;
        }
        worst = worst.max((a - b).abs());
    }
    assert!(worst < tol, "{tag}: max diff {worst:e} >= {tol:e}");
}

fn run_indexed(
    runner: &mut Option<Box<dyn Run>>,
    plan: tessera_lower::Plan,
    settings: &Settings,
    inputs: &[Tensor],
) -> Tensor {
    let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
    if let Some(live) = runner.as_mut() {
        live.replan(&plan).unwrap();
        return live.run(&views).unwrap().remove(0);
    }
    let table_slot = plan.table;
    let mut live = open(plan, settings).unwrap();
    if let Some(slot) = table_slot {
        let mut raw = Vec::with_capacity(slot.len * 4);
        for p in (0..slot.len as u32).rev() {
            raw.extend_from_slice(&p.to_le_bytes());
        }
        live.held_mut().upload(slot, &raw).unwrap();
    }
    let out = live.run(&views).unwrap().remove(0);
    *runner = Some(live);
    out
}

#[test]
fn indexer_metal_ragged_matches() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(131);
    type RaggedCase = (
        u64,
        u64,
        bool,
        &'static dyn Stored,
        &'static dyn Stored,
        f32,
    );
    let cases: &[RaggedCase] = &[
        (32, 128, true, F32_FORM, F32_FORM, 1e-3),
        (32, 128, true, F32_FORM, BF16_FORM, 0.3),
        (32, 128, true, BF16_FORM, BF16_FORM, 0.5),
        (32, 128, true, F32_FORM, FP8_FORM, 2.0),
        (64, 128, true, F32_FORM, BF16_FORM, 0.6),
        (20, 64, false, F32_FORM, F32_FORM, 1e-3),
        (16, 192, true, F32_FORM, BF16_FORM, 0.5),
    ];
    let layouts: [&'static dyn Layout; 2] = [kept::DENSE, &kept::PAGED16];
    for &(heads, dim, causal, act_form, kv_form, tol) in cases {
        let g = build_step_graph(heads, dim, 256, causal);
        let mut pins = Pins::default();
        if act_form.name() != "f32" {
            pins = pins.activations(act_form);
        }
        if kv_form.name() != "f32" {
            pins = pins.kept(kv_form);
        }
        for &layout in &layouts {
            let (mut store, mut runner) = (Store::default(), None);
            let steps: [&[(u32, u32, u32)]; 2] = [
                &[(0, 0, 19), (1, 0, 7)],
                &[(0, 19, 1), (1, 7, 1), (2, 0, 5)],
            ];
            for spec in steps {
                let slots: Vec<u32> = spec
                    .iter()
                    .flat_map(|(s, _, n)| std::iter::repeat_n(*s, *n as usize))
                    .collect();
                let pos: Vec<u32> = spec
                    .iter()
                    .flat_map(|(_, p, n)| (0..*n).map(move |i| p + i))
                    .collect();
                let n = slots.len();
                let furthest = *pos.iter().max().unwrap() as u64 + 1;
                let inputs = [
                    draw(vec![n, heads as usize, dim as usize], &mut draws),
                    draw(vec![n, dim as usize], &mut draws),
                    draw(vec![n, 1, heads as usize], &mut draws),
                    Tensor::u32(vec![n], slots),
                    Tensor::u32(vec![n], pos),
                ];
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let sizes = [(Seqs, 4), (Rows, n as u64), (Context, furthest)];
                let mut device = Device::guess(&settings)
                    .favoring("indexer_metal")
                    .pinned(pins.clone());
                device.kept = layout;
                let plan = lower(&g, 0, &sizes, &device).unwrap();
                let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert!(names.contains(&"indexer_metal"), "{names:?}");
                let got = run_indexed(&mut runner, plan, &settings, &inputs);
                let tag = format!("h={heads} d={dim} {} {}", kv_form.name(), layout.name());
                assert_close_scores(got.floats().unwrap(), want[0].floats().unwrap(), tol, &tag);
            }
        }
    }
}

#[test]
fn indexer_metal_whole_matches() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(137);
    for (heads, dim, mask) in [
        (32u64, 128u64, Some(Mask::Causal)),
        (48, 128, Some(Mask::Back(5))),
        (16, 64, None),
    ] {
        let model = Model::new(vec![
            Dim::bounded(Seqs, 4),
            Dim::bounded(Context, 64),
            Dim::fixed(Heads, heads),
            Dim::fixed(HeadDim, dim),
            Dim::fixed(Hidden, 1),
        ]);
        let port = |ty| Port {
            role: Role::Tokens,
            ty,
        };
        let [q, k, w] = model.entry(
            EntryKind::Forward,
            [
                port(TensorType::new([Seqs, Context, Heads, HeadDim], DType::F32)),
                port(TensorType::new([Seqs, Context, HeadDim], DType::F32)),
                port(TensorType::new([Seqs, Context, Hidden, Heads], DType::F32)),
            ],
        );
        let scored = q
            .matmul_rows(&k)
            .act(Act::Relu)
            .permute(&[0, 1, 3, 2])
            .matmul_rows(&w);
        let out = if let Some(kind) = mask {
            scored.reshape([Seqs, Context, Context]).mask(kind)
        } else {
            scored
        };
        let g = model.finish([(Role::Logits, &out)]);
        let (seqs, keys) = (2usize, 21usize);
        let inputs = [
            draw(vec![seqs, keys, heads as usize, dim as usize], &mut draws),
            draw(vec![seqs, keys, dim as usize], &mut draws),
            draw(vec![seqs, keys, 1, heads as usize], &mut draws),
        ];
        let want = run(&g, &[], 0, &inputs).unwrap();
        let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
        let sizes = [(Seqs, seqs as u64), (Context, keys as u64)];
        let device = Device::guess(&settings).favoring("indexer_metal");
        let plan = lower(&g, 0, &sizes, &device).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(names, ["indexer_metal"]);
        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&views).unwrap().remove(0);
        let tag = format!("whole h={heads} d={dim} {mask:?}");
        assert_close_scores(got.floats().unwrap(), want[0].floats().unwrap(), 1e-3, &tag);
    }
}

fn metal_dev(arch: &str, specs: &[&str]) -> Device {
    let mut knobs = Knobs::default();
    for spec in specs {
        knobs.parse(spec).unwrap();
    }
    let mut dev = Device::guess(&host())
        .on(Platform {
            backend: "metal".into(),
            arch: arch.into(),
            name: format!("Apple {arch}"),
            units: 20,
            bandwidth: 273e9,
            ..Platform::assumed(Limits::assumed())
        })
        .favoring("indexer_metal");
    dev.knobs = knobs;
    dev
}

fn indexer_across_on(
    g: &tessera_graph::Graph,
    rows: u64,
    ctx: u64,
    arch: &str,
    specs: &[&str],
) -> usize {
    let sizes = [(Seqs, 4), (Rows, rows), (Context, ctx)];
    let plan = lower(g, 0, &sizes, &metal_dev(arch, specs)).unwrap();
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "indexer_metal")
        .expect("indexer_metal step");
    let Shape::Grid { across, .. } = step.kernel.launches(step).remove(0).shape else {
        panic!("expected grid launch");
    };
    across
}

fn indexer_across(rows: u64, ctx: u64, arch: &str, specs: &[&str]) -> usize {
    indexer_across_on(
        &build_step_graph(32, 128, 4096, true),
        rows,
        ctx,
        arch,
        specs,
    )
}

#[test]
fn knobs_override_schedule() {
    for (rows, spec, want) in [
        (1, "", 16),
        (1, "indexer_metal:tile_keys=256", 4),
        (8, "indexer_metal:tile_keys=64", 16),
        (1, "indexer_metal:tiny_keys=512", 8),
        (8, "", 4),
        (8, "indexer_metal:small_rows=8", 8),
    ] {
        let k: &[&str] = if spec.is_empty() { &[] } else { &[spec] };
        assert_eq!(indexer_across(rows, 1024, "apple9", k), want, "{spec}");
    }
}

#[test]
fn knobs_scoped_rows_chip() {
    let specs = &["indexer_metal:tile_keys=256,rows=1,chip=apple9"];
    assert_eq!(indexer_across(1, 1024, "apple9", specs), 4);
    assert_eq!(indexer_across(1, 1024, "apple8", specs), 16);
    assert_eq!(indexer_across(2, 1024, "apple9", specs), 8);

    // Plan Rows (8) wins over local rows (1).
    let g = tessera_testkit::freeze_local_rows(build_step_graph(32, 128, 4096, true), 1);
    for (spec, want) in [
        ("indexer_metal:tile_keys=256,rows=8,chip=apple9", 4),
        ("indexer_metal:tile_keys=256,rows=1,chip=apple9", 16),
    ] {
        assert_eq!(indexer_across_on(&g, 8, 1024, "apple9", &[spec]), want);
    }
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(277);
    let g = build_step_graph(48, 128, 300, true);
    let seqs = 2usize;
    let steps = [(0u32, 64u32), (64, 64), (128, 9), (137, 1)];
    for (kv_form, tol) in [(F32_FORM as &'static dyn Stored, 1e-3f32), (BF16_FORM, 0.5)] {
        for spec in [
            "indexer_metal:tile_keys=64",
            "indexer_metal:tile_keys=128",
            "indexer_metal:tile_keys=256",
        ] {
            let mut store = Store::default();
            let mut runner = None;
            for (start, cnt) in steps {
                let n = cnt as usize;
                let slots = vec![0u32; n];
                let positions: Vec<u32> = (start..start + cnt).collect();
                let inputs = [
                    draw(vec![n, 48, 128], &mut draws),
                    draw(vec![n, 128], &mut draws),
                    draw(vec![n, 1, 48], &mut draws),
                    Tensor::u32(vec![n], slots),
                    Tensor::u32(vec![n], positions),
                ];
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let sizes = [
                    (Seqs, seqs as u64),
                    (Rows, n as u64),
                    (Context, (start + cnt) as u64),
                ];
                let mut dev = Device::guess(&settings)
                    .favoring("indexer_metal")
                    .pinned(Pins::default().kept(kv_form));
                dev.knobs.parse(spec).unwrap();
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                let got = run_indexed(&mut runner, plan, &settings, &inputs);
                assert_close_scores(got.floats().unwrap(), want[0].floats().unwrap(), tol, spec);
            }
        }
    }
}

fn group_index_graph(heads: u64, dim: u64, seqs: u64, cap: u64, gtopk: u64, ctopk: u64) -> Graph {
    let (ratio, rope) = (4u64, (dim / 2).min(64));
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Rows, 256),
        Dim::bounded(Context, cap),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, dim),
    ]);
    let row_d = TensorType::new(vec![Rows.into(), DimExpr::Const(dim)], DType::F32);
    let ids = TensorType::new([Rows], DType::U32);
    let tys = [
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
        TensorType::new(vec![Rows.into(), DimExpr::Const(heads)], DType::F32),
        row_d.clone(),
        row_d,
        TensorType::new(vec![DimExpr::Const(ratio), DimExpr::Const(dim)], DType::F32),
        TensorType::new([HeadDim], DType::F32),
        ids.clone(),
        ids,
    ];
    let inputs: Vec<Port> = tys
        .iter()
        .cloned()
        .map(|ty| Port {
            role: Role::Tokens,
            ty,
        })
        .collect();
    let args: Vec<NodeId> = tys
        .into_iter()
        .enumerate()
        .map(|(port, ty)| {
            let id = NodeId(g.nodes.len() as u32);
            g.nodes.push(Node {
                op: Op::Input {
                    entry: 0,
                    port: port as u32,
                },
                args: Vec::new(),
                ty,
                numerics: None,
            });
            id
        })
        .collect();
    g.kept = vec![
        TensorType::new(
            vec![Seqs.into(), DimExpr::Const(ratio), DimExpr::Const(2 * dim)],
            DType::F32,
        ),
        TensorType::new(
            vec![Seqs.into(), Context.into(), DimExpr::Const(dim / ratio)],
            DType::F32,
        ),
    ];
    let out = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::GroupIndex(GroupIndex {
            ratio: ratio as u32,
            rope: rope as u32,
            theta: 1e4,
            eps: 1e-5,
            group_topk: gtopk as u32,
            candidate_topk: ctopk as u32,
            raw_state: Some(0),
            group_cache: Some(1),
        }),
        args,
        ty: TensorType::new(vec![Rows.into(), DimExpr::Const(ctopk)], DType::U32),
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

#[test]
fn group_index_dispatch() {
    let g = group_index_graph(16, 128, 4, 2048, 8, 32);
    let mut dev = Device::guess(&host()).on(Platform {
        backend: "metal".into(),
        arch: "applegpu_g17d".into(),
        name: "Apple M5 Ultra".into(),
        units: 80,
        bandwidth: 1228e9,
        ..Platform::assumed(Limits::assumed())
    });
    dev.knobs.parse("group_index_metal:tile_groups=64").unwrap();
    dev.knobs.parse("group_index_metal:score_batch=4").unwrap();
    for rows in [1u64, 6, 24] {
        let plan = lower(&g, 0, &[(Seqs, 4), (Context, 2048), (Rows, rows)], &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "metal_group_pool")
        );
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "metal_group_index")
        );
        assert!(
            !plan
                .steps
                .iter()
                .any(|s| s.kernel.name() == "group_pick_rows")
        );
    }
}

#[test]
fn group_index_parity() {
    let Some(settings) = metal_settings() else {
        return;
    };
    type Case = (u64, u64, u64, u64, &'static dyn Layout, &'static dyn Stored);
    let cases: &[Case] = &[
        (16, 128, 8, 32, kept::DENSE, F32_FORM),
        (16, 128, 8, 32, &kept::PAGED16, BF16_FORM),
        (16, 128, 8, 32, &kept::PAGED16, FP8_FORM),
        (32, 128, 8, 32, kept::DENSE, F32_FORM),
        (4, 16, 4, 16, kept::DENSE, F32_FORM),
    ];
    for &(heads, dim, gtopk, ctopk, layout, gform) in cases {
        let g = group_index_graph(heads, dim, 2, 256, gtopk, ctopk);
        let mut rng = Noise(911 + heads + dim);
        let ape = draw(vec![4, dim as usize], &mut rng);
        let kn = draw(vec![dim as usize], &mut rng);
        let mut store = Store::default();
        let mut runner = None;
        let step_specs: Vec<(Vec<u32>, Vec<u32>)> = vec![
            (vec![0; 45], (0..45).collect()),
            (vec![0; 19], (45..64).collect()),
            (vec![1; 46], (0..46).collect()),
            (vec![0, 0, 1, 1, 0, 1], vec![64, 65, 46, 47, 66, 48]),
            (vec![0, 1], vec![67, 49]),
            (vec![0], vec![68]),
            (vec![0, 0], vec![69, 70]),
        ];
        for (slots, pos) in step_specs {
            let n = slots.len();
            let inputs = [
                draw(vec![n, heads as usize, dim as usize], &mut rng),
                draw(vec![n, heads as usize], &mut rng),
                draw(vec![n, dim as usize], &mut rng),
                draw(vec![n, dim as usize], &mut rng),
                ape.clone(),
                kn.clone(),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], pos),
            ];
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let mut dev = Device::guess(&settings).pinned(Pins::default().kept(gform));
            dev.kept = layout;
            if n >= 16 {
                dev.knobs.parse("group_index_metal:score_batch=6").unwrap();
                dev.knobs.parse("group_index_metal:tile_groups=32").unwrap();
            }
            let plan = lower(&g, 0, &[(Seqs, 2), (Context, 256), (Rows, n as u64)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name() == "metal_group_index")
            );
            let got = run_indexed(&mut runner, plan, &settings, &inputs);
            let got_u = got.indices().unwrap();
            let want_u = want[0].indices().unwrap();
            let k = ctopk as usize;
            let sentinel = u32::MAX as usize;
            for r in 0..n {
                let gs: BTreeSet<usize> = got_u[r * k..(r + 1) * k]
                    .iter()
                    .copied()
                    .filter(|&v| v != sentinel)
                    .collect();
                let ws: BTreeSet<usize> = want_u[r * k..(r + 1) * k]
                    .iter()
                    .copied()
                    .filter(|&v| v != sentinel)
                    .collect();
                let overlap = gs.intersection(&ws).count();
                let min_need = if gform.name() == "f32" {
                    ws.len()
                } else {
                    (ws.len() * 3) / 4
                };
                assert!(
                    overlap >= min_need && gs.len() == ws.len(),
                    "h={heads} d={dim} fmt={} r={r}: overlap={overlap}/{} got={gs:?} want={ws:?}",
                    gform.name(),
                    ws.len()
                );
            }
        }
    }
}
