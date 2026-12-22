//! Metal Indexer parity tests (simdgroup_matrix and Metal 4 matmul2d).

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;
use tessera_rule_cases::testing::has_step as has;
use tessera_rule_cases::testing::metal::{advance, apple, metal, rows};

use std::collections::BTreeSet;
use tessera_graph::DimName::{Context, HeadDim, Heads, Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Knobs, Pins, Shape, View, lower};
use tessera_run::open;
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{GroupStep, group_step};
use tessera_trace::{Act, Mask, Model};

fn token_port<const N: usize>(dims: [tessera_graph::DimName; N]) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, DType::F32),
    }
}

fn idx_model_rows(heads: u64, dim: u64, max_ctx: u64, max_rows: u64) -> Model {
    Model::new(vec![
        Dim::fixed(Hidden, 1),
        Dim::fixed(HeadDim, dim),
        Dim::fixed(Heads, heads),
        Dim::bounded(Context, max_ctx),
        Dim::bounded(Rows, max_rows),
        Dim::bounded(Seqs, 4),
    ])
}

fn idx_model(heads: u64, dim: u64, max_ctx: u64) -> Model {
    idx_model_rows(heads, dim, max_ctx, 64)
}

fn build_step_graph_rows(heads: u64, dim: u64, max_ctx: u64, max_rows: u64, causal: bool) -> Graph {
    let model = idx_model_rows(heads, dim, max_ctx, max_rows);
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

fn build_step_graph(heads: u64, dim: u64, max_ctx: u64, causal: bool) -> Graph {
    build_step_graph_rows(heads, dim, max_ctx, 64, causal)
}

fn step_inputs(
    draws: &mut Noise,
    heads: u64,
    dim: u64,
    slots: Vec<u32>,
    pos: Vec<u32>,
) -> ([Tensor; 5], usize, u64) {
    let n = slots.len();
    let furthest = *pos.iter().max().unwrap() as u64 + 1;
    let inputs = [
        draws.tensor(vec![n, heads as usize, dim as usize]),
        draws.tensor(vec![n, dim as usize]),
        draws.tensor(vec![n, 1, heads as usize]),
        Tensor::u32(vec![n], slots),
        Tensor::u32(vec![n], pos),
    ];
    (inputs, n, furthest)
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

#[test]
fn indexer_metal_ragged_matches() {
    let Some(settings) = metal() else {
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
        (4, 128, true, F32_FORM, F32_FORM, 1e-3),
        (4, 128, true, BF16_FORM, BF16_FORM, 0.5),
        (4, 128, true, F32_FORM, FP8_FORM, 1.5),
        (8, 128, true, F32_FORM, F32_FORM, 1e-3),
        (8, 128, true, BF16_FORM, BF16_FORM, 0.5),
        (8, 128, true, F32_FORM, FP8_FORM, 1.5),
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
                let (slots, pos) = rows(spec);
                let (inputs, n, furthest) = step_inputs(&mut draws, heads, dim, slots, pos);
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let sizes = [(Seqs, 4), (Rows, n as u64), (Context, furthest)];
                let mut device = Device::guess(&settings)
                    .favoring("indexer_metal")
                    .pinned(pins.clone());
                device.kept = layout;
                let plan = lower(&g, 0, &sizes, &device).unwrap();
                assert!(has(&plan, "indexer_metal"));
                let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
                let tag = format!("h={heads} d={dim} {} {}", kv_form.name(), layout.name());
                assert_close_scores(got.floats().unwrap(), want[0].floats().unwrap(), tol, &tag);
            }
        }
    }
}

#[test]
fn indexer_metal_whole_matches() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(137);
    for (heads, dim, mask) in [
        (4u64, 128u64, Some(Mask::Causal)),
        (8, 128, Some(Mask::Back(5))),
        (32, 128, Some(Mask::Causal)),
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
            draws.tensor(vec![seqs, keys, heads as usize, dim as usize]),
            draws.tensor(vec![seqs, keys, dim as usize]),
            draws.tensor(vec![seqs, keys, 1, heads as usize]),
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
        .on(apple(arch, &format!("Apple {arch}"), 20, 273e9))
        .favoring("indexer_metal");
    dev.knobs = knobs;
    dev
}

fn indexer_across_on(g: &Graph, rows: u64, ctx: u64, arch: &str, specs: &[&str]) -> usize {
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
    let g = build_step_graph(32, 128, 4096, true);
    indexer_across_on(&g, rows, ctx, arch, specs)
}

#[test]
fn small_heads_dispatch() {
    let m5_ultra = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    let dev = Device::guess(&host())
        .on(m5_ultra)
        .pinned(Pins::default().kept(BF16_FORM));
    for heads in [4u64, 8] {
        let g = build_step_graph(heads, 128, 131_072, true);
        for (rows, ctx, want_entry) in [
            (1u64, 2048u64, "idx_128_bf16"),
            (512, 131_072, "idx_qt_128_bf16"),
        ] {
            let sizes = [(Seqs, 4), (Rows, rows), (Context, ctx)];
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let step = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "indexer_metal")
                .expect("indexer_metal chosen without favoring");
            assert_eq!(step.kernel.source().entry(), want_entry);
            assert!(!has(&plan, "kept_gather"));
            let fb = lower(&g, 0, &sizes, &dev.clone().without("indexer_metal")).unwrap();
            assert!(has(&fb, "indexer_warp") && !has(&fb, "kept_gather"));
        }
    }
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
    let Some(settings) = metal() else {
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
                    draws.tensor(vec![n, 48, 128]),
                    draws.tensor(vec![n, 128]),
                    draws.tensor(vec![n, 1, 48]),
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
                let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
                assert_close_scores(got.floats().unwrap(), want[0].floats().unwrap(), tol, spec);
            }
        }
    }
}

fn group_index_graph(heads: u64, dim: u64, seqs: u64, cap: u64, gtopk: u64, ctopk: u64) -> Graph {
    group_step(&GroupStep {
        heads,
        dim,
        seqs,
        max_rows: 256,
        context: cap,
        ratio: 4,
        rope: (dim / 2).min(64),
        group_topk: gtopk,
        cand_topk: ctopk,
    })
}

#[test]
fn group_index_dispatch() {
    let g = group_index_graph(16, 128, 4, 2048, 8, 32);
    let m5_ultra = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    let mut dev = Device::guess(&host()).on(m5_ultra);
    dev.knobs.parse("group_index_metal:tile_groups=64").unwrap();
    dev.knobs.parse("group_index_metal:score_batch=4").unwrap();
    for rows in [1u64, 6, 24] {
        let plan = lower(&g, 0, &[(Seqs, 4), (Context, 2048), (Rows, rows)], &dev).unwrap();
        assert!(has(&plan, "metal_group_pool") && has(&plan, "metal_group_index"));
        assert!(!has(&plan, "group_pick_rows"));
    }
}

#[test]
fn group_index_parity() {
    let Some(settings) = metal() else {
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
        let ape = rng.tensor(vec![4, dim as usize]);
        let kn = rng.tensor(vec![dim as usize]);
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
                rng.tensor(vec![n, heads as usize, dim as usize]),
                rng.tensor(vec![n, heads as usize]),
                rng.tensor(vec![n, dim as usize]),
                rng.tensor(vec![n, dim as usize]),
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
            assert!(has(&plan, "metal_group_index"));
            let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
            let got_u = got.indices().unwrap();
            let want_u = want[0].indices().unwrap();
            let k = ctopk as usize;
            let picks = |ids: &[usize], r: usize| -> BTreeSet<usize> {
                let row = ids[r * k..(r + 1) * k].iter().copied();
                row.filter(|&v| v != u32::MAX as usize).collect()
            };
            for r in 0..n {
                let (gs, ws) = (picks(&got_u, r), picks(&want_u, r));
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

fn build_tree_idx_graph(heads: u64, dim: u64, max_ctx: u64) -> Graph {
    let model = idx_model(heads, dim, max_ctx);
    let row_u32 = TensorType::new([Rows], DType::U32);
    let meta_ty = TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32);
    let [q, k, w, slots, positions, meta] = model.entry(
        EntryKind::Step,
        [
            token_port([Rows, Heads, HeadDim]),
            token_port([Rows, HeadDim]),
            token_port([Rows, Hidden, Heads]),
            Port {
                role: Role::Slots,
                ty: row_u32.clone(),
            },
            Port {
                role: Role::Positions,
                ty: row_u32,
            },
            Port {
                role: Role::TreeMeta,
                ty: meta_ty,
            },
        ],
    );
    let cache = model.kept(TensorType::new([Seqs, Context, HeadDim], DType::F32));
    let keys = k.append(&cache, [&slots, &positions]).gather(&slots);
    let out = q
        .matmul_rows(&keys)
        .act(Act::Relu)
        .permute(&[0, 2, 1])
        .matmul_rows(&w)
        .reshape([Rows, Context])
        .tree_causal(&meta);
    model.finish([(Role::Logits, &out)])
}

#[test]
fn tree_indexer_metal_matches() {
    let m5 = Device::guess(&host()).on(apple("applegpu_g17d", "M5", 80, 1228e9));
    for (h, d, r) in [(4u64, 128u64, 16u64), (8, 128, 8), (32, 128, 4), (4, 16, 4)] {
        let g = build_tree_idx_graph(h, d, 256);
        let p = lower(&g, 0, &[(Seqs, 4), (Rows, r), (Context, 64)], &m5).unwrap();
        assert!(has(&p, "tree_indexer_metal"), "h={h} d={d} r={r}");
    }
    let Some(settings) = metal() else { return };
    let mut draws = Noise(523);
    type Case = (
        u64,
        u64,
        &'static dyn Stored,
        &'static dyn Stored,
        &'static dyn Layout,
        f32,
    );
    let cases: &[Case] = &[
        (4, 128, F32_FORM, F32_FORM, kept::DENSE, 1e-3),
        (4, 128, BF16_FORM, BF16_FORM, &kept::PAGED16, 0.5),
        (4, 128, F32_FORM, FP8_FORM, &kept::PAGED16, 1.5),
        (8, 128, BF16_FORM, BF16_FORM, kept::DENSE, 0.5),
        (32, 128, F32_FORM, F32_FORM, kept::DENSE, 1e-3),
        (4, 16, F32_FORM, F32_FORM, kept::DENSE, 1e-3),
    ];
    for &(heads, dim, act_form, kv_form, layout, tol) in cases {
        let g = build_tree_idx_graph(heads, dim, 256);
        let mut pins = Pins::default();
        if act_form.name() != "f32" {
            pins = pins.activations(act_form);
        }
        if kv_form.name() != "f32" {
            pins = pins.kept(kv_form);
        }
        let (mut store, mut runner) = (Store::default(), None);
        // Prefix fill then branching tree step with rejected slot.
        let steps: [(Vec<u32>, Vec<u32>, Vec<u32>); 2] = [
            (
                vec![0; 12].into_iter().chain(vec![1; 6]).collect(),
                (0..12).chain(0..6).collect(),
                (0..12u32)
                    .flat_map(|i| [i + 1, 0, 0])
                    .chain((0..6u32).flat_map(|i| [i + 1, 0, 0]))
                    .collect(),
            ),
            (
                vec![0, 0, 0, 0, 1, 1, 0, 0],
                vec![12, 13, 14, 15, 6, 7, 16, 17],
                vec![
                    12, 1, 0, 12, 3, 0, 12, 5, 0, 12, 11, 0, 6, 1, 0, 6, 3, 0, 0, 0, 0, 12, 39, 0,
                ],
            ),
        ];
        for (slots, pos, meta) in steps {
            let n = slots.len();
            let furthest = *pos.iter().max().unwrap() as u64 + 1;
            let inputs = [
                draws.tensor(vec![n, heads as usize, dim as usize]),
                draws.tensor(vec![n, dim as usize]),
                draws.tensor(vec![n, 1, heads as usize]),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], pos),
                Tensor::u32(vec![n, 3], meta),
            ];
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let mut dev = Device::guess(&settings).pinned(pins.clone());
            dev.kept = layout;
            let plan = lower(
                &g,
                0,
                &[(Seqs, 4), (Rows, n as u64), (Context, furthest)],
                &dev,
            )
            .unwrap();
            assert!(has(&plan, "tree_indexer_metal"));
            let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
            let tag = format!(
                "tree h={heads} d={dim} {} {}",
                kv_form.name(),
                layout.name()
            );
            assert_close_scores(got.floats().unwrap(), want[0].floats().unwrap(), tol, &tag);
        }
    }
}

#[test]
fn tx_dispatch_on_metal4() {
    let mut m5 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    m5.limits.msl_bfloat = true;
    m5.limits.tensor_ops = true;
    let g = build_step_graph(8, 128, 131_072, true);
    let sizes = [(Seqs, 4), (Rows, 512), (Context, 131_072)];
    let entry = |dev: &Device, gr: &Graph, sz: &[(tessera_graph::DimName, u64)], k: &str| {
        let p = lower(gr, 0, sz, dev).unwrap();
        p.steps
            .iter()
            .find(|s| s.kernel.name() == k)
            .unwrap()
            .kernel
            .source()
            .entry()
            .to_string()
    };
    for (k_form, w_tx, w_qt) in [
        (
            BF16_FORM as &'static dyn Stored,
            "idx_tx_128_bf16",
            "idx_qt_128_bf16",
        ),
        (F16_FORM, "idx_tx_128_f16", "idx_qt_128_f16"),
        (FP8_FORM, "idx_tx_128_fp8", "idx_qt_128_fp8"),
    ] {
        let dev = Device::guess(&host())
            .on(m5.clone())
            .pinned(Pins::default().kept(k_form));
        assert_eq!(entry(&dev, &g, &sizes, "indexer_metal"), w_tx);
        let mut d = dev.clone();
        d.knobs.parse("indexer_metal:tx_min_rows=999999").unwrap();
        assert_eq!(entry(&d, &g, &sizes, "indexer_metal"), w_qt);
    }
    let gt = build_tree_idx_graph(8, 128, 256);
    let dev_t = Device::guess(&host())
        .on(m5)
        .pinned(Pins::default().kept(FP8_FORM));
    assert_eq!(
        entry(
            &dev_t,
            &gt,
            &[(Seqs, 4), (Rows, 16), (Context, 64)],
            "tree_indexer_metal"
        ),
        "tidx_tx_128_fp8"
    );
}

#[test]
fn indexer_metal_tx_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(733);
    let (f32f, bf, f16, fp8) = (
        F32_FORM as &dyn Stored,
        BF16_FORM as &dyn Stored,
        F16_FORM as &dyn Stored,
        FP8_FORM as &dyn Stored,
    );
    let (dn, pg) = (kept::DENSE as &dyn Layout, &kept::PAGED16 as &dyn Layout);
    let cases = [
        (4, 128, bf, fp8, dn, 1.5, "tile_keys=256"),
        (8, 128, bf, fp8, pg, 1.5, "tile_keys=256"),
        (8, 128, f32f, fp8, dn, 1.5, "tile_keys=512"),
        (8, 128, f16, fp8, pg, 1.5, "tile_keys=256"),
        (8, 128, bf, bf, pg, 0.5, "tile_keys=512"),
        (8, 128, f16, f16, dn, 0.5, "tile_keys=256"),
        (32, 128, bf, fp8, pg, 2.5, "tile_keys=256"),
        (64, 128, bf, bf, dn, 1.0, "tile_keys=256"),
        (8, 64, bf, bf, pg, 0.5, "tile_keys=256"),
    ];
    for &(heads, dim, act_form, kv_form, layout, tol, knob) in &cases {
        let g = build_step_graph_rows(heads, dim, 4096, 512, true);
        let mut pins = Pins::default().kept(kv_form);
        if act_form.name() != "f32" {
            pins = pins.activations(act_form);
        }
        let (mut store, mut runner) = (Store::default(), None);
        // Ragged multi-slot prefill and non-aligned tail rows.
        let steps: [&[(u32, u32, u32)]; 2] = [
            &[(0, 0, 260), (1, 0, 130)],
            &[(0, 260, 73), (1, 130, 35), (2, 0, 64)],
        ];
        for spec in steps {
            let (slots, pos) = rows(spec);
            let (inputs, n, furthest) = step_inputs(&mut draws, heads, dim, slots, pos);
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let mut dev = Device::guess(&settings)
                .favoring("indexer_metal")
                .pinned(pins.clone());
            dev.kept = layout;
            dev.knobs.parse(&format!("indexer_metal:{knob}")).unwrap();
            let plan = lower(
                &g,
                0,
                &[(Seqs, 4), (Rows, n as u64), (Context, furthest)],
                &dev,
            )
            .unwrap();
            let st = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "indexer_metal")
                .unwrap();
            if dev.platform.limits.tensor_ops {
                assert!(st.kernel.source().entry().starts_with("idx_tx"));
            }
            let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
            let tag = format!("tx h={heads} d={dim} {} {knob}", kv_form.name());
            assert_close_scores(got.floats().unwrap(), want[0].floats().unwrap(), tol, &tag);
        }
    }
}
