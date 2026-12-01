//! Lowering selection and CUDA/ROCm GPU parity tests for fused `attn_res`.

use tessera_cuda_kernels as _;
use tessera_kernels as _;
use tessera_rocm_kernels as _;

use tessera_device::module_text;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port, Role,
    Row, Shape, Stage, TensorType, View, Weight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::module;
use tessera_lower::{Device, Limits, Pins, Settings, explain, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn push(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

fn attn_res_graph(prev: u64, width: u64, queries: u64, rms_last: bool) -> Graph {
    let depth = prev + 1;
    let rows = DimExpr::from(Rows);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let j_ty = TensorType::new(vec![rows.clone(), (prev * width).into()], DType::F32);
    let p_ty = TensorType::new(vec![rows.clone(), width.into()], DType::F32);
    let q_ty = TensorType::new(vec![queries.into(), width.into()], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("q".into())],
        ty: q_ty.clone(),
    });
    let joined = push(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        Vec::new(),
        j_ty.clone(),
    );
    let partial = push(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        Vec::new(),
        p_ty.clone(),
    );
    let q = push(&mut g, Op::Weight(0), Vec::new(), q_ty);
    let last = if rms_last {
        push(
            &mut g,
            Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
            vec![partial],
            p_ty.clone(),
        )
    } else {
        partial
    };
    let u_prev = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            rows.clone(),
            prev.into(),
            width.into(),
        ]))),
        vec![joined],
        TensorType::new(vec![rows.clone(), prev.into(), width.into()], DType::F32),
    );
    let u_flat = push(
        &mut g,
        Op::View(View::Concat),
        vec![joined, last],
        TensorType::new(vec![rows.clone(), (depth * width).into()], DType::F32),
    );
    let u = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            rows.clone(),
            depth.into(),
            width.into(),
        ]))),
        vec![u_flat],
        TensorType::new(vec![rows.clone(), depth.into(), width.into()], DType::F32),
    );
    let s_prev = push(
        &mut g,
        Op::Matmul,
        vec![u_prev, q],
        TensorType::new(vec![rows.clone(), prev.into(), queries.into()], DType::F32),
    );
    let s_prev_f = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            rows.clone(),
            (prev * queries).into(),
        ]))),
        vec![s_prev],
        TensorType::new(vec![rows.clone(), (prev * queries).into()], DType::F32),
    );
    let s_last = push(
        &mut g,
        Op::Matmul,
        vec![last, q],
        TensorType::new(vec![rows.clone(), queries.into()], DType::F32),
    );
    let s_cat = push(
        &mut g,
        Op::View(View::Concat),
        vec![s_prev_f, s_last],
        TensorType::new(vec![rows.clone(), (depth * queries).into()], DType::F32),
    );
    let s_3d = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            rows.clone(),
            depth.into(),
            queries.into(),
        ]))),
        vec![s_cat],
        TensorType::new(vec![rows.clone(), depth.into(), queries.into()], DType::F32),
    );
    let s_t = push(
        &mut g,
        Op::View(View::Permute(vec![0, 2, 1])),
        vec![s_3d],
        TensorType::new(vec![rows.clone(), queries.into(), depth.into()], DType::F32),
    );
    let scale = (width as f32).sqrt().recip();
    let s_sc = push(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(scale)])),
        vec![s_t],
        TensorType::new(vec![rows.clone(), queries.into(), depth.into()], DType::F32),
    );
    let wt = push(
        &mut g,
        Op::Row(Row(vec![Stage::Softmax])),
        vec![s_sc],
        TensorType::new(vec![rows.clone(), queries.into(), depth.into()], DType::F32),
    );
    let out = if queries == 3 {
        let u4 = push(
            &mut g,
            Op::View(View::Reshape(Shape(vec![
                rows.clone(),
                1u64.into(),
                depth.into(),
                width.into(),
            ]))),
            vec![u],
            TensorType::new(
                vec![rows.clone(), 1u64.into(), depth.into(), width.into()],
                DType::F32,
            ),
        );
        let ue = push(
            &mut g,
            Op::View(View::Expand {
                axis: 1,
                to: queries.into(),
            }),
            vec![u4],
            TensorType::new(
                vec![rows.clone(), queries.into(), depth.into(), width.into()],
                DType::F32,
            ),
        );
        push(
            &mut g,
            Op::Mix(2),
            vec![ue, wt],
            TensorType::new(vec![rows.clone(), queries.into(), width.into()], DType::F32),
        )
    } else {
        let w1 = push(
            &mut g,
            Op::View(View::Reshape(Shape(vec![rows.clone(), depth.into()]))),
            vec![wt],
            TensorType::new(vec![rows.clone(), depth.into()], DType::F32),
        );
        push(&mut g, Op::Mix(1), vec![u, w1], p_ty.clone())
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![
            Port {
                role: Role::Logits,
                ty: j_ty,
            },
            Port {
                role: Role::Logits,
                ty: p_ty,
            },
        ],
        outputs: vec![Output {
            node: out,
            role: Role::Logits,
        }],
    });
    g
}

fn rocm_platform(lanes: usize) -> Platform {
    Platform::new(Asked {
        backend: "rocm",
        arch: if lanes == 32 { "gfx1151" } else { "gfx942" }.into(),
        name: "AMD Test".into(),
        driver: String::new(),
        limits: Limits {
            lanes,
            group_bytes: 64 * 1024,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 256e9,
        integrated: true,
        memory: 112 << 30,
    })
}

fn cuda_platform() -> Platform {
    Platform::new(Asked {
        backend: "cuda",
        arch: "sm_120".into(),
        name: "NVIDIA RTX PRO 6000".into(),
        driver: String::new(),
        limits: Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        },
        units: 188,
        bandwidth: 1792e9,
        integrated: false,
        memory: 96 << 30,
    })
}

fn check_selection(platform: Platform, prefix: &str) {
    for (q_form, rms_last, queries, prev, width, m) in [
        (BF16_FORM, true, 1u64, 4u64, 2304u64, 1u64),
        (BF16_FORM, true, 3, 6, 2304, 4),
        (F32_FORM, false, 1, 1, 2304, 1),
        (F32_FORM, true, 3, 3, 3072, 16),
    ] {
        let g = attn_res_graph(prev, width, queries, rms_last);
        let dev = Device::guess(&Settings::default())
            .on(platform.clone())
            .pinned(Pins::default().pin("q", q_form));
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let want = if queries == 3 {
            format!("{prefix}_n3")
        } else {
            prefix.to_string()
        };
        assert_eq!(
            p.steps.len(),
            1,
            "expected 1 fused step, got {:?}",
            p.steps.len()
        );
        assert_eq!(p.steps[0].kernel.name(), want);
        assert!(!explain(&g, 0, &[(Rows, m)], &dev).unwrap().has_fallbacks());
        let mut set = dev.clone();
        set.knobs.parse("attn_res:warps=9").unwrap();
        let same = lower(&g, 0, &[(Rows, m)], &set).unwrap();
        assert_eq!(
            same.steps[0].kernel.identity(),
            p.steps[0].kernel.identity()
        );
        // A rows entry holds for plans of 16 rows alone.
        let mut ranged = dev.clone();
        ranged.knobs.parse("attn_res:warps=4,rows=16..32").unwrap();
        let ranged = lower(&g, 0, &[(Rows, m)], &ranged).unwrap();
        let kept = ranged.steps[0].kernel.identity() == p.steps[0].kernel.identity();
        assert_eq!(kept, m < 16, "rows={m}");
        // The sm_100 entry reaches the CUDA text alone.
        let mut chip = dev.clone();
        chip.platform.arch = "sm_100".into();
        let chip = lower(&g, 0, &[(Rows, m)], &chip).unwrap();
        let kept = chip.steps[0].kernel.identity() == p.steps[0].kernel.identity();
        assert_eq!(kept, prefix != "attn_res_cuda", "{want}");
    }
}

#[test]
fn cuda_attn_res_selection() {
    let src = module_text(module("kernels/attn_res", tessera_lower::Backend::Cuda).unwrap());
    assert!(src.contains("attn_res_n1("));
    assert!(src.contains("attn_res_n3("));
    check_selection(cuda_platform(), "attn_res_cuda");
}

#[test]
fn rocm_attn_res_selection() {
    let src = module_text(module("kernels/attn_res", tessera_lower::Backend::Rocm).unwrap());
    assert!(src.contains("attn_res_n1("));
    assert!(src.contains("attn_res_n3("));
    check_selection(rocm_platform(32), "attn_res_rocm");
    // Wave64 CDNA skips wave32 ROCm rule.
    let cdna_dev = Device::default()
        .on(rocm_platform(64))
        .pinned(Pins::default().pin("q", BF16_FORM));
    let cdna = lower(
        &attn_res_graph(4, 2304, 1, true),
        0,
        &[(Rows, 1)],
        &cdna_dev,
    );
    assert!(!matches!(
        cdna,
        Ok(p) if p.steps.iter().any(|s| s.kernel.name().starts_with("attn_res_rocm"))
    ));
}

fn check_gpu_parity(backend: Backend, prefix: &str) {
    if picked() != Some(backend) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(backend)) else {
        return;
    };
    let probe_g = attn_res_graph(1, 256, 1, true);
    let probe = lower(&probe_g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    if platform.limits.lanes != 32 {
        return;
    }
    let named = tessera_lower::Backend::named(backend.name()).unwrap();
    let file = module("kernels/attn_res", named).unwrap();
    let tunes = file.sweep();
    let mut rng = Noise(1337);
    let mut cases = vec![
        (BF16_FORM, true, 1u64, 4u64, 2304u64, 1u64),
        (BF16_FORM, true, 3, 6, 2304, 1),
        (BF16_FORM, true, 1, 5, 2304, 4),
        (BF16_FORM, true, 3, 6, 2304, 4),
        (F32_FORM, false, 1, 2, 2304, 4),
        (F32_FORM, true, 1, 3, 3072, 16),
        (BF16_FORM, true, 3, 4, 3072, 8),
    ];
    // Each rows test runs at its first and last rows.
    for m in file.row_ends() {
        cases.push((BF16_FORM, true, 1, 4, 2304, m));
    }
    for (q_form, rms_last, queries, prev, width, m) in cases {
        let g = attn_res_graph(prev, width, queries, rms_last);
        let j = Tensor::f32(
            vec![m as usize, (prev * width) as usize],
            (0..(m * prev * width) as usize)
                .map(|_| rng.draw() * 0.5)
                .collect(),
        );
        let p = Tensor::f32(
            vec![m as usize, width as usize],
            (0..(m * width) as usize)
                .map(|_| rng.draw() * 0.5)
                .collect(),
        );
        let q_raw: Vec<f32> = (0..(queries * width) as usize)
            .map(|_| rng.draw() * 0.5)
            .collect();
        let q = Tensor::f32(
            vec![queries as usize, width as usize],
            q_form.roundtrip(&q_raw),
        );
        let want = run(&g, std::slice::from_ref(&q), 0, &[j.clone(), p.clone()]).unwrap();
        for tune in &tunes {
            let mut dev = Device::guess(&settings)
                .on(platform.clone())
                .pinned(Pins::default().pin("q", q_form));
            for knob in tune {
                dev.knobs.parse(knob).unwrap();
            }
            let warps = dev.knobs.get("attn_res", "warps");
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1);
            assert!(plan.steps[0].kernel.name().starts_with(prefix));
            let shape = plan.steps[0].launches()[0].shape;
            let threads = match shape {
                tessera_lower::Shape::Grid { threads, .. } => threads,
                _ => 0,
            };
            assert!(
                warps.is_none_or(|w| threads == w * 32),
                "{tune:?}: {threads} threads"
            );
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, q.view()).unwrap();
            let got = runner.run(&[j.view(), p.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                cos >= 0.999999 && diff < 1e-4,
                "{tune:?} q={queries} prev={prev} w={width} m={m} rms={rms_last}: cos={cos} diff={diff}"
            );
        }
    }
}

#[test]
fn cuda_attn_res_parity() {
    check_gpu_parity(Backend::Cuda, "attn_res_cuda");
}

#[test]
fn rocm_attn_res_parity() {
    check_gpu_parity(Backend::Rocm, "attn_res_rocm");
}
