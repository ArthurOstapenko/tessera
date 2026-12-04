//! Lowering selection and CUDA/ROCm GPU parity tests for fused `attn_res`.

mod common;

use tessera_cuda_kernels as _;
use tessera_kernels as _;
use tessera_rocm_kernels as _;

use common::{assert_entries, diff_cos, exec, fill_f32, live_platform, tuned};
use tessera_device::module_text;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Port, Role, Row,
    Stage, TensorType, View, Weight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::module;
use tessera_lower::{Device, Limits, Pins, Settings, explain, lower};
use tessera_testkit::Noise;
use tessera_testkit::graphs::push_node;

fn attn_res_graph(prev: u64, width: u64, queries: u64, rms_last: bool) -> Graph {
    let depth = prev + 1;
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    // An F32 type of rows by `tail`.
    let row_ty = |tail: &[u64]| {
        let mut dims = vec![DimExpr::from(Rows)];
        for &d in tail {
            dims.push(d.into());
        }
        TensorType::new(dims, DType::F32)
    };
    let reshape = |g: &mut Graph, arg: NodeId, tail: &[u64]| {
        let ty = row_ty(tail);
        let op = Op::View(View::Reshape(ty.shape.clone()));
        push_node(g, op, vec![arg], ty)
    };
    let row = |g: &mut Graph, stage: Stage, arg: NodeId, tail: &[u64]| {
        push_node(g, Op::Row(Row(vec![stage])), vec![arg], row_ty(tail))
    };
    let j_ty = row_ty(&[prev * width]);
    let p_ty = row_ty(&[width]);
    let q_ty = TensorType::new(vec![queries.into(), width.into()], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("q".into())],
        ty: q_ty.clone(),
    });
    let input = |port| Op::Input { entry: 0, port };
    let joined = push_node(&mut g, input(0), Vec::new(), j_ty.clone());
    let partial = push_node(&mut g, input(1), Vec::new(), p_ty.clone());
    let q = push_node(&mut g, Op::Weight(0), Vec::new(), q_ty);
    let last = if rms_last {
        row(&mut g, Stage::Rms { eps: 1e-6 }, partial, &[width])
    } else {
        partial
    };
    let u_prev = reshape(&mut g, joined, &[prev, width]);
    let concat = Op::View(View::Concat);
    let u_flat = push_node(
        &mut g,
        concat.clone(),
        vec![joined, last],
        row_ty(&[depth * width]),
    );
    let u = reshape(&mut g, u_flat, &[depth, width]);
    let s_prev = push_node(
        &mut g,
        Op::Matmul,
        vec![u_prev, q],
        row_ty(&[prev, queries]),
    );
    let s_prev_f = reshape(&mut g, s_prev, &[prev * queries]);
    let s_last = push_node(&mut g, Op::Matmul, vec![last, q], row_ty(&[queries]));
    let s_cat = push_node(
        &mut g,
        concat,
        vec![s_prev_f, s_last],
        row_ty(&[depth * queries]),
    );
    let s_3d = reshape(&mut g, s_cat, &[depth, queries]);
    let turn = Op::View(View::Permute(vec![0, 2, 1]));
    let s_t = push_node(&mut g, turn, vec![s_3d], row_ty(&[queries, depth]));
    let scale = (width as f32).sqrt().recip();
    let s_sc = row(&mut g, Stage::Scale(scale), s_t, &[queries, depth]);
    let wt = row(&mut g, Stage::Softmax, s_sc, &[queries, depth]);
    let out = if queries == 3 {
        let u4 = reshape(&mut g, u, &[1, depth, width]);
        let expand = Op::View(View::Expand {
            axis: 1,
            to: queries.into(),
        });
        let ue = push_node(&mut g, expand, vec![u4], row_ty(&[queries, depth, width]));
        push_node(&mut g, Op::Mix(2), vec![ue, wt], row_ty(&[queries, width]))
    } else {
        let w1 = reshape(&mut g, wt, &[depth]);
        push_node(&mut g, Op::Mix(1), vec![u, w1], p_ty.clone())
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
        let set = tuned(&dev, &["attn_res:warps=9"]);
        let same = lower(&g, 0, &[(Rows, m)], &set).unwrap();
        assert_eq!(
            same.steps[0].kernel.identity(),
            p.steps[0].kernel.identity()
        );
        // A rows entry holds for plans of 16 rows alone.
        let ranged = tuned(&dev, &["attn_res:warps=4,rows=16..32"]);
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
    assert_entries(src, &["attn_res_n1(", "attn_res_n3("]);
    check_selection(cuda_platform(), "attn_res_cuda");
}

#[test]
fn rocm_attn_res_selection() {
    let src = module_text(module("kernels/attn_res", tessera_lower::Backend::Rocm).unwrap());
    assert_entries(src, &["attn_res_n1(", "attn_res_n3("]);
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
    let probe = |s: &Settings| {
        let g = attn_res_graph(1, 256, 1, true);
        lower(&g, 0, &[(Rows, 1)], &Device::guess(s)).unwrap()
    };
    let Some((settings, platform)) = live_platform(backend, probe) else {
        return;
    };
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
        let j = fill_f32(vec![m as usize, (prev * width) as usize], 0.5, &mut rng);
        let p = fill_f32(vec![m as usize, width as usize], 0.5, &mut rng);
        let q_raw: Vec<f32> = (0..(queries * width) as usize)
            .map(|_| rng.draw() * 0.5)
            .collect();
        let q = Tensor::f32(
            vec![queries as usize, width as usize],
            q_form.roundtrip(&q_raw),
        );
        let want = run(&g, std::slice::from_ref(&q), 0, &[j.clone(), p.clone()]).unwrap();
        for tune in &tunes {
            let base = Device::guess(&settings)
                .on(platform.clone())
                .pinned(Pins::default().pin("q", q_form));
            let dev = tuned(&base, tune);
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
            let got = exec(plan, std::slice::from_ref(&q), &[&j, &p], &settings).remove(0);
            let (diff, cos) = diff_cos(got.floats().unwrap(), want[0].floats().unwrap());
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
