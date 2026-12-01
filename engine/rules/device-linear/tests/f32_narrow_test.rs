//! Selection and parity tests for narrow F32 GEMV/MM.

use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Hidden, Rows, Vocab};
use tessera_graph::{
    DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Op, Output, PathSeg, Port, Role, TensorType,
    Weight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, Limits, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};

fn f32_mm_graph(n: u64, k: u64) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(Rows, 2048),
        Dim::fixed(Hidden, k),
        Dim::fixed(Vocab, n),
    ]);
    let w_ty = TensorType::new([Vocab, Hidden], DType::F32);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let y_ty = TensorType::new([Rows, Vocab], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("fn_w".into())],
        ty: w_ty.clone(),
    });
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: x_ty.clone(),
        numerics: None,
    });
    g.nodes.push(Node {
        op: Op::Weight(0),
        args: vec![],
        ty: w_ty,
        numerics: None,
    });
    g.nodes.push(Node {
        op: Op::Matmul,
        args: vec![NodeId(0), NodeId(1)],
        ty: y_ty,
        numerics: None,
    });
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: x_ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: NodeId(2),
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
    Device::default().on(p).pinned(Pins::all(F32_FORM))
}

#[test]
fn f32_narrow_selection() {
    let g = f32_mm_graph(8, 12288);
    let dev = cuda_sm120();

    let dec = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(dec.steps.len(), 1);
    assert_eq!(dec.steps[0].kernel.name(), "fast_gemv_f32");

    for rows in [64u64, 2048] {
        let pf = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(pf.steps.len(), 1);
        assert_eq!(pf.steps[0].kernel.name(), "fast_mm_f32");
    }
}

#[test]
fn f32_narrow_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let mut rng = Noise(2026);
    for &(rows, n, k, want_kern) in &[
        (1usize, 8usize, 12288usize, "fast_gemv_f32"),
        (64, 8, 12288, "fast_mm_f32"),
        (16, 12, 1024, "fast_mm_f32"),
    ] {
        let g = f32_mm_graph(n as u64, k as u64);
        let probe = lower(&g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
        let platform = open(probe, &settings).unwrap().platform();
        let dev = Device::guess(&settings)
            .on(platform)
            .pinned(Pins::all(F32_FORM));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want_kern);

        let w = Tensor::f32(vec![n, k], (0..n * k).map(|_| rng.draw() * 0.1).collect());
        let x = Tensor::f32(
            vec![rows, k],
            (0..rows * k).map(|_| rng.draw() * 0.1).collect(),
        );
        let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let got = runner.run(&[x.view()]).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            diff < 1e-4,
            "{want_kern} {rows}x{n}x{k}: max_abs_diff={diff:.3e}"
        );

        let mut pins_bf = Pins::all(F32_FORM);
        pins_bf.activations = BF16_FORM;
        let dev_bf = Device::guess(&settings)
            .on(runner.platform())
            .pinned(pins_bf);
        let plan_bf = lower(&g, 0, &[(Rows, rows as u64)], &dev_bf).unwrap();
        assert!(plan_bf.steps.iter().any(|s| s.kernel.name() == want_kern));
    }
}
