//! Lowering and CUDA parity tests for small-batch MXFP8 matmul.

use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph, Node, NodeId, Op, Port, Role, Row, Stage};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Limits, Pins, Platform, Site, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, cosine_f32};

fn mxfp8_graph(rows: &[Dim], k: u64, n: u64, mode: u8, x_bf16: bool) -> Graph {
    let mut g = linear(rows, k, n);
    if x_bf16 {
        g.entries[0].inputs[0].ty.dtype = DType::Bf16;
        for node in &mut g.nodes {
            if matches!(node.op, Op::Input { port: 0, .. }) {
                node.ty.dtype = DType::Bf16;
            }
        }
    }
    if mode == 0 {
        return g;
    }
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let push = |g: &mut Graph, op: Op, args: Vec<NodeId>| {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty: ty.clone(),
            numerics: None,
        });
        id
    };
    let port = g.entries[0].inputs.len() as u32;
    g.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: ty.clone(),
    });
    let rhs = push(&mut g, Op::Input { entry: 0, port }, vec![]);
    let out = match mode {
        1 => push(&mut g, Op::Row(Row(vec![Stage::Add])), vec![mat, rhs]),
        3 => {
            let act = push(&mut g, Op::Row(Row(vec![Stage::Act(Act::Silu)])), vec![mat]);
            push(&mut g, Op::Row(Row(vec![Stage::Mul])), vec![act, rhs])
        }
        _ => panic!("unsupported epilogue mode {mode}"),
    };
    g.entries[0].outputs[0].node = out;
    g
}

#[test]
fn mxfp8_small_batch_smem() {
    let rows = [Dim::bounded(Rows, 64)];
    let form = named("mxfp8").expect("mxfp8 form");
    let limits = Limits {
        group_bytes: 48 * 1024,
        ..Limits::assumed()
    };
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(limits)
    };
    let dev = Device::default().on(cuda).pinned(Pins::all(form));
    for (k, n, m, want) in [
        (1024, 4096, 8, "tessera_mm_mxfp8_r8"),
        (2048, 576, 8, "tessera_mm_mxfp8_r8_sk"),
        (1024, 4096, 16, "tessera_mm_mxfp8_r16"),
        (2048, 576, 16, "tessera_mm_mxfp8_r16_sk"),
    ] {
        let plan = lower(&linear(&rows, k, n), 0, &[(Rows, m)], &dev).unwrap();
        let step = &plan.steps[0];
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("fixed source");
        };
        assert_eq!(entry, want);
        assert_eq!(step.kernel.needs().group_bytes, 4 * 32 * 17 * 4);
    }
}

#[test]
fn cuda_mxfp8_mm_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];
    let probe = lower(
        &linear(&rows, 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let mut rng = Noise(0xC0DA_8F08);
    let form = named("mxfp8").unwrap();
    let cases: &[(u64, u64, u64, u8, bool, bool, &str)] = &[
        (1024, 4096, 5, 0, false, false, "tessera_mm_mxfp8_r8"),
        (1024, 4096, 8, 1, true, true, "tessera_mm_mxfp8_r8"),
        (1024, 4096, 8, 3, true, false, "tessera_mm_mxfp8_r8"),
        (2048, 576, 4, 0, false, false, "tessera_mm_mxfp8_r8_sk"),
        (1024, 4096, 13, 0, false, false, "tessera_mm_mxfp8_r16"),
        (1024, 4096, 16, 1, true, true, "tessera_mm_mxfp8_r16"),
        (2048, 576, 11, 0, true, true, "tessera_mm_mxfp8_r16_sk"),
        (6144, 576, 4, 0, true, true, "tessera_mm_mxfp8_r8_sk"),
    ];
    for &(k, n, m, mode, x_bf16, y_bf16, want_entry) in cases {
        let base_g = mxfp8_graph(&rows, k, n, mode, false);
        let g = mxfp8_graph(&rows, k, n, mode, x_bf16);
        let mut pins = Pins::all(form);
        if y_bf16 {
            pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
        }
        let dev = Device::default().on(platform.clone()).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
            panic!("fixed source");
        };
        assert_eq!(entry, want_entry);
        let x_vals: Vec<f32> = (0..(m * k) as usize).map(|_| rng.draw() * 0.5).collect();
        let x_shape = vec![m as usize, k as usize];
        let (x_ref, x_gpu) = if x_bf16 {
            (
                Tensor::f32(x_shape.clone(), BF16_FORM.roundtrip(&x_vals)),
                Tensor::from_bytes(x_shape, DType::Bf16, &BF16_FORM.pack(&x_vals)),
            )
        } else {
            let t = Tensor::f32(x_shape, x_vals);
            (t.clone(), t)
        };
        let mut ref_ins = vec![x_ref];
        let mut ins = vec![x_gpu];
        if mode != 0 {
            let rhs = Tensor::f32(
                vec![m as usize, n as usize],
                (0..(m * n) as usize).map(|_| rng.draw() * 0.5).collect(),
            );
            ref_ins.push(rhs.clone());
            ins.push(rhs);
        }
        let raw: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
        let want = run(&base_g, std::slice::from_ref(&w), 0, &ref_ins).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let want_v = if y_bf16 {
            BF16_FORM.roundtrip(want[0].floats().unwrap())
        } else {
            want[0].floats().unwrap().to_vec()
        };
        let cos = cosine_f32(got.floats().unwrap(), &want_v);
        assert!(
            cos >= 0.995,
            "mxfp8 {m}x{n}x{k} mode={mode} x_bf16={x_bf16} y_bf16={y_bf16}: cos={cos}"
        );
    }
}
