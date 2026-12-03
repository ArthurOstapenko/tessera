//! Tests for ReLU^2-fused MXFP8 decode GEMV rule.

use tessera_cuda_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph, Node, NodeId, Op, Row, Stage};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Limits, Pins, Platform, Shape, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::linear;
use tessera_testkit::{Noise, max_abs_diff};

fn spark_dev(pins: Pins) -> Device {
    let mut plat = Platform::host(Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    });
    plat.backend = "cuda".into();
    plat.arch = "sm_121a".into();
    plat.name = "NVIDIA GB10".into();
    plat.units = 48;
    plat.bandwidth = 273e9;
    plat.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    Device::default().on(plat).pinned(pins)
}

fn bf16_linear(max_rows: u64, k: u64, n: u64) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, max_rows)], k, n);
    g.entries[0].inputs[0].ty.dtype = DType::Bf16;
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 0, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    g
}

fn add_relu2(g: &mut Graph) -> (NodeId, NodeId) {
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let relu = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Act(Act::Relu)])),
        args: vec![mat],
        ty: ty.clone(),
        numerics: None,
    });
    let sq = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Mul])),
        args: vec![relu, relu],
        ty,
        numerics: None,
    });
    g.entries[0].outputs[0].node = sq;
    (relu, sq)
}

fn source_text(step: &tessera_lower::Step) -> (&'static str, &'static str) {
    let Source::Fixed { text, entry, .. } = step.kernel.source() else {
        panic!("expected fixed source, got {}", step.kernel.name());
    };
    let src = text
        .0
        .into_iter()
        .find(|s| !s.is_empty())
        .expect("cuda source");
    (entry, src)
}

#[test]
fn decode_mxfp8_relu2() {
    let form = named("mxfp8").expect("mxfp8 form");
    for bf16 in [false, true] {
        let mut g = if bf16 {
            bf16_linear(64, 8192, 8192)
        } else {
            linear(&[Dim::bounded(Rows, 64)], 8192, 8192)
        };
        add_relu2(&mut g);
        let mut pins = Pins::default().pin("w", form);
        if bf16 {
            pins = pins.outputs(BF16_FORM);
        }
        let plan = lower(&g, 0, &[(Rows, 1)], &spark_dev(pins)).expect("lowers");
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        assert_eq!(source_text(&plan.steps[0]).0, "tessera_gemv_mxfp8_relu2");
        assert_eq!(
            plan.steps[0].kernel.shape(),
            Some(Shape::Grid {
                across: 8192 / 8,
                down: 1,
                threads: 256,
            })
        );
    }
}

#[test]
fn decode_mid_bf16() {
    let form = named("mxfp8").expect("mxfp8 form");
    let mid_pins = Pins::default()
        .pin("w", form)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let mut g = bf16_linear(64, 8192, 8192);
    add_relu2(&mut g);
    let p_mid = lower(&g, 0, &[(Rows, 1)], &spark_dev(mid_pins)).expect("mid bf16 lowers");
    assert_eq!(p_mid.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
    assert!(
        source_text(&p_mid.steps[0])
            .1
            .contains("#define MID_BF16 1")
    );

    let p_f32_mid = lower(
        &g,
        0,
        &[(Rows, 1)],
        &spark_dev(Pins::default().pin("w", form).outputs(BF16_FORM)),
    )
    .expect("f32 mid lowers");
    assert_eq!(p_f32_mid.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
    assert!(
        !source_text(&p_f32_mid.steps[0])
            .1
            .contains("#define MID_BF16 1")
    );
}

#[test]
fn decode_relu2_shared() {
    let form = named("mxfp8").expect("mxfp8 form");
    let mut g = linear(&[Dim::bounded(Rows, 64)], 8192, 8192);
    let (relu, sq) = add_relu2(&mut g);
    let out0 = g.entries[0].outputs[0].clone();
    g.entries[0]
        .outputs
        .push(tessera_graph::Output { node: relu, ..out0 });
    assert_eq!(g.entries[0].outputs[0].node, sq);
    let plan = lower(
        &g,
        0,
        &[(Rows, 1)],
        &spark_dev(Pins::default().pin("w", form)),
    )
    .expect("lowers");
    assert!(
        plan.steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gemv_mxfp8_relu2")
    );
}

#[test]
fn decode_cuda_parity() {
    // 1 + 1/256 rounds to 1.0 in BF16.
    let probe = 1.0f32 + 1.0 / 256.0;
    assert_eq!(BF16_FORM.roundtrip(&[probe])[0], 1.0);
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let form = named("mxfp8").expect("mxfp8 form");
    for (k, n) in [
        (2048usize, 1024usize),
        (2304, 1024),
        (2048, 256),
        (2304, 256),
    ] {
        let mut g = linear(&[Dim::bounded(Rows, 64)], k as u64, n as u64);
        add_relu2(&mut g);
        let mut x_raw = vec![0.0f32; k];
        x_raw[0] = 1.0;
        x_raw[32] = 1.0 / 256.0;
        let mut w_raw = vec![0.0f32; n * k];
        w_raw[0] = 1.0;
        w_raw[32] = 1.0;
        w_raw[k] = -1.0;
        let mut rng = Noise(17 + n as u64);
        for row in 2..n {
            for col in 0..k {
                w_raw[row * k + col] = rng.draw() * 0.25;
            }
        }
        let w_t = Tensor::f32(vec![n, k], form.roundtrip(&w_raw));
        let x_f32 = Tensor::f32(vec![1, k], F32_FORM.roundtrip(&x_raw));
        let x_bf16 = Tensor::from_bytes(vec![1, k], DType::Bf16, &BF16_FORM.pack(&x_raw));

        // BF16 intermediate rounding preserves bf16(1 + 1/256)^2 == 1.0.
        let mut g_bf = bf16_linear(64, k as u64, n as u64);
        add_relu2(&mut g_bf);
        let dev_bf = Device::guess(&settings).pinned(
            Pins::default()
                .pin("w", form)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
        );
        let plan_bf = lower(&g_bf, 0, &[(Rows, 1)], &dev_bf).expect("lower bf16");
        assert_eq!(plan_bf.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let mut r_bf = open(plan_bf, &settings).expect("open bf16");
        r_bf.load(0, w_t.view()).expect("load w");
        let got_bf = r_bf.run(&[x_bf16.view()]).expect("run bf16").remove(0);
        let bf = got_bf.view().to_f32().unwrap();
        assert_eq!(bf[0], 1.0, "bf16 mid rounding failed");
        assert_eq!(bf[1], 0.0, "negative relu failed");

        // F32 path matches interpreter directly.
        let ref_out = run(
            &g,
            std::slice::from_ref(&w_t),
            0,
            std::slice::from_ref(&x_f32),
        )
        .expect("interp")
        .remove(0);
        let dev_f = Device::guess(&settings).pinned(Pins::default().pin("w", form));
        let plan_f = lower(&g, 0, &[(Rows, 1)], &dev_f).expect("lower f32");
        assert_eq!(plan_f.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let mut r_f = open(plan_f, &settings).expect("open f32");
        r_f.load(0, w_t.view()).expect("load w");
        let got_f = r_f.run(&[x_f32.view()]).expect("run f32").remove(0);
        let diff = max_abs_diff(ref_out.floats().unwrap(), got_f.floats().unwrap());
        assert!(diff <= 1e-4, "f32 parity mismatch: {diff:e}");
    }
}

#[test]
fn relu2_scale_finite() {
    let form = named("mxfp8").expect("mxfp8 form");
    let w_val = 2.0f32.powi(-96);
    let x_val = 2.0f32.powi(125);
    let want = 2.0f32.powi(58);
    // Tiny weight times huge activation stays finite when pre-scaled.
    assert_eq!(form.roundtrip(&[w_val; 32])[0], w_val);
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let (k, n) = (2048usize, 1024usize);
    let mut w_raw = vec![0.0f32; n * k];
    w_raw[0] = w_val;
    let mut x_raw = vec![0.0f32; k];
    x_raw[0] = x_val;
    let w_t = Tensor::f32(vec![n, k], form.roundtrip(&w_raw));

    for bf16 in [false, true] {
        let mut g = if bf16 {
            bf16_linear(64, k as u64, n as u64)
        } else {
            linear(&[Dim::bounded(Rows, 64)], k as u64, n as u64)
        };
        add_relu2(&mut g);
        let mut pins = Pins::default().pin("w", form);
        if bf16 {
            pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
        }
        let dev = Device::guess(&settings)
            .pinned(pins)
            .favoring("fast_gemv_mxfp8_relu2");
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower");
        assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let x_in = if bf16 {
            Tensor::from_bytes(vec![1, k], DType::Bf16, &BF16_FORM.pack(&x_raw))
        } else {
            Tensor::f32(vec![1, k], x_raw.clone())
        };
        let mut rt = open(plan, &settings).expect("open");
        rt.load(0, w_t.view()).expect("load w");
        let got = rt
            .run(&[x_in.view()])
            .expect("run")
            .remove(0)
            .view()
            .to_f32()
            .expect("to_f32");
        assert_eq!(got[0], want, "bf16={bf16}: got={}", got[0]);
    }
}
