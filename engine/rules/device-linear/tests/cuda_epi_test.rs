//! CUDA sigmoid/tanh and gated epilogue selection and GPU parity tests.

use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, Graph, Stage};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Platform, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, with_stage};
use tessera_testkit::{Noise, cosine_f32};

fn gated_graph(k: u64, n: u64, act: Act, gated: bool) -> Graph {
    let g = with_stage(
        linear(&[Dim::bounded(Rows, 2048)], k, n),
        Stage::Act(act),
        None,
    );
    if !gated {
        return g;
    }
    let out_ty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
    with_stage(g, Stage::Mul, Some(out_ty))
}

fn bf16_dev(platform: Platform) -> Device {
    Device::default()
        .on(platform)
        .pinned(Pins::default().pin("w", BF16_FORM))
}

#[test]
fn cuda_epi_selection() {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX PRO 6000".into(),
        units: 188,
        bandwidth: 1792e9,
        ..Platform::host(limits)
    };
    let dev = bf16_dev(cuda);
    for (k, n, m, act, gated, want) in [
        (2304u64, 3072u64, 1u64, Act::Sigmoid, true, "fast_gemv_bf16"),
        (1024, 64, 1, Act::Sigmoid, true, "fast_gemv_bf16"),
        (2304, 3072, 4, Act::Sigmoid, true, "fast_mm_bf16"),
        (2304, 3072, 64, Act::Sigmoid, true, "fast_mm_bf16"),
        (2304, 128, 1, Act::Sigmoid, false, "fast_gemv_bf16"),
        (2304, 128, 4, Act::Sigmoid, false, "fast_mm_bf16"),
        (2304, 128, 64, Act::Sigmoid, false, "fast_mm_bf16"),
        (256, 2304, 1, Act::Tanh, true, "fast_gemv_bf16"),
        (256, 2304, 1, Act::Tanh, false, "fast_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, true, "fast_mm_bf16"),
        (64, 2304, 64, Act::Tanh, false, "fast_mm_bf16"),
    ] {
        let g = gated_graph(k, n, act, gated);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names[0].starts_with(want),
            "k={k} n={n} m={m} {act:?} gated={gated}: got {names:?}"
        );
        assert!(
            !names.iter().any(|nm| nm.starts_with("map")),
            "k={k} n={n} m={m} {act:?} gated={gated}: unfused {names:?}"
        );
    }
}

#[test]
fn cuda_epi_gpu_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let probe = lower(
        &linear(&[Dim::bounded(Rows, 64)], 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let dev = bf16_dev(open(probe, &settings).unwrap().platform());
    let mut rng = Noise(0xC0DA_E110);
    for (k, n, m, act, gated) in [
        (2304u64, 3072u64, 1u64, Act::Sigmoid, true),
        (1024, 64, 1, Act::Sigmoid, true),
        (2304, 128, 1, Act::Sigmoid, false),
        (256, 512, 1, Act::Tanh, true),
        (256, 512, 1, Act::Tanh, false),
        (2304, 3072, 4, Act::Sigmoid, true),
        (2304, 128, 4, Act::Sigmoid, false),
        (2304, 24, 8, Act::Sigmoid, false),
        (256, 24, 8, Act::Sigmoid, false),
        (256, 512, 64, Act::Sigmoid, true),
        (2304, 128, 64, Act::Sigmoid, false),
        (64, 256, 4, Act::Tanh, true),
        (64, 256, 64, Act::Tanh, false),
    ] {
        let g = gated_graph(k, n, act, gated);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let w_f32: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
        let w_raw = BF16_FORM.pack(&w_f32);
        let w_dec = BF16_FORM.unpack_all(&w_raw);
        let x: Vec<f32> = (0..(m * k) as usize).map(|_| rng.draw() * 0.5).collect();
        let mut ins = vec![Tensor::f32(vec![m as usize, k as usize], x)];
        if gated {
            let o: Vec<f32> = (0..(m * n) as usize).map(|_| rng.draw() * 0.5).collect();
            ins.push(Tensor::f32(vec![m as usize, n as usize], o));
        }
        let ref_w = vec![Tensor::f32(vec![n as usize, k as usize], w_dec)];
        let want = run(&g, &ref_w, 0, &ins).unwrap();

        let mut exe = open(plan, &settings).unwrap();
        exe.load_weight(0, &Weight::Packed(BF16_FORM, w_raw))
            .unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = exe.run(&views).unwrap();
        let cos = cosine_f32(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos > 0.9999,
            "k={k} n={n} m={m} {act:?} gated={gated}: cos={cos}"
        );
    }
}
