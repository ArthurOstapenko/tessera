//! Lowering and CUDA parity for narrow and multi MXFP8 GEMV.

use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Graph, Node, NodeId, Op, PathSeg, Row, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn proj_graph(ns: &[u64], k: u64, epi: u8) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![DimExpr::from(Rows), k.into()], DType::F32),
        }],
    );
    let outs: Vec<_> = ns
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let nm = if ns.len() == 1 {
                "proj".into()
            } else {
                format!("proj_{i}")
            };
            let w = Linear::of(m.weight(
                &[PathSeg::Field(nm)],
                TensorType::new(vec![n.into(), k.into()], DType::F32),
            ));
            x.matmul(&w)
        })
        .collect();
    let out = outs.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
    let mut g = m.finish([(Role::Logits, &out)]);
    let mut push = |stage| {
        let prev = g.entries[0].outputs[0].node;
        let ty = g.nodes[prev.0 as usize].ty.clone();
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op: Op::Row(Row(vec![stage])),
            args: vec![prev],
            ty,
            numerics: None,
        });
        g.entries[0].outputs[0].node = id;
    };
    if epi == 1 {
        push(Stage::Scale(0.5));
        push(Stage::Act(Act::Silu));
    } else if epi == 2 {
        push(Stage::Scale(0.25));
        push(Stage::Act(Act::Sigmoid));
        push(Stage::Scale(2.0));
    }
    g
}

fn pin_projs(count: usize, act: &'static dyn Stored, mx8: &'static dyn Stored) -> Pins {
    let mut pins = Pins::all(act);
    if count == 1 {
        return pins.pin("proj", mx8);
    }
    for idx in 0..count {
        let name = format!("proj_{idx}");
        pins = pins.pin(&name, mx8);
    }
    pins
}

fn lower_names(
    (arch, name, units, bw): (&str, &str, usize, f64),
    m: u64,
    ns: &[u64],
    k: u64,
    bf16: bool,
    epi: u8,
) -> Vec<String> {
    let g = proj_graph(ns, k, epi);
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act: &'static dyn Stored = if bf16 { BF16_FORM } else { F32_FORM };
    let mut plat = Platform::host(Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        ..Limits::assumed()
    });
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), arch.into(), name.into());
    (plat.units, plat.bandwidth) = (units, bw);
    let dev = Device::guess(&Settings::default())
        .on(plat)
        .pinned(pin_projs(ns.len(), act, mx8))
        .with_compute(if bf16 { Compute::Bf16 } else { Compute::Exact });
    lower(&g, 0, &[(Rows, m)], &dev)
        .expect("lower plan")
        .steps
        .iter()
        .map(|s| s.kernel.name().to_string())
        .collect()
}

#[test]
fn mxfp8_narrow_lower() {
    let sm120 = ("sm_120", "RTX PRO 6000", 188usize, 1792e9);
    let gb10 = ("sm_121", "GB10", 48usize, 273e9);

    for (n, k, bf16, epi) in [
        (256, 8192, true, 0),
        (256, 8192, false, 0),
        (256, 8192, true, 1),
        (256, 8192, false, 1),
        (256, 8192, false, 2),
        (512, 8192, true, 0),
        (128, 4096, true, 0),
    ] {
        let names = lower_names(sm120, 1, &[n], k, bf16, epi);
        assert!(
            names.iter().any(|s| s == "cuda_gemv_mxfp8_narrow"),
            "sm_120 1x{n}x{k} bf16={bf16} epi={epi} got {names:?}"
        );
    }

    let gb10_thin = lower_names(gb10, 1, &[64], 8192, true, 0);
    assert!(
        gb10_thin.iter().any(|s| s == "cuda_gemv_mxfp8_narrow"),
        "gb10 1x64x8192 got {gb10_thin:?}"
    );
    for epi in [0u8, 1] {
        let gb10_kv = lower_names(gb10, 1, &[256], 8192, epi == 0, epi);
        assert!(
            !gb10_kv.iter().any(|s| s == "lanes_mxfp8"),
            "gb10 epi={epi} got {gb10_kv:?}"
        );
    }

    for (tag, p) in [("sm_120", sm120), ("gb10", gb10)] {
        let wide = lower_names(p, 1, &[2048], 8192, true, 0);
        assert!(
            wide.iter().any(|s| s == "cuda_mxfp8_decode")
                && !wide.iter().any(|s| s == "cuda_gemv_mxfp8_narrow"),
            "{tag} wide {wide:?}"
        );
        let batch = lower_names(p, 2, &[256], 8192, true, 0);
        assert!(
            !batch.iter().any(|s| s == "cuda_gemv_mxfp8_narrow"),
            "{tag} batch {batch:?}"
        );
        for (ns, k, bf16) in [
            (&[2048u64, 256, 256][..], 8192u64, true),
            (&[2048u64, 256, 256][..], 8192u64, false),
            (&[1024u64, 1024][..], 4096u64, true),
        ] {
            let names = lower_names(p, 1, ns, k, bf16, 0);
            assert!(
                names.iter().any(|s| s == "cuda_gemv_mxfp8_multi"),
                "{tag} 1x{ns:?}x{k} got {names:?}"
            );
        }
        let tiny = lower_names(p, 1, &[128, 128], 8192, true, 0);
        assert!(
            !tiny.iter().any(|s| s == "cuda_gemv_mxfp8_multi"),
            "{tag} tiny {tiny:?}"
        );
    }
}

fn cuda_live() -> Option<Settings> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
}

fn check_parity(
    settings: &Settings,
    ns: &[usize],
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    epi: u8,
    want_kernel: &str,
) {
    let ns_u64: Vec<u64> = ns.iter().map(|&n| n as u64).collect();
    let g = proj_graph(&ns_u64, k as u64, epi);
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let x_form: &'static dyn Stored = if x_bf16 { BF16_FORM } else { F32_FORM };
    let y_form: &'static dyn Stored = if y_bf16 { BF16_FORM } else { F32_FORM };
    let pins = pin_projs(ns.len(), y_form, mx8).pin("forward.in.0", x_form);
    let dev = Device::guess(settings)
        .pinned(pins)
        .with_compute(if x_bf16 || y_bf16 {
            Compute::Bf16
        } else {
            Compute::Exact
        });
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower");
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names.contains(&want_kernel),
        "1x{ns:?}x{k} x_bf16={x_bf16} y_bf16={y_bf16} lowered to {names:?}"
    );

    let mut rng = Noise(1000 + ns[0] as u64 + k as u64 + ns.len() as u64);
    let weights: Vec<Tensor> = ns
        .iter()
        .map(|&n| {
            let raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.25).collect();
            Tensor::f32(vec![n, k], mx8.roundtrip(&raw))
        })
        .collect();
    let x_raw: Vec<f32> = (0..k).map(|_| rng.draw() * 0.5).collect();
    let x_t = Tensor::f32(vec![1, k], x_form.roundtrip(&x_raw));

    let expected = run(&g, &weights, 0, std::slice::from_ref(&x_t))
        .expect("interp")
        .remove(0)
        .floats()
        .expect("f32")
        .to_vec();

    let mut rt = open(plan, settings).expect("open");
    for (idx, w) in weights.iter().enumerate() {
        rt.load(idx as u32, w.view()).expect("load w");
    }
    let got = rt
        .run(&[x_t.view()])
        .expect("run")
        .remove(0)
        .floats()
        .expect("f32")
        .to_vec();

    let cos = cosine_f32(&expected, &got);
    let diff = max_abs_diff(&expected, &got);
    let tol = if y_bf16 { 0.15 } else { 1e-3 };
    assert!(
        cos > 0.9999 && diff <= tol,
        "1x{ns:?}x{k} x_bf16={x_bf16} y_bf16={y_bf16}: cos={cos:.6} diff={diff:e}"
    );
}

#[test]
fn narrow_knobs() {
    let mut plat = Platform::host(Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        ..Limits::assumed()
    });
    (plat.backend, plat.arch, plat.units, plat.bandwidth) =
        ("cuda".into(), "sm_120".into(), 188, 1792e9);
    let base = Device::guess(&Settings::default())
        .on(plat)
        .pinned(pin_projs(1, BF16_FORM, named("mxfp8").unwrap()))
        .with_compute(Compute::Bf16)
        .favoring("cuda_gemv_mxfp8_narrow");
    let has = |n, k, kv: Option<(&str, u64)>| {
        let mut dev = base.clone();
        if let Some((nm, v)) = kv {
            dev.knobs.set(nm, v).unwrap();
        }
        lower(&proj_graph(&[n], k, 0), 0, &[(Rows, 1)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_gemv_mxfp8_narrow")
    };
    assert!(!has(768, 8192, None) && has(768, 8192, Some(("mxfp8_narrow:max_narrow_n", 1024))));
    assert!(has(256, 2048, None) && !has(256, 2048, Some(("mxfp8_narrow:min_narrow_k", 4096))));
}

#[test]
fn mxfp8_narrow_parity() {
    let Some(settings) = cuda_live() else {
        return;
    };
    for (n, k, x_bf16, y_bf16, epi) in [
        (256, 8192, true, true, 0),
        (256, 8192, false, false, 0),
        (256, 8192, true, false, 1),
        (256, 8192, false, false, 1),
        (256, 8192, true, true, 2),
        (128, 2048, true, false, 0),
        (64, 4096, false, true, 0),
        (128, 16384, true, true, 0),
    ] {
        check_parity(
            &settings,
            &[n],
            k,
            x_bf16,
            y_bf16,
            epi,
            "cuda_gemv_mxfp8_narrow",
        );
    }
    for (ns, k, bf16) in [
        (&[2048usize, 256, 256][..], 8192usize, true),
        (&[2048usize, 256, 256][..], 8192usize, false),
        (&[512usize, 512][..], 4096usize, true),
        (&[512usize, 512][..], 4096usize, false),
    ] {
        check_parity(&settings, ns, k, bf16, bf16, 0, "cuda_gemv_mxfp8_multi");
    }
}
