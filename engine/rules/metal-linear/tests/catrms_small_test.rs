use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_graph::Act;
use tessera_graph::DimName::{self, Ffn, Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Limits, Pins, Platform, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{DType, Dim, EntryKind, Graph, Linear, Model, Port, Role, TensorType, Weights};

const KERNEL: &str = "tiled_metal_cat_rms_bf16";

#[derive(Weights)]
struct CatW {
    #[shape(Hidden, Ffn)]
    w: Linear,
}

fn fill(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| draws.draw()).collect())
}

fn cat_rms_graph(ka: u64, kb: u64, n: u64, slots_n: u64, eps: f32, post: u32) -> Graph {
    let left = DimName::named("Left");
    let right = DimName::named("Right");
    let slots = DimName::named("Slots");
    let mut dims = vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(left, ka),
        Dim::fixed(right, kb),
        Dim::fixed(Hidden, ka + kb),
        Dim::fixed(Ffn, n),
    ];
    if slots_n > 1 {
        dims.push(Dim::fixed(slots, slots_n));
    }
    let m = Model::new(dims);
    let w: CatW = tessera_trace::declare(&m);
    let (ta, tb) = if slots_n > 1 {
        (
            TensorType::new([Rows, slots, left], DType::F32),
            TensorType::new([Rows, slots, right], DType::F32),
        )
    } else {
        (
            TensorType::new([Rows, left], DType::F32),
            TensorType::new([Rows, right], DType::F32),
        )
    };
    let [aa, bb] = m.entry(
        EntryKind::Forward,
        [ta, tb].map(|ty| Port {
            role: Role::Logits,
            ty,
        }),
    );
    let (a, b) = if slots_n > 1 {
        (
            aa.slice(1, 0u64, 1u64).reshape([Rows, left]),
            bb.slice(1, 1u64, 1u64).reshape([Rows, right]),
        )
    } else {
        (aa, bb)
    };
    let cat = a.rms(eps).concat(&b.rms(eps));
    let raw = cat.matmul(&w.w);
    let out = match post {
        1 => raw.act(Act::Tanh),
        2 => raw.act(Act::Sigmoid),
        _ => raw,
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn small_catrms_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let dev = Device::guess(&settings)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    if dev.platform.backend != "metal" || !dev.platform.limits.msl_bfloat {
        return;
    }
    let mut draws = Noise(509);
    for (m_rows, n_cols, slots_n, post, expect_entry) in [
        (1u64, 64u64, 1u64, 0u32, "tiled_metal_catrms_small_128"),
        (2, 64, 24, 1, "tiled_metal_catrms_small_128"),
        (4, 64, 1, 2, "tiled_metal_catrms_small_64"),
        (4, 64, 24, 0, "tiled_metal_catrms_small_64"),
        (8, 64, 24, 1, "tiled_metal_catrms_small_64"),
        (16, 64, 24, 0, "tiled_metal_catrms_small_64"),
        (4, 128, 1, 0, "tiled_metal_catrms_small_64"),
    ] {
        let (ka, kb) = (256u64, 192u64);
        let g = cat_rms_graph(ka, kb, n_cols, slots_n, 1e-6, post);
        let plan = lower(&g, 0, &[(Rows, m_rows)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1, "m={m_rows} n={n_cols} slots={slots_n}");
        assert_eq!(plan.steps[0].kernel.name(), KERNEL);
        assert_eq!(plan.steps[0].kernel.source().entry(), expect_entry);

        let w = fill(vec![n_cols as usize, (ka + kb) as usize], &mut draws);
        let wt = [Tensor::f32(
            w.shape.clone(),
            BF16_FORM.roundtrip(w.floats().unwrap()),
        )];
        let sa = if slots_n > 1 {
            vec![m_rows as usize, slots_n as usize, ka as usize]
        } else {
            vec![m_rows as usize, ka as usize]
        };
        let sb = if slots_n > 1 {
            vec![m_rows as usize, slots_n as usize, kb as usize]
        } else {
            vec![m_rows as usize, kb as usize]
        };
        let inps = vec![fill(sa, &mut draws), fill(sb, &mut draws)];
        let want = run(&g, &wt, 0, &inps).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, wt[0].view()).unwrap();
        let views: Vec<_> = inps.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 1e-2, "m={m_rows} n={n_cols} post={post} off={off:e}");
    }
}

#[test]
fn small_catrms_extreme() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let dev = Device::guess(&settings)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    if dev.platform.backend != "metal" || !dev.platform.limits.msl_bfloat {
        return;
    }
    let mut draws = Noise(733);
    // Scale-invariance across f32 sq overflow (1e25) and underflow (1e-25).
    let g = cat_rms_graph(128, 128, 64, 1, 0.0, 0);
    let plan = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].kernel.name(), KERNEL);
    let w = fill(vec![64, 256], &mut draws);
    let wt = [Tensor::f32(
        w.shape.clone(),
        BF16_FORM.roundtrip(w.floats().unwrap()),
    )];
    let a_raw = fill(vec![4, 128], &mut draws);
    let b_raw = fill(vec![4, 128], &mut draws);
    let want = run(&g, &wt, 0, &[a_raw.clone(), b_raw.clone()]).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    runner.load(0, wt[0].view()).unwrap();
    for scale in [1e25f32, 1e-25f32] {
        let inps = [
            Tensor::f32(
                vec![4, 128],
                a_raw.floats().unwrap().iter().map(|v| v * scale).collect(),
            ),
            Tensor::f32(
                vec![4, 128],
                b_raw.floats().unwrap().iter().map(|v| v * scale).collect(),
            ),
        ];
        let views: Vec<_> = inps.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 1e-2, "scale={scale:e} off={off:e}");
    }
    // Raw dot overflow with finite normalized result.
    let g2 = cat_rms_graph(64, 64, 64, 1, 1e-6, 0);
    let p2 = lower(&g2, 0, &[(Rows, 4)], &dev).unwrap();
    assert_eq!(p2.steps.len(), 1);
    assert_eq!(p2.steps[0].kernel.name(), KERNEL);
    let av = Tensor::f32(vec![4, 64], vec![2.0f32.powi(32); 4 * 64]);
    let bv = Tensor::f32(vec![4, 64], vec![0.0f32; 4 * 64]);
    let wv = Tensor::f32(vec![64, 128], vec![2.0f32.powi(92); 64 * 128]);
    let want2 = run(&g2, std::slice::from_ref(&wv), 0, &[av.clone(), bv.clone()]).unwrap();
    let mut r2 = open(p2, &settings).unwrap();
    r2.load(0, wv.view()).unwrap();
    let got2 = r2.run(&[av.view(), bv.view()]).unwrap().remove(0);
    for (&gv, &wv) in got2
        .floats()
        .unwrap()
        .iter()
        .zip(want2[0].floats().unwrap())
    {
        assert!(gv.is_finite(), "small cat_rms overflowed");
        let rel = (gv - wv).abs() / wv.abs().max(1.0);
        assert!(rel < 1e-2, "got={gv} want={wv} rel={rel}");
    }
    // Sparse subnormal-square row: non-zero and zero weights.
    let g3 = cat_rms_graph(256, 64, 64, 1, 0.0, 0);
    let p3 = lower(&g3, 0, &[(Rows, 4)], &dev).unwrap();
    assert_eq!(p3.steps.len(), 1);
    assert_eq!(p3.steps[0].kernel.name(), KERNEL);
    let mut a3 = vec![0.0f32; 4 * 256];
    for r in 0..4 {
        a3[r * 256] = 2e-22f32;
    }
    let a3t = Tensor::f32(vec![4, 256], a3);
    let b3t = Tensor::f32(vec![4, 64], vec![1.0f32; 4 * 64]);
    let mut w3 = vec![0.0f32; 64 * 320];
    for c in 0..64 {
        if c % 2 == 0 {
            w3[c * 320] = 1.5f32;
        }
    }
    let w3t = Tensor::f32(vec![64, 320], w3);
    let mut r3 = open(p3, &settings).unwrap();
    r3.load(0, w3t.view()).unwrap();
    let got3 = r3.run(&[a3t.view(), b3t.view()]).unwrap().remove(0);
    for (idx, &gv) in got3.floats().unwrap().iter().enumerate() {
        let want3 = if (idx % 64) % 2 == 0 { 24.0f32 } else { 0.0f32 };
        assert!(gv.is_finite(), "sparse subnormal non-finite at {idx}");
        assert!((gv - want3).abs() < 1e-2, "idx={idx} got={gv} want={want3}");
    }
    // Dense subnormal-square row, tiny eps, zero row, and subnormal max.
    for (xval, eps, want4) in [
        (3e-23f32, 0.0f32, 64.0f32),
        (1e-40f32, 0.0f32, 64.0f32),
        (f32::from_bits(1), 0.0f32, 64.0f32),
        (1e-21f32, 1e-42f32, 64.0f32 / 2.0f32.sqrt()),
        (1e-22f32, 1e-42f32, 6.4f32 / 1.01f32.sqrt()),
        (0.0f32, 1e-42f32, 0.0f32),
    ] {
        let g4 = cat_rms_graph(64, 64, 64, 1, eps, 0);
        let p4 = lower(&g4, 0, &[(Rows, 4)], &dev).unwrap();
        assert_eq!(p4.steps.len(), 1);
        assert_eq!(p4.steps[0].kernel.name(), KERNEL);
        let a4 = Tensor::f32(vec![4, 64], vec![xval; 4 * 64]);
        let b4 = Tensor::f32(vec![4, 64], vec![1.0f32; 4 * 64]);
        let mut w4 = vec![0.0f32; 64 * 128];
        for c in 0..64 {
            w4[c * 128..c * 128 + 64].fill(1.0f32);
        }
        let w4t = Tensor::f32(vec![64, 128], w4);
        let mut r4 = open(p4, &settings).unwrap();
        r4.load(0, w4t.view()).unwrap();
        let got4 = r4.run(&[a4.view(), b4.view()]).unwrap().remove(0);
        for (idx, &gv) in got4.floats().unwrap().iter().enumerate() {
            assert!(gv.is_finite(), "x={xval:e} eps={eps:e} non-finite");
            assert!(
                (gv - want4).abs() < 5e-2,
                "x={xval:e} eps={eps:e} idx={idx} got={gv} want={want4}"
            );
        }
    }
}

#[test]
fn small_catrms_bounds() {
    let mut m4 = Platform {
        backend: "metal".into(),
        arch: "apple9".into(),
        name: "Apple M4 Pro".into(),
        units: 20,
        bandwidth: 273e9,
        ..Platform::assumed(Limits::assumed())
    };
    m4.limits.msl_bfloat = true;
    let dev = Device::guess(&host())
        .on(m4)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    for (m_rows, n_cols) in [(17u64, 64u64), (4, 192)] {
        let g = cat_rms_graph(128, 128, n_cols, 1, 1e-6, 0);
        let plan = lower(&g, 0, &[(Rows, m_rows)], &dev).unwrap();
        assert!(
            plan.steps.iter().all(|s| s.kernel.name() != KERNEL),
            "unexpected {KERNEL} for m={m_rows} n={n_cols}"
        );
    }
    for (m_rows, expect_entry) in [
        (1u64, "tiled_metal_catrms_small_128"),
        (2, "tiled_metal_catrms_small_128"),
        (4, "tiled_metal_catrms_small_64"),
        (16, "tiled_metal_catrms_small_64"),
    ] {
        let g = cat_rms_graph(128, 128, 64, 24, 1e-6, 0);
        let plan = lower(&g, 0, &[(Rows, m_rows)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), KERNEL);
        assert_eq!(plan.steps[0].kernel.source().entry(), expect_entry);
    }
}
