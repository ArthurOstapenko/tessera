//! Few-row Metal matmul: planning and GPU parity.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Backend, Compute, Device, Limits, Pins, Platform, lower};
use tessera_run::open;
use tessera_run_device::testing::{emulations as runs, host};
use tessera_testkit::graphs::{Finish, linear_then};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Act;

fn linear(k: u64, n: u64, finish: Finish) -> tessera_graph::Graph {
    linear_then(&[Dim::bounded(Rows, 64)], [k, n], finish)
}

fn apple() -> Device {
    let mut d = Device::guess(&host())
        .on(Platform {
            backend: "metal".into(),
            arch: "apple9".into(),
            name: "Apple M4 Pro".into(),
            units: 20,
            bandwidth: 273e9,
            ..Platform::assumed(Limits::assumed())
        })
        .pinned(Pins::all(BF16_FORM));
    d.compute = Compute::Exact;
    d
}

#[test]
fn fewrow_plans() {
    let plain: Finish = |_x, p| p;
    let names = |g: &tessera_graph::Graph, rows: u64, dev: &Device| -> Vec<&'static str> {
        let plan = lower(g, 0, &[(Rows, rows)], dev).unwrap();
        plan.steps.iter().map(|s| s.kernel.name()).collect()
    };
    let (a, favored) = (apple(), apple().favoring("fewrow_metal"));
    let g0 = linear(2048, 4096, plain);
    for rows in [8u64, 9, 10, 12, 16, 24, 32] {
        assert_eq!(names(&g0, rows, &favored), ["fewrow_metal_bf16"]);
    }
    // Without favor the cost model picks plain and fused ops.
    let gt = linear(2048, 4096, |_x, p| p.act(Act::Tanh));
    let ga = linear(2048, 2048, |x, p| x.add(&p));
    for (g, rows) in [
        (&g0, 8),
        (&g0, 12),
        (&g0, 16),
        (&g0, 32),
        (&gt, 8),
        (&gt, 24),
        (&ga, 8),
    ] {
        assert_eq!(names(g, rows, &a), ["fewrow_metal_bf16"]);
    }
    // Seven rows and an unaligned depth stay elsewhere.
    for (g, rows) in [(&g0, 7), (&linear(2056, 4096, plain), 16)] {
        assert!(!names(g, rows, &favored).contains(&"fewrow_metal_bf16"));
    }
    // Higher `min_rows` still gates rows below it.
    let mut ten = favored.clone();
    ten.knobs.parse("fewrow_metal:min_rows=10").unwrap();
    assert!(!names(&g0, 9, &ten).contains(&"fewrow_metal_bf16"));
    let mut bf16 = a;
    bf16.compute = Compute::Bf16;
    assert_eq!(names(&g0, 24, &bf16), ["fewrow_metal_bf16"]);
    // Plan Rows (24) wins over local rows (12).
    let g = tessera_testkit::freeze_local_rows(g0, 12);
    for (spec, want) in [
        ("fewrow_metal:min_rows=16,rows=24,chip=apple9", false),
        ("fewrow_metal:min_rows=16,rows=12,chip=apple9", true),
    ] {
        let mut d = favored.clone();
        d.knobs.parse(spec).unwrap();
        assert_eq!(
            names(&g, 24, &d).contains(&"fewrow_metal_bf16"),
            want,
            "{spec}"
        );
    }
}

#[test]
fn fewrow_matches_interp() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal)) else {
        return;
    };
    // AMD GPUs under Metal have no matrix unit.
    if Device::guess(&settings).platform.tile().is_none() {
        return;
    }
    let mut draws = Noise(173);
    let check = |g: &tessera_graph::Graph,
                 w: &[Tensor],
                 x: &Tensor,
                 dev: &Device,
                 entry: &str,
                 tol: f32| {
        let want = run(g, w, 0, std::slice::from_ref(x)).unwrap();
        let plan = lower(g, 0, &[(Rows, x.shape[0] as u64)], dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), "fewrow_metal_bf16");
        assert_eq!(plan.steps[0].kernel.source().entry(), entry);
        let mut r = open(plan, &settings).unwrap();
        r.load(0, w[0].view()).unwrap();
        let got = r.run(&[x.view()]).unwrap().remove(0);
        let (gv, wv) = (got.floats().unwrap(), want[0].floats().unwrap());
        let scale = wv.iter().fold(1f32, |a, v| a.max(v.abs()));
        assert!(gv.iter().all(|v| v.is_finite()) && max_abs_diff(gv, wv) <= tol * scale);
    };
    let mut base = Device::guess(&settings)
        .favoring("fewrow_metal")
        .pinned(Pins::all(BF16_FORM));
    base.compute = Compute::Exact;
    for (k, n) in [(2048u64, 300u64), (256, 4096), (96, 301), (288, 5)] {
        let g = linear(k, n, |_x, p| p);
        let w: Vec<f32> = (0..(n * k) as usize).map(|_| draws.draw()).collect();
        let ws = [Tensor::f32(
            vec![n as usize, k as usize],
            BF16_FORM.roundtrip(&w),
        )];
        for rows in [8usize, 9, 12, 16, 17, 24, 32] {
            let x = Tensor::f32(
                vec![rows, k as usize],
                (0..rows * k as usize).map(|_| draws.draw()).collect(),
            );
            let tile = rows.next_multiple_of(8);
            for (spec, cols, splits) in [
                (&[][..], 16, 8),
                (&["cols=32"], 32, 8),
                (&["splits=4"], 16, 4),
                (&["cols=32", "splits=4"], 32, 4),
            ] {
                let mut dev = base.clone();
                for knob in spec {
                    dev.knobs.parse(&format!("fewrow_metal:{knob}")).unwrap();
                }
                let e = format!("fewrow_metal_{tile}_{cols}_{splits}");
                check(&g, &ws, &x, &dev, &e, 1e-5);
            }
        }
    }
    // Fused post-ops match CPU on Metal.
    let w: Vec<f32> = (0..256 * 256).map(|_| draws.draw()).collect();
    let ws = [Tensor::f32(vec![256, 256], BF16_FORM.roundtrip(&w))];
    let fins: [Finish; 4] = [
        |_x, p| p.act(Act::Tanh),
        |_x, p| p.act(Act::Silu),
        |x, p| x.add(&p),
        |x, p| p.act(Act::Silu).mul(x),
    ];
    for fin in fins {
        let g = linear(256, 256, fin);
        for rows in [8usize, 16] {
            let x = Tensor::f32(
                vec![rows, 256],
                (0..rows * 256).map(|_| draws.draw()).collect(),
            );
            check(
                &g,
                &ws,
                &x,
                &base,
                &format!("fewrow_metal_{rows}_16_8_p"),
                1e-4,
            );
        }
    }
}
