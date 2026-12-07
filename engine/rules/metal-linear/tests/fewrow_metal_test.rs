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
    let favored = apple().favoring("fewrow_metal");
    let mut nine = favored.clone();
    nine.knobs.parse("fewrow_metal:min_rows=9").unwrap();
    for (dev, rows) in [
        (&nine, 9),
        (&favored, 10),
        (&favored, 12),
        (&favored, 16),
        (&favored, 24),
        (&favored, 32),
    ] {
        assert_eq!(
            names(&linear(2048, 4096, plain), rows, dev),
            ["fewrow_metal_bf16"]
        );
    }
    // Without favor the cost model still picks it.
    for rows in [12, 16, 32] {
        assert_eq!(
            names(&linear(2048, 4096, plain), rows, &apple()),
            ["fewrow_metal_bf16"]
        );
    }
    // A post-op stays fused at 16 rows, split at 24.
    let tanh: Finish = |_x, p| p.act(Act::Tanh);
    let split = |rows| names(&linear(2048, 4096, tanh), rows, &apple());
    assert_eq!(split(16), ["lanes_metal_bf16"]);
    assert_eq!(split(24), ["fewrow_metal_bf16", "map"]);
    // Eight rows and an unaligned depth stay elsewhere.
    for (g, rows) in [
        (linear(2048, 4096, plain), 8),
        (linear(2056, 4096, plain), 16),
    ] {
        let picked = names(&g, rows, &nine);
        assert!(!picked.contains(&"fewrow_metal_bf16"), "{picked:?}");
    }
    // Default row floor stays elsewhere. BF16 compute also matches.
    let picked = names(&linear(2048, 4096, plain), 9, &favored);
    assert!(!picked.contains(&"fewrow_metal_bf16"), "{picked:?}");
    let mut bf16 = apple();
    bf16.compute = Compute::Bf16;
    assert_eq!(
        names(&linear(2048, 4096, plain), 24, &bf16),
        ["fewrow_metal_bf16"]
    );
    // Plan Rows (24) wins over local rows (12).
    let g = tessera_testkit::freeze_local_rows(linear(2048, 4096, plain), 12);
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
    for (k, n) in [(2048u64, 300u64), (256, 4096), (96, 301), (288, 5)] {
        let g = linear(k, n, |_x, p| p);
        let w: Vec<f32> = (0..(n * k) as usize).map(|_| draws.draw()).collect();
        let weights = [Tensor::f32(
            vec![n as usize, k as usize],
            BF16_FORM.roundtrip(&w),
        )];
        for rows in [9usize, 12, 16, 17, 24, 32] {
            let data = (0..rows * k as usize).map(|_| draws.draw()).collect();
            let x = Tensor::f32(vec![rows, k as usize], data);
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            let tile = rows.next_multiple_of(8);
            for (spec, cols, splits) in [
                (&[][..], 16, 8),
                (&["cols=32"], 32, 8),
                (&["splits=4"], 16, 4),
                (&["cols=32", "splits=4"], 32, 4),
            ] {
                let mut dev = Device::guess(&settings)
                    .favoring("fewrow_metal")
                    .pinned(Pins::all(BF16_FORM));
                dev.compute = Compute::Exact;
                dev.knobs.parse("fewrow_metal:min_rows=9").unwrap();
                for knob in spec {
                    dev.knobs.parse(&format!("fewrow_metal:{knob}")).unwrap();
                }
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                assert_eq!(plan.steps[0].kernel.name(), "fewrow_metal_bf16");
                assert_eq!(
                    plan.steps[0].kernel.source().entry(),
                    format!("fewrow_metal_{tile}_{cols}_{splits}")
                );
                let mut runner = open(plan, &settings).unwrap();
                runner.load(0, weights[0].view()).unwrap();
                let got = runner.run(&[x.view()]).unwrap().remove(0);
                let got = got.floats().unwrap();
                let want = want[0].floats().unwrap();
                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let off = max_abs_diff(got, want);
                assert!(
                    got.iter().all(|v| v.is_finite()) && off <= 1e-5 * scale,
                    "{rows}x{k}->{n} {spec:?}: off {off:e}, scale {scale}"
                );
            }
        }
    }
}
