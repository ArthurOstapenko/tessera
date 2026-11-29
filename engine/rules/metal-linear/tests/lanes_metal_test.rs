//! Small-batch Metal GEMV tests across all regimes.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend, Device, Limits, Pins, Platform, lower};
use tessera_run::open;
use tessera_run_device::testing::{emulations as runs, host};
use tessera_testkit::graphs::{Finish, linear_then};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Act;

fn finished(k: u64, n: u64, finish: Finish) -> Graph {
    linear_then(&[Dim::bounded(Rows, 640)], [k, n], finish)
}

fn linear(k: u64, n: u64) -> Graph {
    finished(k, n, |_, product| product)
}

fn noise(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

#[test]
fn lanes_metal_matches_cpu() {
    let mut draws = Noise(71);
    // Small-K, small-N and wide-N shapes (pair, non-pair, unaligned).
    let shapes = [
        (64, 2304),
        (16, 19),
        (512, 24),
        (512, 128),
        (512, 384),
        (256, 516),
        (260, 515),
    ];
    for (k, n) in shapes {
        let g = linear(k, n);
        let w = noise(vec![n as usize, k as usize], &mut draws);
        for form in [BF16_FORM, F32_FORM] {
            let rounded = form.roundtrip(w.floats().unwrap());
            let weights = [Tensor::f32(w.shape.clone(), rounded)];
            let x_full = noise(vec![8, k as usize], &mut draws);
            for rows in [1usize, 4, 8] {
                let x = Tensor::f32(
                    vec![rows, k as usize],
                    x_full.floats().unwrap()[..rows * k as usize].to_vec(),
                );
                let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
                for settings in runs() {
                    let device = Device::guess(&settings)
                        .favoring("lanes_metal")
                        .pinned(Pins::all(form));
                    let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
                    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    if settings.gpu().is_none() || settings.gpu() == Some(Backend::Metal) {
                        assert_eq!(names, [form.suffixed("lanes_metal")]);
                    } else {
                        assert!(
                            names.iter().all(|n| !n.starts_with("lanes_metal")),
                            "non-Metal runner picked lanes_metal: {names:?}"
                        );
                    }
                    let mut runner = open(plan, &settings).unwrap();
                    runner.load(0, weights[0].view()).unwrap();
                    let got = runner.run(&[x.view()]).unwrap().remove(0);
                    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                    assert!(
                        off < 5e-3,
                        "{rows}x{k}->{n} {} on {}: off {off:e}",
                        form.name(),
                        runner.device()
                    );
                }
            }
        }
    }
}

#[test]
fn lanes_metal_fuses_after() {
    let mut draws = Noise(89);
    let tanh_finish: Finish = |_x, product| product.act(Act::Tanh);
    let add_finish: Finish = |x, product| x.add(&product);
    let cases: [(u64, u64, Finish); 3] = [
        (64, 128, tanh_finish),
        (256, 256, add_finish),
        (256, 520, tanh_finish),
    ];
    for (k, n, fin) in cases {
        let g = finished(k, n, fin);
        let w = noise(vec![n as usize, k as usize], &mut draws);
        let rounded = BF16_FORM.roundtrip(w.floats().unwrap());
        let weights = [Tensor::f32(w.shape.clone(), rounded)];
        let x_full = noise(vec![8, k as usize], &mut draws);
        let settings = host();
        let device = Device::guess(&settings)
            .favoring("lanes_metal")
            .pinned(Pins::all(BF16_FORM));
        for rows in [1usize, 4, 8] {
            let x = Tensor::f32(
                vec![rows, k as usize],
                x_full.floats().unwrap()[..rows * k as usize].to_vec(),
            );
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert_eq!(names, ["lanes_metal_bf16"]);
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, weights[0].view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 5e-3, "fused {rows}x{k}->{n}: off {off:e}");
        }
    }
}

#[test]
fn metal_picks_lanes_metal() {
    let apple = Device::guess(&host())
        .on(Platform {
            backend: "metal".into(),
            arch: "apple9".into(),
            name: "Apple M4 Pro".into(),
            units: 20,
            bandwidth: 273e9,
            ..Platform::assumed(Limits::assumed())
        })
        .pinned(Pins::all(BF16_FORM));
    let shapes = [
        (64, 2304),
        (2304, 24),
        (4608, 64),
        (2304, 128),
        (2304, 384),
        (2304, 1024),
        (3072, 2304),
        (2304, 3072),
        (2304, 201024),
    ];
    let mut missed = Vec::new();
    for rows in [1u64, 4, 7, 8] {
        for (k, n) in shapes {
            let g = linear(k, n);
            let plan = lower(&g, 0, &[(Rows, rows)], &apple).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            if names != ["lanes_metal_bf16"] {
                missed.push((rows, k, n, names));
            }
        }
    }
    let fused = finished(2304, 3072, |_x, product| product.act(Act::Tanh));
    for rows in [1u64, 4, 8] {
        let plan = lower(&fused, 0, &[(Rows, rows)], &apple).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        if names != ["lanes_metal_bf16"] {
            missed.push((rows, 2304, 3072, names));
        }
    }
    assert!(missed.is_empty(), "missed: {missed:?}");
    for (backend, arch) in [("cuda", "sm_121"), ("rocm", "gfx11_5")] {
        let other = Device::guess(&host())
            .on(Platform {
                backend: backend.into(),
                arch: arch.into(),
                name: arch.into(),
                ..Platform::assumed(Limits::assumed())
            })
            .favoring("lanes_metal")
            .pinned(Pins::all(BF16_FORM));
        for (k, n) in [(64, 2304), (2304, 1024)] {
            let plan = lower(&linear(k, n), 0, &[(Rows, 1)], &other).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .all(|s| !s.kernel.name().starts_with("lanes_metal")),
                "{backend} should not pick lanes_metal for 1x{k}->{n}"
            );
        }
    }
}

#[test]
fn multi_row_exact() {
    let mut draws = Noise(97);
    let settings = host();
    let device = Device::guess(&settings)
        .favoring("lanes_metal")
        .pinned(Pins::all(BF16_FORM));
    for (k, n) in [(64, 32), (256, 128), (256, 520), (260, 515)] {
        let g = linear(k, n);
        let w = noise(vec![n as usize, k as usize], &mut draws);
        let rounded = BF16_FORM.roundtrip(w.floats().unwrap());
        let weights = [Tensor::f32(w.shape.clone(), rounded)];
        let x8 = noise(vec![8, k as usize], &mut draws);
        let x1 = Tensor::f32(
            vec![1, k as usize],
            x8.floats().unwrap()[..k as usize].to_vec(),
        );
        let plan1 = lower(&g, 0, &[(Rows, 1)], &device).unwrap();
        assert_eq!(plan1.steps[0].kernel.name(), "lanes_metal_bf16");
        let mut run1 = open(plan1, &settings).unwrap();
        run1.load(0, weights[0].view()).unwrap();
        let out1 = run1.run(&[x1.view()]).unwrap().remove(0);
        let bits1: Vec<u32> = out1.floats().unwrap().iter().map(|v| v.to_bits()).collect();
        for rows in [4usize, 8] {
            let xm = Tensor::f32(
                vec![rows, k as usize],
                x8.floats().unwrap()[..rows * k as usize].to_vec(),
            );
            let planm = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            assert_eq!(planm.steps[0].kernel.name(), "lanes_metal_bf16");
            let mut runm = open(planm, &settings).unwrap();
            runm.load(0, weights[0].view()).unwrap();
            let outm = runm.run(&[xm.view()]).unwrap().remove(0);
            let bitsm: Vec<u32> = outm.floats().unwrap()[..n as usize]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(bitsm, bits1, "m={rows} row 0 diverged from m=1 on {k}->{n}");
        }
    }
}

#[test]
fn rejects_overflowing_k() {
    let apple = Device::guess(&host())
        .on(Platform {
            backend: "metal".into(),
            arch: "apple9".into(),
            name: "Apple M4 Pro".into(),
            units: 20,
            bandwidth: 273e9,
            ..Platform::assumed(Limits::assumed())
        })
        .favoring("lanes_metal")
        .pinned(Pins::all(BF16_FORM));
    for k in [1u64 << 32, (u32::MAX as u64) - 3] {
        let g = linear(k, 1);
        if let Ok(plan) = lower(&g, 0, &[(Rows, 2)], &apple) {
            assert!(
                plan.steps
                    .iter()
                    .all(|s| !s.kernel.name().starts_with("lanes_metal")),
                "lanes_metal accepted overflowing k={k}: {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
        }
    }
}
