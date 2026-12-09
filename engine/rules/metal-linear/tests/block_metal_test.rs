//! Verifies native Metal block-quantized decode against CPU reference.

mod common;

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use common::*;
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Plan, Settings, Shape, Source, lower};
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, cosine_f32, graphs, max_abs_diff};

/// `k` inputs to `n` outputs, at most `max_rows` rows.
fn linear(max_rows: u64, k: u64, n: u64) -> Graph {
    graphs::linear(&[Dim::bounded(Rows, max_rows)], k, n)
}

/// Runs `plan` against the CPU on `form`-rounded weights.
fn matches_cpu(
    settings: &Settings,
    plan: Plan,
    g: &Graph,
    weights: &[Tensor],
    x: Tensor,
    case: &str,
) {
    let want = run(g, weights, 0, std::slice::from_ref(&x)).unwrap();
    let got = run_floats(plan, settings, weights, &[x]);
    let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
    assert!(got.iter().all(|v| v.is_finite()), "non-finite {case}");
    assert!(want.iter().all(|v| v.is_finite()));
    let off = max_abs_diff(got, want);
    let cos = cosine_f32(got, want);
    assert!(off < 2e-3 && cos > 0.99999, "{case}: off={off:e} cos={cos}");
}

fn check_cases(
    seed: u64,
    forms: &[&str],
    cases: &[(u64, u64)],
    rows: &[usize],
    split: bool,
    knobs: &[&str],
) {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(seed);
    for &(k, n) in cases {
        let g = linear(16, k, n);
        let w = noise(vec![n as usize, k as usize], &mut draws);
        for &name in forms {
            let form = named(name).unwrap();
            let weights = [rounded(form, &w)];
            for &m in rows {
                let x = noise(vec![m, k as usize], &mut draws);
                let mut device = Device::guess(&settings)
                    .favoring("block_metal")
                    .pinned(Pins::all(form));
                for spec in knobs {
                    device.knobs.parse(spec).unwrap();
                }
                let plan = lower(&g, 0, &[(Rows, m as u64)], &device).unwrap();
                let mut expected = vec![form.suffixed("block_metal")];
                if split {
                    expected.push("block_metal_reduce");
                }
                assert_eq!(names(&plan), expected, "m={m} {name} {k}x{n}");
                let case = format!("{name} {m}x{k}->{n}");
                matches_cpu(&settings, plan, &g, &weights, x, &case);
            }
        }
    }
}

const G32: &[&str] = &["mxfp8", "q8_0", "int4_g32", "q4_0"];

#[test]
fn block_metal_matches() {
    check_cases(
        77,
        G32,
        &[(32, 7), (96, 17), (512, 96), (64, 2112), (128, 3200)],
        &[1, 2, 3, 4, 5, 7, 8, 9],
        false,
        &[],
    );
    check_cases(
        313,
        &["fp8_g128"],
        &[(128, 7), (256, 17), (512, 96), (128, 3200), (1024, 577)],
        &[1, 2, 3, 4, 5, 7, 8, 9],
        false,
        &[],
    );
}

#[test]
fn split_k_matches() {
    // Odd nblk, non-multiple-of-32 N, and drafter split-K geometry.
    check_cases(
        131,
        G32,
        &[(2080, 577), (2304, 576)],
        &[5, 6, 7, 8],
        true,
        &[],
    );
    check_cases(
        353,
        &["fp8_g128"],
        &[(2176, 577), (2560, 576)],
        &[5, 6, 7, 8],
        true,
        &[],
    );
    check_cases(
        389,
        &["fp8_g128"],
        &[(512, 577)],
        &[5, 8],
        true,
        &["block_metal:splits=3"],
    );
}

#[test]
fn split_k_select() {
    let cases = [
        (1u64, 576u64, 2304u64, 1usize),
        (4, 576, 2304, 1),
        (9, 576, 2304, 1),
        (8, 576, 2016, 1),
        (5, 576, 2048, 8),
        (8, 576, 2304, 8),
        (8, 2304, 4096, 8),
        (8, 2304, 6912, 8),
        (8, 3072, 2304, 6),
        (8, 4096, 2304, 1),
        (8, 6912, 2304, 1),
    ];
    for (m, n, k, want_splits) in cases {
        let plan = lower(
            &linear(16, k, n),
            0,
            &[(Rows, m)],
            &metal_dev("apple9", &[]),
        )
        .unwrap();
        let names = names(&plan);
        if want_splits > 1 {
            assert_eq!(
                names,
                ["block_metal_int4_g32", "block_metal_reduce"],
                "{m}x{n}x{k}"
            );
            let launch = plan.steps[0].kernel.launches(&plan.steps[0]).remove(0);
            assert!(
                matches!(launch.shape, Shape::Grid { down, .. } if down == want_splits),
                "{m}x{n}x{k}: {:?}",
                launch.shape
            );
        } else {
            assert_eq!(names, ["block_metal_int4_g32"], "{m}x{n}x{k}");
        }
    }
}

fn metal_dev(arch: &str, specs: &[&str]) -> Device {
    let mut dev = Device::guess(&host())
        .on(asked("metal", arch))
        .favoring("block_metal")
        .pinned(Pins::all(named("int4_g32").unwrap()));
    for spec in specs {
        dev.knobs.parse(spec).unwrap();
    }
    dev
}

fn first_launch(
    m: u64,
    n: u64,
    k: u64,
    arch: &str,
    specs: &[&str],
) -> (&'static str, usize, usize) {
    let plan = lower(&linear(16, k, n), 0, &[(Rows, m)], &metal_dev(arch, specs)).unwrap();
    let step = &plan.steps[0];
    let entry = match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed metal source"),
    };
    let launch = step.kernel.launches(step).remove(0);
    let Shape::Grid { across, down, .. } = launch.shape else {
        panic!("expected grid launch");
    };
    (entry, across, down)
}

#[test]
fn knobs_override_schedule() {
    // small_n toggles m=1 int4_g32 entry and cols per threadgroup.
    assert_eq!(
        first_launch(1, 1024, 256, "apple9", &[]),
        ("bm_int4_g32_m1_c2", 128, 1)
    );
    assert_eq!(
        first_launch(1, 1024, 256, "apple9", &["block_metal:small_n=512"]),
        ("bm_int4_g32_m1", 32, 1)
    );

    // Direct splits overrides auto split-K on MMA rows.
    assert_eq!(
        first_launch(8, 576, 2304, "apple9", &["block_metal:splits=4"]).2,
        4
    );
    assert_eq!(
        first_launch(8, 576, 2304, "apple9", &["block_metal:splits=1"]).2,
        1
    );

    // Threshold knobs control auto split-K eligibility and ceiling.
    assert_eq!(
        first_launch(8, 576, 1024, "apple9", &["block_metal:split_min_k=1024"]).2,
        4
    );
    assert_eq!(
        first_launch(8, 576, 2304, "apple9", &["block_metal:max_splits=3"]).2,
        3
    );
    assert_eq!(
        first_launch(8, 576, 2304, "apple9", &["block_metal:goal_tgs=36"]).2,
        2
    );
    assert_eq!(
        first_launch(8, 576, 2304, "apple9", &["block_metal:min_kblocks=24"]).2,
        3
    );
    assert_eq!(
        first_launch(8, 4096, 2304, "apple9", &["block_metal:max_ntiles=128"]).2,
        4
    );
}

#[test]
fn knobs_scoped_rows_chip() {
    let specs = &[
        "block_metal:splits=3,rows=8,chip=apple9",
        "block_metal:small_n=512,rows=1,chip=apple9",
    ];
    assert_eq!(first_launch(8, 576, 2304, "apple9", specs).2, 3);
    assert_eq!(first_launch(8, 576, 2304, "apple8", specs).2, 8);
    assert_eq!(first_launch(6, 576, 2304, "apple9", specs).2, 8);
    assert_eq!(
        first_launch(1, 1024, 256, "apple9", specs).0,
        "bm_int4_g32_m1"
    );
    assert_eq!(
        first_launch(1, 1024, 256, "apple8", specs).0,
        "bm_int4_g32_m1_c2"
    );
    let g = tessera_testkit::freeze_local_rows(linear(32, 2304, 576), 8);
    for (spec, want) in [
        ("block_metal:splits=3,rows=16,chip=apple9", 3),
        ("block_metal:splits=3,rows=8,chip=apple9", 8),
    ] {
        let plan = lower(&g, 0, &[(Rows, 16)], &metal_dev("apple9", &[spec])).unwrap();
        let Shape::Grid { down, .. } = plan.steps[0].kernel.launches(&plan.steps[0])[0].shape
        else {
            panic!("expected grid");
        };
        assert_eq!(down, want, "{spec}");
    }
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let form = named("int4_g32").unwrap();
    let mut draws = Noise(271);
    let cases: &[(usize, u64, u64, &str)] = &[
        (1, 256, 1025, "block_metal:small_n=512"),
        (5, 2080, 577, "block_metal:splits=1"),
        (5, 2080, 577, "block_metal:splits=4"),
    ];
    for &(m, k, n, spec) in cases {
        let g = linear(16, k, n);
        let w = [rounded(
            form,
            &noise(vec![n as usize, k as usize], &mut draws),
        )];
        let x = noise(vec![m, k as usize], &mut draws);
        let mut dev = Device::guess(&settings)
            .favoring("block_metal")
            .pinned(Pins::all(form));
        dev.knobs.parse(spec).unwrap();
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        matches_cpu(&settings, plan, &g, &w, x, spec);
    }
}

#[test]
fn fp8_g128_schedule() {
    let form = named("fp8_g128").unwrap();
    let dev = |specs: &[&str]| {
        let mut d = Device::guess(&host())
            .on(asked("metal", "apple9"))
            .favoring("block_metal")
            .pinned(Pins::all(form));
        for spec in specs {
            d.knobs.parse(spec).unwrap();
        }
        d
    };
    assert!(lower(&linear(16, 64, 128), 0, &[(Rows, 4)], &dev(&[])).is_err());
    let clamp = lower(
        &linear(16, 128, 576),
        0,
        &[(Rows, 8)],
        &dev(&["block_metal:splits=4"]),
    )
    .unwrap();
    assert_eq!(names(&clamp), ["block_metal_fp8_g128"]);
    let auto = lower(&linear(16, 2048, 576), 0, &[(Rows, 8)], &dev(&[])).unwrap();
    assert_eq!(names(&auto), ["block_metal_fp8_g128", "block_metal_reduce"]);
    assert!(matches!(
        auto.steps[0].kernel.launches(&auto.steps[0])[0].shape,
        Shape::Grid { down: 2, .. }
    ));
}
