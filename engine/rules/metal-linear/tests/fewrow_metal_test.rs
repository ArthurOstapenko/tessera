//! Few-row Metal matmul: planning and GPU parity.

mod common;

use common::*;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Backend, Compute, Device, Pins, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{Finish, linear_then};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Act;

fn linear(k: u64, n: u64, finish: Finish) -> tessera_graph::Graph {
    linear_then(&[Dim::bounded(Rows, 64)], [k, n], finish)
}

fn apple() -> Device {
    let mut d = Device::guess(&host())
        .on(m4_pro(false))
        .pinned(Pins::all(BF16_FORM));
    d.compute = Compute::Exact;
    d
}

#[test]
fn fewrow_plans() {
    let plain: Finish = |_x, p| p;
    let kernels = |g: &tessera_graph::Graph, rows: u64, dev: &Device| -> Vec<&'static str> {
        names(&lower(g, 0, &[(Rows, rows)], dev).unwrap())
    };
    let favored = apple().favoring("fewrow_metal");
    let g0 = linear(2048, 4096, plain);
    // Plan Rows (24) wins over local rows (12).
    let g = tessera_testkit::freeze_local_rows(g0, 12);
    for (spec, want) in [
        ("fewrow_metal:min_rows=16,rows=24,chip=apple9", false),
        ("fewrow_metal:min_rows=16,rows=12,chip=apple9", true),
    ] {
        let d = tuned(&favored, &[spec]);
        assert_eq!(
            kernels(&g, 24, &d).contains(&"fewrow_metal_bf16"),
            want,
            "{spec}"
        );
    }
    // Each knob value in range drafts. Others fail to parse.
    assert!(favored.knobs.clone().parse("fewrow_metal:cols=24").is_err());
    for spec in ["fewrow_metal:cols_log2=5", "fewrow_metal:splits_log2=2"] {
        let d = tuned(&favored, &[spec]);
        assert!(kernels(&g, 24, &d).contains(&"fewrow_metal_bf16"), "{spec}");
    }
    // Verify applegpu_g17d grid split-K and non-split preservation.
    let mut g17p = m4_pro(false);
    (g17p.arch, g17p.units, g17p.bandwidth) = ("applegpu_g17d".into(), 80, 1228e9);
    g17p.limits.msl_bfloat = true;
    let g17 = Device::guess(&host())
        .on(g17p)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    for ([m, n, k], [ga, gd, rg]) in [
        ([12u64, 32, 5120], [2usize, 40, 12]),
        ([20, 32, 5120], [2, 40, 20]),
        ([12, 384, 5120], [24, 10, 144]),
        ([20, 384, 5120], [24, 10, 240]),
        ([32, 384, 5120], [24, 10, 384]),
    ] {
        let p = lower(&linear(k, n, plain), 0, &[(Rows, m)], &g17).unwrap();
        let we = format!("fewrow_metal_{}_16_4", m.next_multiple_of(8));
        assert_eq!(entries(&p), [we.as_str(), "fewrow_metal_reduce"]);
        assert_eq!(
            (grid(&p.steps[0]), grid(&p.steps[1])),
            ((ga, gd, 128), (rg, 1, 32))
        );
    }
    // Split-K routes unary and binary post-ops into fewrow_metal_reduce.
    for post in [5u32, 7, 8] {
        let pp = lower(&dense(5120, 384, post), 0, &[(Rows, 12)], &g17).unwrap();
        assert_eq!(
            entries(&pp),
            ["fewrow_metal_16_16_4", "fewrow_metal_reduce"]
        );
        assert_eq!(grid(&pp.steps[0]), (24, 10, 128));
    }
    // Large N, small K, or sk_goal=0 keep single-step non-split lowering.
    for (n, k, d) in [
        (1024u64, 5120u64, g17.clone().favoring("fewrow_metal")),
        (384, 512, g17.clone()),
        (384, 5120, tuned(&g17, &["fewrow_metal:sk_goal=0"])),
    ] {
        let p = lower(&linear(k, n, plain), 0, &[(Rows, 12)], &d).unwrap();
        assert_eq!(
            (entries(&p), grid(&p.steps[0])),
            (vec!["fewrow_metal_16_16_8"], (n as usize / 16, 1, 256))
        );
    }
}

#[test]
fn fewrow_matches_interp() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    // AMD GPUs under Metal have no matrix unit.
    if Device::guess(&settings).platform.tile().is_none() {
        return;
    }
    let mut draws = Noise(173);
    let check =
        |g: &tessera_graph::Graph, w: &[Tensor], x: Tensor, dev: &Device, entry: &str, tol: f32| {
            let x = [x];
            let want = run(g, w, 0, &x).unwrap();
            let plan = lower(g, 0, &[(Rows, x[0].shape[0] as u64)], dev).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "fewrow_metal_bf16");
            assert_eq!(plan.steps[0].kernel.source().entry(), entry);
            let got = run_floats(plan, &settings, w, &x);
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
        let ws = [rounded(
            BF16_FORM,
            &draws.tensor(vec![n as usize, k as usize]),
        )];
        for rows in [8usize, 9, 12, 16, 17, 24, 32] {
            let x = draws.tensor(vec![rows, k as usize]);
            let tile = rows.next_multiple_of(8);
            for (spec, cols, splits) in [
                (&[][..], 16, 8),
                (&["cols_log2=5"], 32, 8),
                (&["splits_log2=2"], 16, 4),
                (&["cols_log2=5", "splits_log2=2"], 32, 4),
            ] {
                let mut knobs: Vec<_> = spec.iter().map(|k| format!("fewrow_metal:{k}")).collect();
                knobs.push("fewrow_metal:sk_goal=0".into());
                let dev = tuned(&base, &knobs);
                let e = format!("fewrow_metal_{tile}_{cols}_{splits}");
                check(&g, &ws, x.clone(), &dev, &e, 1e-5);
            }
        }
    }
    // Fused post-ops match CPU on Metal.
    let ws = [rounded(BF16_FORM, &draws.tensor(vec![256, 256]))];
    let fins: [Finish; 4] = [
        |_x, p| p.act(Act::Tanh),
        |_x, p| p.act(Act::Silu),
        |x, p| x.add(&p),
        |x, p| p.act(Act::Silu).mul(x),
    ];
    for fin in fins {
        let g = linear(256, 256, fin);
        for rows in [8usize, 16] {
            let x = draws.tensor(vec![rows, 256]);
            let e = format!("fewrow_metal_{rows}_16_8_p");
            check(&g, &ws, x, &base, &e, 1e-4);
        }
    }
    // Grid split-K parity with and without post-ops.
    let sk = tuned(&base, &["fewrow_metal:sk_goal=240"]);
    for n in [32u64, 384] {
        let ws = [rounded(BF16_FORM, &draws.tensor(vec![n as usize, 5120]))];
        for (post, tol) in [(0u32, 1e-5f32), (5, 1e-4), (7, 1e-4), (8, 1e-4)] {
            let g = dense(5120, n, post);
            for rows in [12usize, 20] {
                let mut xs = vec![draws.tensor(vec![rows, 5120])];
                if post >= 7 {
                    xs.push(draws.tensor(vec![rows, n as usize]));
                }
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &sk).unwrap();
                assert!(
                    names(&plan) == ["fewrow_metal_bf16", "fewrow_metal_reduce"]
                        && grid(&plan.steps[0]).1 > 1
                );
                let (got, want) = (
                    run_floats(plan, &settings, &ws, &xs),
                    run(&g, &ws, 0, &xs).unwrap(),
                );
                let (gv, wv) = (got.floats().unwrap(), want[0].floats().unwrap());
                let sc = wv.iter().fold(1f32, |a, v| a.max(v.abs()));
                assert!(gv.iter().all(|v| v.is_finite()) && max_abs_diff(gv, wv) <= tol * sc);
            }
        }
    }
}
