//! Verifies native Metal simdgroup_matrix prefill matmul across supported forms.

mod common;

use tessera_linear as _;
use tessera_metal_linear as _;

use common::*;
use tessera_graph::DimName::{Hidden, Rows, Vocab};
use tessera_graph::{DType, Dim, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Limits, Pins, Platform, Shape, lower};
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Weights};

/// One step-entry matmul of `k` inputs to `n` vocab outputs.
fn vocab(max_rows: u64, k: u64, n: u64) -> Graph {
    let model = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Vocab, n),
    ]);
    let [x] = model.entry(
        EntryKind::Step,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        }],
    );
    let mut path = vec![PathSeg::Field("w".into())];
    let w_sym = Linear::declare(&model, &mut path, &[Hidden.into(), Vocab.into()]);
    let out = x.matmul(&w_sym);
    model.finish([(Role::Logits, &out)])
}

/// Weights pinned to the form named `name`.
fn pins(name: &str) -> Pins {
    Pins {
        weights: named(name).unwrap(),
        ..Default::default()
    }
}

#[test]
fn mm_metal_matches() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(97);
    let forms = [
        ("f16", false, 64usize, 5e-2f32),
        ("bf16", false, 32, 0.1),
        ("fp8", false, 32, 0.4),
        ("mxfp8", true, 9, 0.4),
        ("q8_0", true, 9, 0.1),
        ("int4_g32", true, 9, 0.5),
        ("q4_0", true, 9, 0.5),
    ];
    let shapes = [
        (11usize, 19usize, 32usize),
        (16, 128, 64),
        (32, 64, 64),
        (37, 131, 96),
        (71, 73, 37),
    ];
    for &(m, n, k) in &shapes {
        let g = vocab(m as u64, k as u64, n as u64);
        let x_t = [Tensor::f32(
            vec![m, k],
            (0..m * k).map(|_| draws.draw() * 0.5).collect(),
        )];
        let w_t = [Tensor::f32(
            vec![n, k],
            (0..n * k).map(|_| draws.draw() * 0.5).collect(),
        )];
        let want = run(&g, &w_t, 0, &x_t).unwrap();
        for &(fname, block, min_m, tol) in &forms {
            if m < min_m || (block && !k.is_multiple_of(32)) {
                continue;
            }
            let dev_new = Device::guess(&settings)
                .favoring("mm_metal")
                .pinned(pins(fname));
            let plan_new = lower(&g, 0, &[(Rows, m as u64)], &dev_new).unwrap();
            assert!(
                names(&plan_new).contains(&"mm_metal"),
                "expected mm_metal for {fname} {m}x{n}x{k}"
            );
            let got = run_floats(plan_new, &settings, &w_t, &x_t);

            // Check exact F32 parity against baseline Metal kernel.
            let dev_base = Device::guess(&settings)
                .without("mm_metal")
                .pinned(pins(fname));
            let plan_base = lower(&g, 0, &[(Rows, m as u64)], &dev_base).unwrap();
            let base = run_floats(plan_base, &settings, &w_t, &x_t);

            let off_base = max_abs_diff(got.floats().unwrap(), base.floats().unwrap());
            assert!(
                off_base < 5e-4,
                "{fname} {m}x{n}x{k}: off vs baseline {off_base:e}"
            );
            let off_ref = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                off_ref < tol,
                "{fname} {m}x{n}x{k}: off vs interp {off_ref:e}"
            );
        }
    }
}

#[test]
fn small_tile_select() {
    let g = vocab(64, 2304, 1024);
    let m4 = m4_pro(false);
    let cases = [
        ("int4_g32", 9u64, "mm16_int4_g32", 32usize, 6_912usize),
        ("int4_g32", 16, "mm16_int4_g32", 32, 6_912),
        ("mxfp8", 12, "mm16_mxfp8", 32, 6_912),
        ("q8_0", 15, "mm16_q8_0", 32, 6_912),
        ("q4_0", 16, "mm16_q4_0", 32, 6_912),
        ("int4_g32", 17, "mm32_int4_g32", 16, 13_824),
        ("int4_g32", 33, "mm64_int4_g32", 16, 18_432),
        ("bf16", 32, "mm32_bf16", 16, 7_680),
        ("bf16", 33, "mm64_bf16", 16, 10_240),
    ];
    for (fname, m, want_entry, want_across, want_smem) in cases {
        let dev = Device::guess(&host())
            .on(m4.clone())
            .favoring("mm_metal")
            .pinned(pins(fname));
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let step = &p.steps[0];
        assert_eq!(step.rule, "mm_metal", "{fname} m={m}");
        assert_eq!(step.kernel.source().entry(), want_entry, "{fname} m={m}");
        assert_eq!(step.kernel.needs().group_bytes, want_smem, "{fname} m={m}");
        let launch = step.kernel.launches(step).remove(0);
        let Shape::Grid { across, .. } = launch.shape else {
            panic!("grid launch");
        };
        assert_eq!(across, want_across, "{fname} m={m}");
    }
    // BF16 wins exact mode and yields under Bf16 compute.
    let dev_f32 = Device::guess(&host()).on(m4.clone()).pinned(pins("bf16"));
    assert_eq!(
        lower(&g, 0, &[(Rows, 64)], &dev_f32).unwrap().steps[0].rule,
        "mm_metal"
    );
    let dev_bf16 = Device::guess(&host())
        .on(Platform {
            limits: Limits {
                msl_bfloat: true,
                ..Limits::assumed()
            },
            ..m4
        })
        .pinned(pins("bf16"))
        .with_compute(tessera_lower::Compute::Bf16);
    assert_eq!(
        lower(&g, 0, &[(Rows, 64)], &dev_bf16).unwrap().steps[0].rule,
        "tiled_metal"
    );
}
