//! Verifies native Metal simdgroup_matrix prefill matmul across supported forms.

use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_graph::DimName::{Hidden, Rows, Vocab};
use tessera_graph::{DType, Dim, PathSeg, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Backend, Device, Limits, Pick, Pins, Platform, Shape, Source, View, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Weights};

#[test]
fn mm_metal_matches() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| matches!(s.backend, Pick::Gpu(Backend::Metal)))
    else {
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
        let model = Model::new(vec![
            Dim::bounded(Rows, m as u64),
            Dim::fixed(Hidden, k as u64),
            Dim::fixed(Vocab, n as u64),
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
        let g = model.finish([(Role::Logits, &out)]);
        let x_t = Tensor::f32(vec![m, k], (0..m * k).map(|_| draws.draw() * 0.5).collect());
        let w_t = Tensor::f32(vec![n, k], (0..n * k).map(|_| draws.draw() * 0.5).collect());
        let want = run(
            &g,
            std::slice::from_ref(&w_t),
            0,
            std::slice::from_ref(&x_t),
        )
        .unwrap();
        let views: Vec<View> = vec![x_t.view()];
        for &(fname, block, min_m, tol) in &forms {
            if m < min_m || (block && !k.is_multiple_of(32)) {
                continue;
            }
            let form = named(fname).unwrap();
            let pins = Pins {
                weights: form,
                ..Default::default()
            };
            let dev_new = Device::guess(&settings)
                .favoring("mm_metal")
                .pinned(pins.clone());
            let plan_new = lower(&g, 0, &[(Rows, m as u64)], &dev_new).unwrap();
            assert!(
                plan_new.steps.iter().any(|s| s.kernel.name() == "mm_metal"),
                "expected mm_metal for {fname} {m}x{n}x{k}"
            );
            let mut r_new = open(plan_new, &settings).unwrap();
            r_new.load(0, w_t.view()).unwrap();
            let got = r_new.run(&views).unwrap().remove(0);

            // Check exact F32 parity against baseline Metal kernel.
            let dev_base = Device::guess(&settings).without("mm_metal").pinned(pins);
            let plan_base = lower(&g, 0, &[(Rows, m as u64)], &dev_base).unwrap();
            let mut r_base = open(plan_base, &settings).unwrap();
            r_base.load(0, w_t.view()).unwrap();
            let base = r_base.run(&views).unwrap().remove(0);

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
    let model = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, 2304),
        Dim::fixed(Vocab, 1024),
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
    let g = model.finish([(Role::Logits, &out)]);
    let m4 = Platform {
        backend: "metal".into(),
        arch: "apple9".into(),
        name: "Apple M4 Pro".into(),
        units: 20,
        bandwidth: 273e9,
        ..Platform::assumed(Limits::assumed())
    };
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
            .pinned(Pins {
                weights: named(fname).unwrap(),
                ..Default::default()
            });
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let step = &p.steps[0];
        assert_eq!(step.rule, "mm_metal", "{fname} m={m}");
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("fixed metal source");
        };
        assert_eq!(entry, want_entry, "{fname} m={m}");
        assert_eq!(step.kernel.needs().group_bytes, want_smem, "{fname} m={m}");
        let launch = step.kernel.launches(step).remove(0);
        let Shape::Grid { across, .. } = launch.shape else {
            panic!("grid launch");
        };
        assert_eq!(across, want_across, "{fname} m={m}");
    }
    // BF16 wins exact mode and yields under Bf16 compute.
    let bf16_pins = Pins {
        weights: named("bf16").unwrap(),
        ..Default::default()
    };
    let dev_f32 = Device::guess(&host())
        .on(m4.clone())
        .pinned(bf16_pins.clone());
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
        .pinned(bf16_pins)
        .with_compute(tessera_lower::Compute::Bf16);
    assert_eq!(
        lower(&g, 0, &[(Rows, 64)], &dev_bf16).unwrap().steps[0].rule,
        "tiled_metal"
    );
}
