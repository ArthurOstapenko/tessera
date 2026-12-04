//! Lowering and parity for fused RMS mix rules.

use tessera_rules as _;

use tessera_graph::DimName::{Experts, Hidden, Rows, TopK};
use tessera_graph::{DType, Dim, Graph, Op, PathSeg, Placement, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

/// The mix graph, plain and with a split table.
fn mix_graphs(topk: usize, experts: usize, width: usize) -> (Graph, Graph) {
    let m = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(TopK, topk as u64),
        Dim::fixed(Experts, experts as u64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let [x, ids, w] = m.entry(
        EntryKind::Forward,
        [
            port(TensorType::new([Rows, TopK, Hidden], DType::F32)),
            port(TensorType::new([Rows, TopK], DType::U32)),
            port(TensorType::new([Rows, TopK], DType::F32)),
        ],
    );
    let seg = [PathSeg::Field("expert_norm".into())];
    let tbl = m.weight(&seg, TensorType::new([Experts, Hidden], DType::F32));
    let out = x.rms(1e-6).mul(&tbl.gather(&ids)).mix(1, &w);
    let base = m.finish([(Role::Logits, &out)]);
    let mut sharded = base.clone();
    sharded.weights[0].ty.placement = Placement::split(0);
    for n in &mut sharded.nodes {
        if n.op == Op::Weight(0) {
            n.ty.placement = Placement::split(0);
        }
    }
    (base, sharded)
}

fn check_rms_mix(rows: usize, topk: usize, experts: usize, width: usize, want_steps: &[&str]) {
    let m = Model::new(vec![
        Dim::bounded(Rows, rows.max(8) as u64),
        Dim::fixed(TopK, topk as u64),
        Dim::fixed(Experts, experts as u64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let x_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, TopK, Hidden], DType::F32),
    };
    let id_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, TopK], DType::U32),
    };
    let w_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, TopK], DType::F32),
    };
    let tbl_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Experts, Hidden], DType::F32),
    };
    let [x, ids, w, tbl] = m.entry(EntryKind::Forward, [x_port, id_port, w_port, tbl_port]);
    let out = x.rms(1e-6).mul(&tbl.gather(&ids)).mix(1, &w);
    let g = m.finish([(Role::Logits, &out)]);

    let mut noise = Noise(41 + rows as u64 + width as u64);
    let x_t = draw(vec![rows, topk, width], &mut noise);
    let id_t = Tensor::u32(
        vec![rows, topk],
        (0..rows * topk)
            .map(|i| ((i * 3 + 1) % experts) as u32)
            .collect(),
    );
    let w_t = draw(vec![rows, topk], &mut noise);
    let tbl_t = draw(vec![experts, width], &mut noise);
    let want = run(
        &g,
        &[],
        0,
        &[x_t.clone(), id_t.clone(), w_t.clone(), tbl_t.clone()],
    )
    .unwrap();

    for settings in runs() {
        for (form, tol) in [(F32_FORM, 1e-5f32), (BF16_FORM, 3e-2f32)] {
            let dev = Device::guess(&settings).pinned(Pins::all(form));
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            if dev.platform.limits.lanes >= 4 {
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                for &want_step in want_steps {
                    assert!(
                        names.contains(&want_step),
                        "expected {want_step} on {:?}, got {names:?}",
                        dev.platform.backend
                    );
                }
            }
            let mut exe = open(plan, &settings).unwrap();
            let got = exe
                .run(&[x_t.view(), id_t.view(), w_t.view(), tbl_t.view()])
                .unwrap();
            assert!(
                max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < tol,
                "rows={rows} width={width} form={} backend={:?}",
                form.name(),
                dev.platform.backend
            );
        }
    }
}

#[test]
fn rms_gather_mix_matches() {
    check_rms_mix(4, 4, 8, 64, &["rms_gather_mix"]);
}

#[test]
fn rms_scale_mix_small() {
    check_rms_mix(1, 8, 16, 64, &["rms_mix_scales", "rms_scale_mix"]);
    check_rms_mix(2, 8, 16, 8192, &["rms_mix_scales", "rms_scale_mix"]);
}

#[test]
fn rms_mix_ep_sharded() {
    let (rows, topk, experts, width) = (4usize, 4usize, 16usize, 64usize);
    let (base, sharded) = mix_graphs(topk, experts, width);

    let mut noise = Noise(77);
    let x_t = draw(vec![rows, topk, width], &mut noise);
    // Covers all-unowned row 0 and single-rank row 1.
    let id_t = Tensor::u32(
        vec![rows, topk],
        vec![4, 7, 9, 14, 8, 9, 10, 11, 0, 5, 10, 15, 1, 2, 12, 13],
    );
    let w_t = draw(vec![rows, topk], &mut noise);
    let tbl_t = draw(vec![experts, width], &mut noise);
    let want = run(
        &base,
        std::slice::from_ref(&tbl_t),
        0,
        &[x_t.clone(), id_t.clone(), w_t.clone()],
    )
    .unwrap();
    let want_f = want[0].floats().unwrap();

    for (knob, want_step) in [
        (None, "rms_gather_mix"),
        (Some("rms_gather_mix:cache_trips=0"), "rms_gather_mix"),
        (
            Some("rms_gather_mix:min_rows=8,rms_scale_mix:max_rows=8"),
            "rms_scale_mix",
        ),
    ] {
        for settings in runs() {
            let forms: Vec<(&'static dyn tessera_lower::form::Load, f32)> =
                if knob == Some("rms_gather_mix:cache_trips=0") {
                    vec![(F32_FORM, 1e-5f32)]
                } else {
                    vec![(F32_FORM, 1e-5f32), (BF16_FORM, 3e-2f32)]
                };
            for (form, tol) in forms {
                let mut sum = vec![0.0f32; rows * width];
                for rank in 0..4u32 {
                    let mut dev = Device::guess(&settings)
                        .pinned(Pins::all(form))
                        .ranked(vec![0; 4])
                        .as_rank(rank);
                    if let Some(k) = knob {
                        for spec in k.split(',') {
                            dev.knobs.parse(spec).unwrap();
                        }
                    }
                    let plan = lower(&sharded, 0, &[(Rows, rows as u64)], &dev).unwrap();
                    let share = plan.share(0).expect("expert_norm should be split");
                    assert_eq!(
                        (share.axis, share.first, share.count),
                        (0, rank as usize * (experts / 4), experts / 4)
                    );
                    if dev.platform.limits.lanes >= 4 {
                        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                        assert!(
                            names.contains(&want_step),
                            "expected {want_step} for knob={knob:?}, got {names:?}"
                        );
                    }
                    let mut exe = open(plan, &settings).unwrap();
                    exe.load(0, tbl_t.view()).unwrap();
                    let got = exe.run(&[x_t.view(), id_t.view(), w_t.view()]).unwrap();
                    for (acc, &v) in sum.iter_mut().zip(got[0].floats().unwrap()) {
                        *acc += v;
                    }
                }
                let diff = max_abs_diff(&sum, want_f);
                assert!(
                    diff < tol,
                    "ep sharded knob={knob:?} form={} diff={diff:e}",
                    form.name()
                );
            }
        }
    }
}

#[test]
fn gather_split_matches() {
    let (mut noise, experts, width, rows) = (Noise(131), 16usize, 64usize, 8usize);
    let m = Model::new(vec![
        Dim::bounded(Rows, 32),
        Dim::fixed(Experts, experts as u64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let [ids] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows], DType::U32),
        }],
    );
    let seg = [PathSeg::Field("table".into())];
    let tbl = m.weight(&seg, TensorType::new([Experts, Hidden], DType::F32));
    let base = m.finish([(Role::Logits, &tbl.gather(&ids))]);
    let mut sharded = base.clone();
    sharded.weights[0].ty.placement = Placement::split(0);
    for n in &mut sharded.nodes {
        if n.op == Op::Weight(0) {
            n.ty.placement = Placement::split(0);
        }
    }
    let w_t = draw(vec![experts, width], &mut noise);
    let id_vals: Vec<u32> = (0..rows)
        .map(|r| if r + 1 == rows { experts + 1 } else { (r * 3 + 2) % experts } as u32)
        .collect();
    let id_t = Tensor::u32(vec![rows], id_vals);
    let want = run(
        &base,
        std::slice::from_ref(&w_t),
        0,
        std::slice::from_ref(&id_t),
    )
    .unwrap();
    for settings in runs() {
        let mut sum = vec![0.0f32; rows * width];
        for rank in 0..4u32 {
            let dev = Device::guess(&settings)
                .pinned(Pins::all(F32_FORM))
                .ranked(vec![0; 4])
                .as_rank(rank);
            let plan = lower(&sharded, 0, &[(Rows, rows as u64)], &dev).unwrap();
            let mut exe = open(plan, &settings).unwrap();
            exe.load(0, w_t.view()).unwrap();
            for (acc, &v) in sum
                .iter_mut()
                .zip(exe.run(&[id_t.view()]).unwrap()[0].floats().unwrap())
            {
                *acc += v;
            }
        }
        assert!(max_abs_diff(&sum, want[0].floats().unwrap()) < 1e-5);
    }
}

#[test]
fn rms_scale_fuses_gather() {
    let (rows, topk, experts, width) = (2usize, 8usize, 16usize, 64usize);
    let (base, sharded) = mix_graphs(topk, experts, width);

    let mut noise = Noise(91);
    let x_t = draw(vec![rows, topk, width], &mut noise);
    // Row 0 skips rank 0, row 1 hits all ranks.
    let id_t = Tensor::u32(
        vec![rows, topk],
        vec![4, 5, 6, 7, 8, 9, 12, 15, 0, 1, 5, 6, 9, 10, 13, 14],
    );
    let w_t = draw(vec![rows, topk], &mut noise);
    let tbl_t = draw(vec![experts, width], &mut noise);
    let want = run(
        &base,
        std::slice::from_ref(&tbl_t),
        0,
        &[x_t.clone(), id_t.clone(), w_t.clone()],
    )
    .unwrap();
    let want_f = want[0].floats().unwrap();

    for settings in runs() {
        for (form, tol) in [(F32_FORM, 1e-5f32), (BF16_FORM, 3e-2f32)] {
            let mut sum = vec![0.0f32; rows * width];
            for rank in 0..4u32 {
                let dev = Device::guess(&settings)
                    .pinned(Pins::all(form))
                    .ranked(vec![0; 4])
                    .as_rank(rank);
                let plan = lower(&sharded, 0, &[(Rows, rows as u64)], &dev).unwrap();
                if dev.platform.limits.lanes >= 4 {
                    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    assert!(names.contains(&"rms_mix_scales"), "got {names:?}");
                    assert!(names.contains(&"rms_scale_mix"), "got {names:?}");
                    assert!(
                        !names.iter().any(|n| n.contains("gather")),
                        "gather should be fused, got {names:?}"
                    );
                }
                let mut exe = open(plan, &settings).unwrap();
                exe.load(0, tbl_t.view()).unwrap();
                let got = exe.run(&[x_t.view(), id_t.view(), w_t.view()]).unwrap();
                for (acc, &v) in sum.iter_mut().zip(got[0].floats().unwrap()) {
                    *acc += v;
                }
            }
            let diff = max_abs_diff(&sum, want_f);
            assert!(diff < tol, "form={} diff={diff:e}", form.name());
        }
    }
}
