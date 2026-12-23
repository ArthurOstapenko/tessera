//! Parity, narrow-form, and safety tests for `add_rms_norm`.

use tessera_kernels as _;
use tessera_rows as _;

use tessera_graph::DimName::{Heads, Hidden, Rows, Seqs};
use tessera_graph::{Dim, Graph};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Device, Pins, Site, lower};
use tessera_rule_cases::testing::{cuda_gpu, inputs, parity};
use tessera_testkit::graphs::floats;
use tessera_testkit::{Noise, fill};
use tessera_trace::{Act, EntryKind, Model, Norm, Role, Vector, Weights, declare};

#[derive(Weights)]
struct NormWeight {
    #[shape(Hidden)]
    w: Norm,
}

/// GPU platform with a chip model for cost-based lowering.
fn gpu_device() -> Device {
    Device::default().on(cuda_gpu(""))
}

/// Residual add and RMS norm graph with optional live residual.
fn res_norm_graph(width: u64, weighted: bool, add3: bool, save_sum: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 2048), Dim::fixed(Hidden, width)]);
    let nw: NormWeight = declare(&m);
    let p = || floats([Rows, Hidden]);
    let [x, a, b] = m.entry(EntryKind::Forward, [p(), p(), p()]);
    let h = if add3 { x.add(&a.add(&b)) } else { x.add(&a) };
    let normed = if weighted {
        h.rms_norm(&nw.w, 1e-5)
    } else {
        h.rms(1e-5)
    };
    match save_sum {
        true => m.finish([(Role::Logits, &normed), (Role::Logits, &h)]),
        false => m.finish([(Role::Logits, &normed)]),
    }
}

/// Runs `g` against `tessera_interp` and checks output parity.
fn assert_parity(
    g: &Graph,
    rows: u64,
    device: &Device,
    tol: f32,
    check_plan: impl FnOnce(&tessera_lower::Plan),
) {
    let sizes = [(Rows, rows)];
    let mut noise = Noise(42);
    let fill_w = |w: &tessera_graph::Weight| fill(g, &w.ty, &sizes, &mut noise).unwrap();
    let weights: Vec<Tensor> = g.weights.iter().map(fill_w).collect();
    let inputs = inputs(g, &sizes, &mut noise);
    let plan = lower(g, 0, &sizes, device).unwrap();
    check_plan(&plan);
    parity(g, &weights, &inputs, tol, "", |_| plan.clone());
}

/// Parity of one `kernel` step with `also` extra outputs.
fn one_step(g: &Graph, rows: u64, kernel: &str, also: usize) {
    assert_parity(g, rows, &gpu_device(), 1e-4, |plan| {
        assert_eq!(plan.steps.len(), 1, "expected 1 launch: {:?}", plan.steps);
        assert_eq!(plan.steps[0].kernel.name(), kernel);
        assert_eq!(plan.steps[0].also.len(), also);
    });
}

#[test]
fn res_norm_parity() {
    // Width, rows, weighted, three addends, sum saved, kernel.
    for (width, rows, weighted, add3, save, want) in [
        (6144, 1, true, false, true, "block_add_norm_save"),
        (1024, 4, true, false, true, "block_add_norm_save"),
        (512, 20, true, false, true, "lane_add_norm_save"),
        (64, 1, false, false, true, "lane_add_rms_save"),
        (9216, 1, true, false, true, "block_add_norm_save"),
        // MoE residual, then the final norm.
        (1024, 2, true, true, true, "block_add3_norm_save"),
        (1024, 1, true, true, false, "block_add3_norm"),
        (64, 3, true, false, false, "lane_add_norm"),
    ] {
        let g = res_norm_graph(width, weighted, add3, save);
        one_step(&g, rows, want, save as usize);
    }
}

#[test]
fn narrow_form_parity() {
    let g = res_norm_graph(512, true, false, true);
    // Bf16 or fp8 activations with an f32 residual stream.
    for (act, tol) in [(BF16_FORM, 2e-2), (FP8_FORM, 2e-1)] {
        let pins = Pins::all(BF16_FORM)
            .activations(act)
            .site(Site::Residual, F32_FORM);
        assert_parity(&g, 2, &gpu_device().pinned(pins), tol, |plan| {
            assert!(plan.steps.iter().any(|s| s.rule == "add_rms_norm"));
        });
    }
    // All bf16 outputs so pass 2 recomputes in f32.
    let pins_bf16 = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    assert_parity(&g, 2, &gpu_device().pinned(pins_bf16), 5e-2, |plan| {
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].rule, "add_rms_norm");
        assert_eq!(plan.steps[0].also.len(), 1);
    });
}

#[test]
fn early_reader_parity() {
    // An earlier outside reader of `h` blocks fusion safely.
    let m = Model::new(vec![Dim::bounded(Rows, 8), Dim::fixed(Hidden, 64)]);
    let nw: NormWeight = declare(&m);
    let [x, a] = m.entry(
        EntryKind::Forward,
        [floats([Rows, Hidden]), floats([Rows, Hidden])],
    );
    let h = x.add(&a);
    let early = h.act(Act::Silu);
    let normed = h.rms_norm(&nw.w, 1e-5);
    let g = m.finish([(Role::Logits, &early.add(&normed))]);
    assert_parity(&g, 2, &gpu_device(), 1e-4, |plan| {
        assert!(plan.steps.iter().all(|s| s.rule != "add_rms_norm"));
    });
}

/// Standalone RMS norm graph for cached lane and block paths.
fn solo_norm_graph(max_rows: u64, width: u64, weighted: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, width),
    ]);
    let nw: NormWeight = declare(&m);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let normed = if weighted {
        x.rms_norm(&nw.w, 1e-5)
    } else {
        x.rms(1e-5)
    };
    m.finish([(Role::Logits, &normed)])
}

#[test]
fn cached_lane_norm_parity() {
    for (width, rows, weighted, want) in [
        (128, 32, true, "lane_norm"),
        (512, 32, false, "lane_rms"),
        (1536, 32, true, "block_norm"),
        (6144, 2, true, "block_norm"),
        (12288, 2, true, "block_norm"),
    ] {
        let g = solo_norm_graph(64, width, weighted);
        one_step(&g, rows, want, 0);
    }
    // Fused add_rms_norm still beats map + cached block_norm at 2048 rows.
    let g = res_norm_graph(6144, true, false, true);
    let plan = lower(&g, 0, &[(Rows, 2048)], &gpu_device()).unwrap();
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].kernel.name(), "block_add_norm_save");
}

#[test]
fn plus_one_rms_parity() {
    #[derive(Weights)]
    struct FlatW {
        #[shape(Hidden)]
        w: Vector,
    }
    #[derive(Weights)]
    struct GroupW {
        #[shape(Heads * Hidden)]
        w: Vector,
    }
    let run = |grouped: bool, width: u64, add: bool, rows: u64, want: &str| {
        let mut dims = vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)];
        if grouped {
            dims.insert(1, Dim::fixed(Heads, 4));
        }
        let m = Model::new(dims);
        let w = if grouped {
            declare::<GroupW>(&m).w
        } else {
            declare::<FlatW>(&m).w
        };
        let p = || {
            if grouped {
                floats([Rows, Heads, Hidden])
            } else {
                floats([Rows, Hidden])
            }
        };
        let (h, save) = if add {
            let [x, a] = m.entry(EntryKind::Forward, [p(), p()]);
            (x.add(&a), true)
        } else {
            let [x] = m.entry(EntryKind::Forward, [p()]);
            (x, false)
        };
        let r = if grouped {
            h.rms(1e-5).reshape(vec![Rows.into(), Heads * Hidden])
        } else {
            h.rms(1e-5)
        };
        let out = r.add(&r.mul_vector(&w));
        let g = if save {
            m.finish([(Role::Logits, &out), (Role::Logits, &h)])
        } else {
            m.finish([(Role::Logits, &out)])
        };
        one_step(&g, rows, want, usize::from(save));
    };
    run(false, 128, false, 8, "lane_norm1");
    run(false, 1536, false, 4, "block_norm1");
    run(false, 1536, true, 4, "block_add_norm1_save");
    run(true, 128, false, 4, "lane_norm1");
    run(true, 1536, true, 2, "block_add_norm1_save");
}

/// The plan is one `pair_rms_concat` step.
fn one_pair(plan: &tessera_lower::Plan) {
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].rule, "pair_rms_concat");
}

#[test]
fn pair_rms_parity() {
    let device = gpu_device();
    for (rows, width) in [(1u64, 2304u64), (8, 2304), (4, 128)] {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)]);
        let [a, b] = m.entry(
            EntryKind::Forward,
            [floats([Rows, Hidden]), floats([Rows, Hidden])],
        );
        let g = m.finish([(Role::Logits, &a.rms(1e-6).concat(&b.rms(1e-5)))]);
        assert_parity(&g, rows, &device, 1e-5, one_pair);
    }
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Seqs, 24),
        Dim::fixed(Hidden, 2304),
    ]);
    let p = || floats([Rows, Seqs, Hidden]);
    let [a, b] = m.entry(EntryKind::Forward, [p(), p()]);
    let sa = a.slice(1, 3u64, 1u64).reshape([Rows, Hidden]);
    let sb = b.slice(1, 17u64, 1u64).reshape([Rows, Hidden]);
    let g = m.finish([(Role::Logits, &sa.rms(1e-6).concat(&sb.rms(1e-6)))]);
    for rows in [1u64, 16] {
        assert_parity(&g, rows, &device, 1e-5, one_pair);
    }
}

#[test]
fn trips_are_counted() {
    // Walking a row opens a line every sixteen floats.
    let norm = tessera_rows::RmsNorm {
        rows: 4,
        width: 64,
        eps: 1e-5,
        weighted: true,
        w_form: tessera_lower::form::F32_FORM,
    };
    let trip = tessera_lower::Kernel::load(&norm, 64).unwrap().trip;
    assert_eq!((trip.loads, trip.stores), (3.0, 1.0));
    assert!((trip.fresh - 1.0 / 16.0).abs() < 1e-9, "{trip:?}");
    assert_eq!(trip.special, 0.0, "the root lies outside the loops");
}
