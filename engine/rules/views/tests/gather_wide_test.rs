//! Parity tests for vectorized gather and kept_gather across forms.

use tessera_kernels as _;
use tessera_views as _;

use std::slice::from_ref;
use tessera_graph::DimName::{Context, Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored, named};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, Shape, lower};
use tessera_rule_cases::testing::{gap, names, opened, rule_step, run_step, tuned};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

#[test]
fn gather_wide_matches_cpu() {
    let mut noise = Noise(101);
    let forms: [&'static dyn Stored; 5] = [
        F32_FORM,
        BF16_FORM,
        FP8_FORM,
        named("q8_0").unwrap(),
        named("q4_0").unwrap(),
    ];
    for &(vocab, width, rows) in &[(16usize, 64usize, 7usize), (12, 7, 5)] {
        let g = graphs::table(&[Dim::bounded(Rows, 32)], vocab as u64, width as u64);
        let w_raw = noise.tensor(vec![vocab, width]);
        // Include an out-of-bounds id to verify zero-fill.
        let id_vals = (0..rows)
            .map(|r| if r + 1 == rows { vocab + 2 } else { (r * 3) % vocab } as u32)
            .collect();
        let ids_t = Tensor::u32(vec![rows], id_vals);
        for &form in &forms {
            if width == 7 && form.name().starts_with('q') {
                continue;
            }
            let w_ref = Tensor::f32(w_raw.shape.clone(), form.roundtrip(w_raw.floats().unwrap()));
            let want = run(&g, from_ref(&w_ref), 0, from_ref(&ids_t)).unwrap();
            for settings in runs() {
                let device = Device::guess(&settings).pinned(Pins::all(form));
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
                let diff = gap(plan, &settings, from_ref(&w_ref), from_ref(&ids_t), &want);
                assert!(diff < 1e-4, "gather w={width} {}: {diff:e}", form.name());
            }
        }
    }
}

#[test]
fn kept_gather_wide_matches() {
    let mut noise = Noise(107);
    let layouts: [&'static dyn Layout; 2] = [kept::DENSE, &kept::PAGED16];
    let cases = [
        (F32_FORM, false),
        (BF16_FORM, false),
        (BF16_FORM, true),
        (FP8_FORM, false),
    ];
    for &feat in &[64usize, 7usize] {
        let model = Model::new(vec![
            Dim::bounded(Seqs, 4),
            Dim::bounded(Rows, 16),
            Dim::bounded(Context, 32),
            Dim::fixed(Hidden, feat as u64),
        ]);
        let ty = TensorType::new([Rows], DType::U32);
        let [slots, positions] = [Role::Slots, Role::Positions].map(|role| Port {
            role,
            ty: ty.clone(),
        });
        let ports = [graphs::floats([Rows, Hidden]), slots, positions];
        let [vals, slots, positions] = model.entry(EntryKind::Step, ports);
        let cache = model.kept(TensorType::new([Seqs, Context, Hidden], DType::F32));
        let out = vals.append(&cache, [&slots, &positions]).gather(&slots);
        let g = model.finish([(Role::Logits, &out)]);
        for (form, bf_out) in cases {
            let tol = match form.name() {
                "f32" => 1e-4,
                "bf16" => 5e-2,
                _ => 0.3,
            };
            let mut pins = if form.name() == "f32" {
                Pins::default()
            } else {
                Pins::default().kept(form)
            };
            if bf_out {
                pins = pins.activations(BF16_FORM).outputs(BF16_FORM);
            }
            for &layout in &layouts {
                for settings in runs() {
                    let mut store = Store::default();
                    let inputs = [
                        noise.tensor(vec![6, feat]),
                        Tensor::u32(vec![6], vec![0, 0, 0, 1, 1, 2]),
                        Tensor::u32(vec![6], vec![0, 1, 2, 0, 1, 0]),
                    ];
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    let plan =
                        lower(&g, 0, &[(Seqs, 4), (Rows, 6), (Context, 3)], &device).unwrap();
                    let step = rule_step(&plan, "gather", Some("kept_gather"));
                    assert_eq!(step.write.form.name(), if bf_out { "bf16" } else { "f32" });
                    let suf = if feat.is_multiple_of(4) { "_x4" } else { "" };
                    let lnm = layout.name();
                    let want_entry = match (form.name(), bf_out) {
                        ("f32", false) => format!("plan_kept_gather{suf}_{lnm}"),
                        (f, false) => format!("plan_kept_gather{suf}_{lnm}_{f}"),
                        (f, true) => format!("plan_kept_gather{suf}_{lnm}_{f}_bf16"),
                    };
                    assert_eq!(step.kernel.source().entry(), want_entry);
                    assert!(plan.index_table.is_none());
                    let got = run_step(&mut *opened(plan, &settings, &[]), &inputs);
                    let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                    assert!(
                        diff < tol,
                        "kept_gather feat={feat} {} {lnm}: {diff:e}",
                        form.name()
                    );
                }
            }
        }
    }
}

#[test]
fn gather_vector_width() {
    for (width, vector, suffix, span) in [
        (12, 1, "", 1),
        (12, 2, "_x2", 2),
        (12, 4, "_x4", 4),
        (12, 3, "_x3", 3),
        (7, 2, "", 1),
        (10, 2, "_x2", 2),
        (10, 4, "", 1),
    ] {
        let g = graphs::table(&[Dim::fixed(Rows, 3)], 13, width);
        let dev = Device::guess(&host()).favoring("gather");
        let dev = tuned(&dev, &[format!("gather:vector={vector}")]);
        let plan = lower(&g, 0, &[], &dev).unwrap();
        let step = rule_step(&plan, "gather", None);
        assert_eq!(step.kernel.source().entry(), format!("plan_gather{suffix}"));
        let expected = 3 * width as usize / span;
        assert_eq!(step.kernel.launches(step)[0].shape, Shape::Line(expected));
        let ws = [Noise(3).tensor(vec![13, width as usize])];
        let ids = Tensor::u32(vec![3], vec![12, 0, 5]);
        let want = run(&g, &ws, 0, from_ref(&ids)).unwrap();
        for s in runs() {
            let diff = gap(plan.clone(), &s, &ws, from_ref(&ids), &want);
            assert_eq!(diff, 0.0, "{vector}");
        }
    }
}

#[test]
fn tables_keep_forms() {
    let dims = [
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::bounded(Context, 16),
    ];
    let sizes = [(Seqs, 2), (Rows, 3), (Context, 5)];
    let g = graphs::table(&dims, 32, 16);
    let guess = Device::guess(&host());
    let narrow = guess.clone().pinned(Pins::all(BF16_FORM));
    assert!(names(&lower(&g, 0, &sizes, &narrow).unwrap()).contains(&"gather_bf16"));
    // A table pinned f32 stays f32.
    let pins = Pins::all(BF16_FORM).pin("embed", F32_FORM);
    let plan = lower(&g, 0, &sizes, &guess.pinned(pins)).unwrap();
    assert_eq!(names(&plan), ["gather"]);
}
