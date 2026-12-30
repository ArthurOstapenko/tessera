//! Parity and form tests for warp- and block-parallel softmax.

use tessera_kernels as _;
use tessera_rows as _;

use std::slice::from_ref;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::{Device, Pins, Plan, lower};
use tessera_rule_cases::testing::{names, parity};
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{floats, unary};
use tessera_testkit::{Noise, fill};
use tessera_trace::{Act, EntryKind, Model, Port, Role};

/// Rows of `width`, maybe through silu, then softmax.
fn softmax_graph(width: usize, silu: bool) -> Graph {
    rows64(width as u64, |x| match silu {
        true => x.act(Act::Silu).softmax(),
        false => x.softmax(),
    })
}

/// Plans `g` on `dev` and checks parity on noise.
fn noise_parity(g: &Graph, rows: u64, seed: u64, dev: &Device, tol: f32, label: &str) -> Plan {
    let sizes = [(Rows, rows)];
    let inp = fill(g, &g.entries[0].inputs[0].ty, &sizes, &mut Noise(seed)).unwrap();
    let plan = lower(g, 0, &sizes, dev).unwrap();
    parity(g, &[], from_ref(&inp), tol, label, |_| plan.clone());
    plan
}

/// Rows of `width` floats, 64 at most, then `f`.
fn rows64(width: u64, f: impl FnOnce(&tessera_trace::Tensor) -> tessera_trace::Tensor) -> Graph {
    let dims = vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)];
    unary(dims, [Rows, Hidden], f)
}

#[test]
fn lane_softmax_parity() {
    let cases = [
        (3u64, 2usize, "lane_softmax"),
        (3, 17, "lane_softmax"),
        (4, 32, "lane_softmax"),
        (4, 128, "lane_softmax"),
        (4, 600, "block_softmax"),
        (2, 1024, "block_softmax"),
        (1, 10000, "block_softmax"),
    ];
    for (rows, width, want_kernel) in cases {
        let g = softmax_graph(width, false);
        let dev = Device::guess(&host()).favoring("lane_softmax");
        let label = format!("rows={rows} width={width}");
        let got = names(&noise_parity(&g, rows, 19, &dev, 1e-5, &label));
        assert!(got.contains(&want_kernel), "{label}: {got:?}");
    }

    // Narrow forms run directly without widen or narrow steps.
    let narrow_cases: [(&'static dyn Stored, &'static dyn Stored, f32); 3] = [
        (BF16_FORM, BF16_FORM, 2e-2),
        (BF16_FORM, F32_FORM, 2e-2),
        (FP8_FORM, F32_FORM, 1e-1),
    ];
    for (act, out_form, tol) in narrow_cases {
        for width in [64usize, 600, 9216] {
            let g = softmax_graph(width, true);
            let dev = Device::guess(&host())
                .favoring("lane_softmax")
                .pinned(Pins::all(act).activations(act).outputs(out_form));
            let label = format!("form {}->{} width={width}", act.name(), out_form.name());
            let plan = noise_parity(&g, 2, 23, &dev, tol, &label);
            let lane = plan.steps.iter().any(|s| s.rule == "lane_softmax");
            assert!(lane, "expected lane_softmax for {label}");
            assert!(!names(&plan).contains(&"widen"), "{label}");
        }
    }
}

#[test]
fn lane_softmax_neg_inf() {
    for width in [8usize, 64, 600, 9216] {
        let g = softmax_graph(width, false);
        let mut data = vec![f32::NEG_INFINITY; 2 * width];
        data[1] = 2.0;
        data[width - 1] = 3.0;
        data[width + 3] = -5.0;
        data[width + width / 2] = -2.0;
        let inp = Tensor::f32(vec![2, width], data);
        let dev = Device::guess(&host()).favoring("lane_softmax");
        let plan = lower(&g, 0, &[(Rows, 2)], &dev).unwrap();
        let label = format!("neg_inf width={width}");
        parity(&g, &[], from_ref(&inp), 1e-6, &label, |_| plan.clone());
    }
}

#[test]
fn load_keys_distinct() {
    use tessera_graph::DimName::{HeadDim, Heads};
    use tessera_graph::{Pairs, Shape};
    use tessera_lower::Platform;

    let cuda = Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let key_of = |g: &Graph, rows: u64, dev: &Device, want: &str| {
        let plan = lower(g, 0, &[(Rows, rows)], dev).unwrap();
        let step = plan.steps.iter().find(|s| s.kernel.name() == want);
        let step = step.unwrap_or_else(|| panic!("expected {want} in {:?}", names(&plan)));
        let key = step.kernel.load_key();
        key.unwrap_or_else(|| panic!("{want} missing load_key"))
    };
    let check_pair = |g: &Graph, dev: &Device, want: &str| {
        assert_ne!(key_of(g, 4, dev, want), key_of(g, 8, dev, want));
    };
    let favoring = |rule: &str| cuda.clone().favoring(rule);
    let positions = |shape: Shape| Port {
        role: Role::Positions,
        ty: TensorType::new(shape, DType::U32),
    };
    let lane_g = softmax_graph(128, true);
    check_pair(&lane_g, &favoring("lane_softmax"), "lane_softmax");

    // BySum and LaneSum key on their forms.
    let center = rows64(128, |x| x.act(Act::Silu).center());
    let bf16 = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    for (rule, want) in [("by_sum", "center"), ("lane_sum", "lane_center")] {
        let narrow = favoring(rule).pinned(bf16.clone());
        let wide_key = key_of(&center, 4, &favoring(rule), want);
        assert_ne!(wide_key, key_of(&center, 4, &narrow, want));
    }
    let clip_g = rows64(8, |x| x.l2_clip(1.0, 1e-3));
    check_pair(&clip_g, &favoring("l2_clip"), "l2_clip");
    let ln_g = rows64(128, |x| x.center().rms(1e-5));
    check_pair(&ln_g, &favoring("layer_norm"), "lane_layer_norm");

    // NormRope at width 64 and NormRope4 at width 128.
    let rope_norm_g = |w: u64| {
        let m = Model::new(vec![
            Dim::bounded(Rows, 64),
            Dim::fixed(Heads, 4),
            Dim::fixed(HeadDim, w),
        ]);
        let pos = positions(Shape(vec![Rows.into(), 3.into()]));
        let [x, coords] = m.entry(EntryKind::Forward, [floats([Rows, Heads, HeadDim]), pos]);
        let s = (w / 2) as u32;
        let sections = [s / 2, s / 4, s - s / 2 - s / 4];
        let y = x
            .act(Act::Silu)
            .rms(1e-6)
            .mrope(&coords, 10_000.0, sections, false);
        m.finish([(Role::Logits, &y)])
    };
    check_pair(&rope_norm_g(64), &cuda, "rms_rope");
    check_pair(&rope_norm_g(128), &cuda, "rms_rope4");

    let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, 256)]);
    let pos = positions(Shape(vec![Rows.into()]));
    let [x, pos] = m.entry(EntryKind::Forward, [floats([Rows, Hidden]), pos]);
    let q = x
        .slice(1, 0, 128)
        .reshape(vec![Rows.into(), 2.into(), 64.into()]);
    let sr_g = m.finish([(Role::Logits, &q.rope(&pos, 10_000.0, Pairs::Halves))]);
    check_pair(&sr_g, &cuda.clone().without("strided"), "slice_rope_x4");
}
