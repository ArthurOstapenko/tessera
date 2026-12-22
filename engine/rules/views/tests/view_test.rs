//! View, cast and take plans against the CPU interpreter.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_tree_attn as _;
use tessera_views as _;

use std::slice::from_ref;
use tessera_graph::DimName::{Context, HeadDim, Hidden, Rows, Seqs, TopK};
use tessera_graph::{DType, Dim, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load};
use tessera_lower::{Device, Limits, Pins, Platform, Shape, lower};
use tessera_rule_cases::testing::{gap, has_step, parity, reverse_pages, rule_step};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::{floats, ids, unary};
use tessera_testkit::{Noise, fill, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Role};

fn port(role: Role, ty: TensorType) -> tessera_trace::Port {
    tessera_trace::Port { role, ty }
}

#[test]
fn wide_kept_join_matches() {
    use tessera_graph::Size;
    use tessera_interp::{Store, run_kept};
    use tessera_lower::kept::{self, Layout};
    let right_dim = tessera_graph::DimName::named("Right");
    let build = |left: u64, right: u64, both: bool| {
        let m = Model::new(vec![
            Dim::bounded(Seqs, 2),
            Dim::bounded(Rows, 64),
            Dim::bounded(Context, 32),
            Dim::fixed(HeadDim, left),
            Dim {
                name: right_dim,
                size: Size::Fixed(right),
            },
        ]);
        let b_ty = if both {
            TensorType::new([Rows, right_dim], DType::F32)
        } else {
            TensorType::new([Seqs, Context, right_dim], DType::F32)
        };
        let [a_in, b_in, slots, pos] = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, TensorType::new([Rows, HeadDim], DType::F32)),
                port(Role::Tokens, b_ty),
                port(Role::Slots, TensorType::new([Rows], DType::U32)),
                port(Role::Positions, TensorType::new([Rows], DType::U32)),
            ],
        );
        let ka = m.kept(TensorType::new([Seqs, Context, HeadDim], DType::F32));
        let a = a_in.append(&ka, [&slots, &pos]);
        let b = if both {
            let kb = m.kept(TensorType::new([Seqs, Context, right_dim], DType::F32));
            b_in.append(&kb, [&slots, &pos])
        } else {
            b_in
        };
        m.finish([(Role::Logits, &a.concat(&b))])
    };
    let mut noise = Noise(42);
    for (left, right, both, expect_x4) in [
        (16u64, 8u64, true, true),
        (12, 8, false, true),
        (7, 5, true, false),
    ] {
        let g = build(left, right, both);
        let a = noise.tensor(vec![64, left as usize]);
        let b_shape = if both {
            vec![64, right as usize]
        } else {
            vec![2, 32, right as usize]
        };
        let b = noise.tensor(b_shape);
        let slots: Vec<u32> = (0..2u32).flat_map(|s| vec![s; 32]).collect();
        let pos: Vec<u32> = (0..2).flat_map(|_| 0..32u32).collect();
        let inputs = [
            a,
            b,
            Tensor::u32(vec![64], slots),
            Tensor::u32(vec![64], pos),
        ];
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let want = run_kept(&g, &[], &mut Store::default(), 0, &inputs).unwrap();
        let sizes = [(Seqs, 2), (Rows, 64), (Context, 32)];
        let cases: [(&'static dyn Load, f32); 3] =
            [(F32_FORM, 1e-5), (BF16_FORM, 2e-2), (FP8_FORM, 2e-1)];
        for (form, tol) in cases {
            for layout in [&kept::Dense as &'static dyn Layout, &kept::PAGED16] {
                for settings in runs() {
                    let pins = Pins::default().kept(form).activations(form).outputs(form);
                    let mut dev = Device::guess(&settings).pinned(pins);
                    dev.kept = layout;
                    let plan = lower(&g, 0, &sizes, &dev).unwrap();
                    let kj = rule_step(&plan, "view", Some("kept_join")).kernel.source();
                    assert_eq!(kj.entry().contains("_x4_"), expect_x4, "{}", kj.entry());
                    assert!(plan.index_table.is_none());
                    let mut runner = open(plan, &settings).unwrap();
                    reverse_pages(&mut *runner).unwrap();
                    let got = runner.run(&views).unwrap();
                    let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
                    assert!(diff < tol, "{left}+{right} {}: {diff:e}", kj.entry());
                }
            }
        }
    }
}

#[test]
fn wide_strided_narrow_forms() {
    let dims = vec![Dim::bounded(Rows, 8), Dim::fixed(Hidden, 16)];
    let g = unary(dims, [Rows, Hidden], |x| x.act(Act::Silu).slice(1, 4, 8));
    let mut noise = Noise(7);
    let inp = fill(&g, &g.entries[0].inputs[0].ty, &[(Rows, 4)], &mut noise).unwrap();
    // Bf16 reads take the x4 copy for each output form.
    for (out, entry) in [
        (F32_FORM, "plan_strided_x4_bf16_f32"),
        (BF16_FORM, "plan_strided_x4_bf16_bf16"),
    ] {
        let pins = Pins::all(BF16_FORM).activations(BF16_FORM).outputs(out);
        let plan = lower(&g, 0, &[(Rows, 4)], &Device::default().pinned(pins)).unwrap();
        let src = rule_step(&plan, "view", None).kernel.source();
        assert_eq!(src.entry(), entry);
        if out.name() == "f32" {
            parity(&g, &[], from_ref(&inp), 2e-2, entry, |_| plan.clone());
        }
    }
}

#[test]
fn tiled_strided_unaligned() {
    let slice_entry = |full: u64, start: u64, width: u64, rows: u64| {
        let dims = vec![Dim::bounded(Rows, 16), Dim::fixed(Hidden, full)];
        let g = unary(dims, [Rows, Hidden], |x| x.slice(1, start, width));
        let plan = lower(&g, 0, &[(Rows, rows)], &Device::default()).unwrap();
        let step = plan.steps.iter().find(|s| s.rule == "view").unwrap();
        let tessera_lower::Source::Made(body) = step.kernel.source() else {
            panic!("expected Made source");
        };
        (g, plan, body)
    };
    assert_eq!(slice_entry(320, 0, 66, 4).2.entry, "plan_strided");
    assert_eq!(slice_entry(320, 4, 256, 4).2.entry, "plan_strided_x4");
    let mut noise = Noise(19);
    for (start, width, rows) in [(0u64, 258u64, 7u64), (3, 257, 5), (1, 128, 3)] {
        let (g, plan, body) = slice_entry(320, start, width, rows);
        assert_eq!(body.entry, "plan_strided_t4", "start={start} width={width}");
        let _ = body.text().render(tessera_codegen::Dialect::Cuda);
        let _ = body.text().render(tessera_codegen::Dialect::Metal);
        body.wgsl().expect("plan_strided_t4 wgsl renders");
        let inp = fill(&g, &g.entries[0].inputs[0].ty, &[(Rows, rows)], &mut noise).unwrap();
        let label = format!("start={start} width={width}");
        parity(&g, &[], from_ref(&inp), 0.0, &label, |_| plan.clone());
    }
}

#[test]
fn tile_launch_coverage() {
    let dims = vec![Dim::fixed(Rows, 3), Dim::fixed(Hidden, 262)];
    let g = unary(dims, [Rows, Hidden], |x| x.slice(1, 1u64, 259u64));
    for (tile, min, entry, threads) in [
        (64, 32, "plan_strided_t2", 480),
        (128, 128, "plan_strided_t4", 288),
        (256, 32, "plan_strided_t8", 192),
        (96, 32, "plan_strided_t3", 288),
        (64, 512, "plan_strided", 777),
    ] {
        let mut dev = Device::guess(&host()).favoring("view");
        for (key, value) in [("contiguous_tile", tile), ("dispatch_min_inner", min)] {
            dev.knobs.parse(&format!("view:{key}={value}")).unwrap();
        }
        let p = lower(&g, 0, &[], &dev).unwrap();
        let step = rule_step(&p, "view", None);
        assert_eq!(step.kernel.source().entry(), entry);
        assert!(matches!(step.kernel.launches(step)[0].shape, Shape::Line(n) if n == threads));
        let ins = fill(&g, &g.entries[0].inputs[0].ty, &[], &mut Noise(7)).unwrap();
        parity(&g, &[], from_ref(&ins), 0.0, entry, |_| p.clone());
    }
}

#[test]
fn join_bounds() {
    let metal = Platform {
        backend: "metal".into(),
        arch: "apple9".into(),
        name: "Apple M4 Pro".into(),
        ..Platform::assumed(Limits::assumed())
    };
    let dev = Device::guess(&host()).on(metal);
    let build = |rows: u64, width: u64| {
        let m = Model::new(vec![Dim::bounded(Rows, rows), Dim::fixed(Hidden, width)]);
        let port = || floats([Rows, Hidden]);
        let [x, y] = m.entry(EntryKind::Forward, [port(), port()]);
        m.finish([(Role::Logits, &x.concat(&y))])
    };
    for (rows, width, want_threads) in [
        (2u64, 0u64, 0usize),
        (1u64, 2_147_483_648u64, 1_073_741_824usize),
        (32_769, 65_536, 1_073_774_592),
    ] {
        let g = build(rows, width);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "join")
            .unwrap();
        let launch = &step.launches()[0];
        assert_eq!(launch.shape, Shape::Line(want_threads));
        assert_eq!(launch.args[3].u32(), Some(width as u32));
        assert_eq!(launch.args[4].u32(), Some(width as u32));
        let want_rows = if width == 0 { 0 } else { rows as u32 };
        assert_eq!(launch.args[5].u32(), Some(want_rows));
        assert_eq!(want_threads * 4, step.write.len);
        if width == 0 {
            let empty = Tensor::f32(vec![rows as usize, 0], vec![]);
            let host_plan = lower(&g, 0, &[(Rows, rows)], &Device::guess(&host())).unwrap();
            let mut runner = open(host_plan, &host()).unwrap();
            let got = runner.run(&[empty.view(), empty.view()]).unwrap();
            assert_eq!(got[0].shape, [rows as usize, 0]);
        }
    }
    for (rows, width) in [(1u64, 4_294_967_296u64), (32_769, 65_535)] {
        assert!(
            lower(&build(rows, width), 0, &[(Rows, rows)], &dev).is_err(),
            "expected join to reject {rows}x({width}+{width})"
        );
    }
}

#[test]
fn cast_wide_narrow_match() {
    let forms: [(&'static dyn Load, f32); 3] =
        [(F32_FORM, 1e-5), (BF16_FORM, 2.0), (FP8_FORM, 4.0)];
    for width in [8u64, 5u64] {
        let m = Model::new(vec![Dim::bounded(Rows, 4), Dim::fixed(Hidden, width)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
        let g_u32 = m.finish([(Role::Tokens, &x.act(Act::Relu).cast(DType::U32))]);
        let vals: Vec<f32> = (0..3 * width as usize)
            .map(|i| match i % 4 {
                0 => 0.0,
                _ => (i as f32) * 1.5,
            })
            .collect();
        let inp_f = Tensor::f32(vec![3, width as usize], vals);
        let want_u = run(&g_u32, &[], 0, from_ref(&inp_f)).unwrap();
        let m2 = Model::new(vec![Dim::bounded(Rows, 4), Dim::fixed(Hidden, width)]);
        let [u] = m2.entry(EntryKind::Forward, [ids([Rows, Hidden])]);
        let g_f32 = m2.finish([(Role::Logits, &u.cast(DType::F32))]);
        let inp_u = Tensor::u32(
            vec![3, width as usize],
            (0..3 * width as u32).map(|i| i * 3).collect(),
        );
        let want_f = run(&g_f32, &[], 0, from_ref(&inp_u)).unwrap();
        for (form, tol) in forms {
            let pins = Pins::default().activations(form).outputs(form);
            for settings in runs() {
                let dev = Device::guess(&settings).pinned(pins.clone());
                let p_u = lower(&g_u32, 0, &[(Rows, 3)], &dev).unwrap();
                let mut r_u = open(p_u, &settings).unwrap();
                let got_u = r_u.run(&[inp_f.view()]).unwrap();
                if form.name() == "f32" {
                    assert_eq!(got_u[0].indices().unwrap(), want_u[0].indices().unwrap());
                }
                let p_f = lower(&g_f32, 0, &[(Rows, 3)], &dev).unwrap();
                assert_eq!(p_f.steps.len(), 1, "direct narrow cast_f32");
                let entry = p_f.steps[0].kernel.source().entry().to_string();
                assert_eq!(entry.contains("_x4"), width.is_multiple_of(4));
                let diff = gap(p_f, &settings, &[], from_ref(&inp_u), &want_f);
                assert!(diff <= tol, "{entry} w={width}: {diff:e}");
            }
        }
    }
}

#[test]
fn take_narrow_parity() {
    let cases: [(usize, usize, &'static dyn Load, &'static dyn Load, f32); 6] = [
        (64, 8, F32_FORM, F32_FORM, 1e-5),
        (64, 6, F32_FORM, F32_FORM, 1e-5),
        (64, 8, BF16_FORM, BF16_FORM, 2e-2),
        (64, 8, BF16_FORM, F32_FORM, 2e-2),
        (64, 8, F32_FORM, BF16_FORM, 2e-2),
        (64, 8, FP8_FORM, F32_FORM, 2e-1),
    ];
    for (width, picks, act, out_form, tol) in cases {
        let m = Model::new(vec![
            Dim::bounded(Rows, 16),
            Dim::fixed(Hidden, width as u64),
            Dim::fixed(TopK, picks as u64),
        ]);
        let ports = [floats([Rows, Hidden]), ids([Rows, TopK])];
        let [x_in, ids_in] = m.entry(EntryKind::Forward, ports);
        let g = m.finish([(Role::Logits, &x_in.act(Act::Silu).take(&ids_in))]);
        let rows = 4usize;
        let sizes = [(Rows, rows as u64)];
        let x = fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut Noise(61)).unwrap();
        // Include out-of-range ids to verify zero fill.
        let ids_vec: Vec<u32> = (0..rows * picks)
            .map(|i| if i % 7 == 0 { width + 5 } else { i * 13 % width } as u32)
            .collect();
        let ids = Tensor::u32(vec![rows, picks], ids_vec);
        let inputs = [x, ids];
        let dev = Device::guess(&host()).pinned(Pins::all(act).activations(act).outputs(out_form));
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert!(!has_step(&plan, "widen") && !has_step(&plan, "narrow"));
        let want_entry = match (act.name(), out_form.name()) {
            ("f32", "f32") => "plan_take".into(),
            (a, b) => format!("plan_take_{a}_{b}"),
        };
        let src = rule_step(&plan, "take", Some("take")).kernel.source();
        assert_eq!(src.entry(), want_entry);
        let label = format!("picks={picks} {}->{}", act.name(), out_form.name());
        parity(&g, &[], &inputs, tol, &label, |_| plan.clone());
    }
}
