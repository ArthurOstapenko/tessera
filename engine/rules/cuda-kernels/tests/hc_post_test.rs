//! Selection and CUDA parity tests for `cuda_hc_post` kernels.

mod common;

use common::{
    assert_entries, assert_fused, fill_typed, finish, gb10_host, live_platform, push_dims as push,
    push_input, run_three,
};
use tessera_cuda_kernels as _;
use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::Rows, Graph, Op, Row, Shape, Stage, View};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::{Device, Pins, Settings, explain, form::BF16_FORM, lower};
use tessera_testkit::Noise;

#[derive(Clone, Copy)]
struct HcSpec {
    hc: u64,
    hidden: u64,
    dt: DType,
    swap: (bool, bool),
    export_mul: bool,
    export_rms: bool,
    gated: bool,
    with_norm: bool,
}

impl HcSpec {
    /// F32, with no swap, export, gate or norm.
    fn plain(hc: u64, hidden: u64) -> Self {
        Self {
            hc,
            hidden,
            dt: DType::F32,
            swap: (false, false),
            export_mul: false,
            export_rms: false,
            gated: false,
            with_norm: false,
        }
    }
}

fn hc_graph(spec: HcSpec) -> Graph {
    hc_graph_scaled(spec, 1)
}

fn hc_graph_scaled(spec: HcSpec, scale: u64) -> Graph {
    let r = if scale == 1 {
        DimExpr::from(Rows)
    } else {
        DimExpr::Mul(Box::new(Rows.into()), Box::new(scale.into()))
    };
    let mut g = Graph::new(vec![Dim::bounded(Rows, u64::MAX)]);
    let (hd, yd, id) = (
        vec![r.clone(), spec.hc.into(), spec.hidden.into()],
        vec![r.clone(), spec.hidden.into()],
        vec![r.clone(), spec.hc.into()],
    );
    let mut port_dims = vec![hd.clone(), yd.clone(), id.clone()];
    let hyper = push_input(&mut g, 0, &hd, spec.dt);
    let y0 = push_input(&mut g, 1, &yd, spec.dt);
    let inj = push_input(&mut g, 2, &id, spec.dt);
    let y = if spec.gated {
        let gd = vec![r.clone(), 1u64.into()];
        let p_y2 = port_dims.len() as u32;
        port_dims.push(yd.clone());
        let p_g = port_dims.len() as u32;
        port_dims.push(gd.clone());
        let y2 = push_input(&mut g, p_y2, &yd, spec.dt);
        let gate = push_input(&mut g, p_g, &gd, spec.dt);
        let sig = push(
            &mut g,
            Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
            vec![gate],
            gd,
            spec.dt,
        );
        let exp = push(
            &mut g,
            Op::View(View::Expand {
                axis: 1,
                to: spec.hidden.into(),
            }),
            vec![sig],
            yd.clone(),
            spec.dt,
        );
        let scaled = push(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![y2, exp],
            yd.clone(),
            spec.dt,
        );
        push(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![y0, scaled],
            yd.clone(),
            spec.dt,
        )
    } else {
        y0
    };
    let y_r = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            r.clone(),
            1u64.into(),
            spec.hidden.into(),
        ]))),
        vec![y],
        vec![r.clone(), 1u64.into(), spec.hidden.into()],
        spec.dt,
    );
    let y_ex = push(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: spec.hc.into(),
        }),
        vec![y_r],
        hd.clone(),
        spec.dt,
    );
    let i_r = push(
        &mut g,
        Op::View(View::Reshape(Shape(vec![
            r.clone(),
            spec.hc.into(),
            1u64.into(),
        ]))),
        vec![inj],
        vec![r.clone(), spec.hc.into(), 1u64.into()],
        spec.dt,
    );
    let i_ex = push(
        &mut g,
        Op::View(View::Expand {
            axis: 2,
            to: spec.hidden.into(),
        }),
        vec![i_r],
        hd.clone(),
        spec.dt,
    );
    let mul_args = if spec.swap.1 {
        vec![i_ex, y_ex]
    } else {
        vec![y_ex, i_ex]
    };
    let mul = push(
        &mut g,
        Op::Row(Row(vec![Stage::Mul])),
        mul_args,
        hd.clone(),
        spec.dt,
    );
    let add_args = if spec.swap.0 {
        vec![mul, hyper]
    } else {
        vec![hyper, mul]
    };
    let post = push(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        add_args,
        hd.clone(),
        spec.dt,
    );

    let mut outputs = Vec::new();
    if spec.with_norm {
        let flat = vec![r.clone(), (spec.hc * spec.hidden).into()];
        let p_gain = port_dims.len() as u32;
        port_dims.push(vec![(spec.hc * spec.hidden).into()]);
        let gain = push_input(&mut g, p_gain, &[(spec.hc * spec.hidden).into()], spec.dt);
        let rms = push(
            &mut g,
            Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
            vec![post],
            hd,
            spec.dt,
        );
        let r_flat = push(
            &mut g,
            Op::View(View::Reshape(Shape(flat.clone()))),
            vec![rms],
            flat.clone(),
            spec.dt,
        );
        let scaled = push(
            &mut g,
            Op::Row(Row(vec![Stage::Mul])),
            vec![r_flat, gain],
            flat.clone(),
            spec.dt,
        );
        let hn = push(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![r_flat, scaled],
            flat,
            spec.dt,
        );
        outputs.extend([hn, post]);
        if spec.export_rms {
            outputs.push(rms);
        }
    } else {
        outputs.push(post);
    }
    if spec.export_mul {
        outputs.push(mul);
    }
    let mut ins = Vec::new();
    for dims in port_dims {
        ins.push((dims, spec.dt));
    }
    finish(g, ins, &outputs)
}

fn make_tensor(shape: Vec<usize>, dt: DType, rng: &mut Noise) -> Tensor {
    fill_typed(shape, dt, 0.5, rng)
}

fn device_for(settings: &Settings, platform: Platform, bf16_out: bool) -> Device {
    let base = Device::guess(settings);
    let pinned = if bf16_out {
        base.pinned(Pins::default().activations(BF16_FORM).outputs(BF16_FORM))
    } else {
        base
    };
    pinned.on(platform)
}

#[test]
fn hc_post_select() {
    let src = tessera_lower::module::MODULES
        .iter()
        .find(|m| m.file == "hc_post.cu")
        .expect("hc_post.cu registered")
        .text();
    let entries = [
        "cuda_hc_post_f32",
        "cuda_hc_post_bf16",
        "cuda_hc_post_mixed",
        "cuda_hc_post_gated_bf16",
        "cuda_hc_post_gated_mixed",
        "cuda_hc_post_norm_f32",
        "cuda_hc_post_norm_bf16",
        "cuda_hc_post_norm_mixed",
        "cuda_hc_post_norm_gated_bf16",
        "cuda_hc_post_norm_gated_mixed",
    ];
    assert_entries(src, &entries);
    let gb10 = gb10_host();
    let s = Settings::default();
    let mut keys = Vec::new();
    for &(rows, hc, hidden, dt, bf16_out, swap, gated, with_norm) in &[
        (
            1u64,
            4u64,
            2560u64,
            DType::F32,
            false,
            (false, false),
            false,
            false,
        ),
        (2048, 4, 2560, DType::F32, false, (true, true), false, false),
        (8, 4, 2560, DType::Bf16, true, (false, false), false, false),
        (8, 4, 2560, DType::Bf16, true, (false, false), true, false),
        (8, 4, 2560, DType::F32, false, (false, false), false, true),
        (8, 4, 2560, DType::Bf16, true, (false, false), true, true),
        (8, 3, 12, DType::F32, false, (false, false), false, false),
        (8, 4, 13, DType::F32, false, (false, false), false, true),
    ] {
        let dev = device_for(&s, gb10.clone(), bf16_out);
        let g = hc_graph(HcSpec {
            dt,
            swap,
            gated,
            with_norm,
            ..HcSpec::plain(hc, hidden)
        });
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let want_rule = if with_norm {
            "cuda_hc_post_norm"
        } else {
            "cuda_hc_post"
        };
        assert_eq!((plan.steps.len(), plan.steps[0].rule), (1, want_rule));
        let load = plan.steps[0].kernel.load(1).unwrap();
        let want_reads = 3 + usize::from(with_norm) + 2 * usize::from(gated);
        assert_eq!(load.reads.len(), want_reads);
        keys.push(plan.steps[0].kernel.load_key().unwrap());
        assert!(
            !explain(&g, 0, &[(Rows, rows)], &dev)
                .unwrap()
                .has_fallbacks()
        );
    }
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), 8, "load_key must distinguish configs");
    let shared = hc_graph(HcSpec {
        export_mul: true,
        ..HcSpec::plain(4, 2560)
    });
    let plan = lower(
        &shared,
        0,
        &[(Rows, 8)],
        &device_for(&s, gb10.clone(), false),
    )
    .unwrap();
    assert!(!plan.steps.iter().any(|s| s.rule == "cuda_hc_post"));

    // Non-allocating u32 truncation and CUDA grid-bound rejection tests.
    let dev_f32 = device_for(&s, gb10, false);
    const U32_OVER: u64 = (1u64 << 32) + 8;
    const ROWS_OVER: u64 = (1u64 << 32) + 1;
    for &(rows, hc, hidden, with_norm, banned) in &[
        (1u64, 4u64, U32_OVER, false, "cuda_hc_post"),
        (1, 4, U32_OVER, true, "cuda_hc_post_norm"),
        (1, 4, U32_OVER, true, "cuda_hc_post"),
        (1, 4, (u32::MAX as u64) - 16, true, "cuda_hc_post_norm"),
        (ROWS_OVER, 4, 8, false, "cuda_hc_post"),
        (ROWS_OVER, 4, 8, true, "cuda_hc_post_norm"),
        (ROWS_OVER, 4, 8, true, "cuda_hc_post"),
        ((1u64 << 29) + 1, 4, 8, true, "cuda_hc_post_norm"),
        (1u64 << 31, 4, 2048, false, "cuda_hc_post"),
    ] {
        let g = hc_graph(HcSpec {
            with_norm,
            ..HcSpec::plain(hc, hidden)
        });
        let p = lower(&g, 0, &[(Rows, rows)], &dev_f32).unwrap();
        assert!(
            !p.steps.iter().any(|st| st.rule == banned),
            "rows={rows} hidden={hidden} norm={with_norm}: must reject {banned}"
        );
    }
}

#[test]
fn hc_post_parity() {
    let probe = |s: &Settings| {
        let g = hc_graph(HcSpec::plain(4, 64));
        lower(&g, 0, &[(Rows, 1)], &Device::guess(s)).unwrap()
    };
    let Some((settings, platform)) = live_platform(Backend::Cuda, probe) else {
        return;
    };
    let mut rng = Noise(4242);
    for &(rows, hc, hidden, dt, bf16_out, gated, with_norm) in &[
        (1usize, 4usize, 2560usize, DType::F32, false, false, false),
        (8, 4, 2560, DType::Bf16, true, false, false),
        (8, 4, 2560, DType::Bf16, false, false, false),
        (8, 4, 2560, DType::F32, true, true, false),
        (8, 4, 2560, DType::Bf16, true, true, false),
        (8, 3, 12, DType::F32, false, false, false),
        (8, 4, 13, DType::F32, false, true, false),
        (4, 4, 2560, DType::F32, false, false, true),
        (8, 4, 2560, DType::Bf16, true, false, true),
        (8, 4, 2560, DType::Bf16, true, true, true),
        (4, 4, 2560, DType::F32, true, true, true),
        (4, 4, 3072, DType::Bf16, true, true, true),
        (8, 4, 13, DType::F32, false, true, true),
    ] {
        let spec = HcSpec {
            dt,
            gated,
            with_norm,
            ..HcSpec::plain(hc as u64, hidden as u64)
        };
        let g = hc_graph(spec);
        let g_parent = hc_graph(HcSpec {
            export_mul: true,
            export_rms: with_norm,
            ..spec
        });
        let g_ref = hc_graph(HcSpec {
            dt: DType::F32,
            ..spec
        });
        let dev = device_for(&settings, platform.clone(), bf16_out);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let want_rule = if with_norm {
            "cuda_hc_post_norm"
        } else {
            "cuda_hc_post"
        };
        assert_eq!((plan.steps.len(), plan.steps[0].rule), (1, want_rule));
        let parent_plan = lower(&g_parent, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(
            !parent_plan
                .steps
                .iter()
                .any(|st| st.rule == "cuda_hc_post" || st.rule == "cuda_hc_post_norm"),
            "unfused parent plan must not select hc_post rules"
        );
        let mut inputs = vec![
            make_tensor(vec![rows, hc, hidden], dt, &mut rng),
            make_tensor(vec![rows, hidden], dt, &mut rng),
            make_tensor(vec![rows, hc], dt, &mut rng),
        ];
        if gated {
            inputs.push(make_tensor(vec![rows, hidden], dt, &mut rng));
            inputs.push(make_tensor(vec![rows, 1], dt, &mut rng));
        }
        if with_norm {
            inputs.push(make_tensor(vec![hc * hidden], dt, &mut rng));
        }
        let plans = [plan, parent_plan];
        let [got, got_parent, want] = run_three(plans, &g_ref, &[], &inputs, &settings);
        let (tol, min_cos) = if dt == DType::Bf16 || bf16_out {
            ([3e-2, 5e-2], 0.9999)
        } else {
            ([1e-4, 1e-4], 0.999999)
        };
        for (i, ((g_out, p_out), w_out)) in got
            .iter()
            .zip(got_parent.iter())
            .zip(want.iter())
            .enumerate()
        {
            let label = format!(
                "hc_post_parity out[{i}] rows={rows} hc={hc} hidden={hidden} dt={dt:?} bf16_out={bf16_out} gated={gated} norm={with_norm}"
            );
            assert_fused(&label, [g_out, p_out, w_out], tol, min_cos);
        }
    }
}

#[test]
fn hc_post_launch_knobs() {
    assert_eq!(
        tessera_lower::module::bare_bounds(include_str!("../src/hc_post.cu"), Backend::Cuda),
        0
    );
    assert!(tessera_lower::knob_faults().is_empty());

    let dev = device_for(&Settings::default(), gb10_host(), false);
    let src_of = |src: tessera_lower::Source| match src {
        tessera_lower::Source::Fixed { text, .. } => text[Backend::Cuda],
        tessera_lower::Source::Made(_) => "",
    };

    for (with_norm, knob, def_define, ovr_define) in [
        (
            false,
            "hc_post:min_blocks=4",
            "#define HCP_MIN_BLOCKS 0\n",
            "#define HCP_MIN_BLOCKS 4\n",
        ),
        (
            true,
            "hc_post:norm_min_blocks=4",
            "#define HCP_NORM_MIN_BLOCKS 0\n",
            "#define HCP_NORM_MIN_BLOCKS 4\n",
        ),
    ] {
        let spec = HcSpec {
            with_norm,
            ..HcSpec::plain(4, 256)
        };
        let g = hc_graph(spec);
        let p_def = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
        let s_def = src_of(p_def.steps[0].kernel.source());
        assert!(s_def.contains(def_define));
        let k_def = p_def.steps[0].kernel.load_key().unwrap();

        let mut d_ovr = dev.clone();
        d_ovr.knobs.parse(knob).unwrap();
        let p_ovr = lower(&g, 0, &[(Rows, 16)], &d_ovr).unwrap();
        let s_ovr = src_of(p_ovr.steps[0].kernel.source());
        assert!(s_ovr.contains(ovr_define));
        assert_ne!(s_def, s_ovr);
        assert_ne!(k_def, p_ovr.steps[0].kernel.load_key().unwrap());

        // Plan Rows=16 drives `rows=` scoping (not 32).
        let g2 = hc_graph_scaled(spec, 2);
        for (scope, hit) in [(16, true), (32, false)] {
            let mut d = dev.clone();
            d.knobs
                .parse(&format!("{knob},rows={scope}..{scope}"))
                .unwrap();
            let p = lower(&g2, 0, &[(Rows, 16)], &d).unwrap();
            assert_eq!(src_of(p.steps[0].kernel.source()).contains(ovr_define), hit);
        }
    }
}
