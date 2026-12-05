//! CUDA picked trellis selection and parity tests.

mod common;

use common::{
    MoeSpec, PickedCase, PickedFix, entries, gpu_platform, live_cuda, moe_graph, moe_pins,
    pack_form, scope_node, scoped_recipe, sm120,
};
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Graph, NodeId, Op, PathSeg, Port, Role, Row, Stage};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{
    Compute, Device, Pins, Plan, Platform, Recipe, Source, Weight, explain, lower,
};
use tessera_run::open;
use tessera_testkit::graphs::{picked_trellis, push_node};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const DIMS: [usize; 4] = [8, 4, 256, 256];

fn cuda_platform() -> Platform {
    sm120("NVIDIA sm_120", 188, 1792e9)
}

fn picked_plan(
    platform: &Platform,
    compute: Compute,
    g: &Graph,
    fix: &PickedFix,
    shape: (u64, bool, Option<&str>),
) -> Plan {
    let (m, bf16_out, want_entry) = shape;
    let mut pins = Pins::default().pin("w", fix.form);
    if bf16_out {
        pins = pins.outputs(BF16_FORM);
    }
    let dev = Device::default()
        .on(platform.clone())
        .with_compute(compute)
        .pinned(pins);
    let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    let step = plan
        .steps
        .iter()
        .rfind(|s| s.rule.starts_with("picked_trellis"))
        .unwrap();
    if let Some(want) = want_entry {
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want, "{} m={m} bf16={bf16_out}", fix.form.name());
    }
    plan
}

#[test]
fn cuda_picked_trellis_selection() {
    let cuda = cuda_platform();
    let cases = [
        ("trellis_mix_pmcgx", true, true, 0u32, "ptr_pmcgx_sk_t"),
        ("trellis_mix_pmcgx", true, false, 1, "ptr_pmcgx_sk_t"),
        ("trellis_mix_pmcgx", true, true, 2, "ptr_pmcgx_sk_t"),
        ("trellis_k2_pmcgx", true, true, 0, "ptr_pmcgx_sk_t"),
        ("trellis_k3_pmcgx", true, true, 0, "ptr_k3_pmcgx_sk_t"),
        ("trellis_k4_pmcgx", true, true, 0, "ptr_k4_pmcgx_sk_t"),
        ("trellis_mix_pmcgx", false, true, 0, "ptr_gen_sk"),
        ("trellis_mix", true, true, 0, "ptr_gen_sk"),
        ("trellis_mix_mul1", true, true, 0, "ptr_gen_sk"),
        ("trellis_k4_pmul1x", true, true, 0, "ptr_k4_pmul1x_sk"),
    ];
    for (fname, turned, repeat, post, want_entry) in cases {
        let g = picked_trellis([128, 8, 2304, 1152], turned, repeat, post);
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.rule == "picked_trellis")
            .unwrap();
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want_entry, "{fname} turned={turned} post={post}");
        let r = explain(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "{fname}: {}", r.format(10));
    }
}

fn picked_softcap_graph(dims: [u64; 4], repeat: bool, post: u32, cap: f32) -> Graph {
    let mut g = picked_trellis(dims, true, repeat, 0);
    let cur = g.entries[0].outputs[0].node;
    let ty = g.nodes[cur.0 as usize].ty.clone();
    let row = |g: &mut Graph, st: Stage, args: Vec<NodeId>| {
        push_node(g, Op::Row(Row(vec![st])), args, ty.clone())
    };
    let out = if post == 5 {
        let r = row(&mut g, Stage::Act(Act::Relu), vec![cur]);
        row(&mut g, Stage::Mul, vec![r, r])
    } else {
        let s1 = row(&mut g, Stage::Scale(cap.recip()), vec![cur]);
        let th = row(&mut g, Stage::Act(Act::Tanh), vec![s1]);
        let capped = row(&mut g, Stage::Scale(cap), vec![th]);
        if post == 3 {
            capped
        } else {
            g.entries[0].inputs.push(Port {
                role: Role::Logits,
                ty: ty.clone(),
            });
            let extra = push_node(
                &mut g,
                Op::Input { entry: 0, port: 2 },
                Vec::new(),
                ty.clone(),
            );
            let half = row(&mut g, Stage::Scale(0.5), vec![capped]);
            let g_half = row(&mut g, Stage::Scale(0.5), vec![cur]);
            let g_th = row(&mut g, Stage::Act(Act::Tanh), vec![g_half]);
            let swung = row(&mut g, Stage::Mul, vec![half, g_th]);
            let lhs = row(&mut g, Stage::Add, vec![half, swung]);
            row(&mut g, Stage::Mul, vec![lhs, extra])
        }
    };
    g.entries[0].outputs[0].node = out;
    g
}

#[test]
fn cuda_picked_softcap_selection() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    let dev = Device::default()
        .on(cuda)
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().pin("w", form));
    for (post, cap) in [(3u32, 25.0f32), (4u32, 4.0f32), (5u32, 0.0f32)] {
        let g = picked_softcap_graph([128, 8, 2304, 1152], true, post, cap);
        for (m, want_entry) in [
            (1u64, "ptr_split_reduce"),
            (8, "ptr_pf1_pmcgx_t"),
            (64, "ptr_pf2_pmcgx_t"),
            (256, "ptr_pf4_pmcgx_t"),
            (512, "ptr_pre8_pmcgx_t"),
            (2048, "ptr_pre16_pmcgx_t"),
        ] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(!names.iter().any(|nm| nm.starts_with("map")), "unfused map");
            let step = plan
                .steps
                .iter()
                .rfind(|s| s.rule.starts_with("picked_trellis"))
                .unwrap();
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("expected fixed source");
            };
            assert_eq!(entry, want_entry, "post={post} m={m}");
            assert!(!explain(&g, 0, &[(Rows, m)], &dev).unwrap().has_fallbacks());
        }
    }
}

#[test]
fn cuda_picked_prefill_selection() {
    let cuda = cuda_platform();
    let cases: [(&str, bool, u64, Compute, &[&str]); 9] = [
        (
            "trellis_mix_pmcgx",
            true,
            512,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre8_pmcgx_t"],
        ),
        (
            "trellis_mix_pmcgx",
            true,
            2048,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre16_pmcgx_t"],
        ),
        (
            "trellis_mix_pmcgx",
            true,
            2048,
            Compute::Exact,
            &["ptr_group", "ptr_pf4_pmcgx_t"],
        ),
        (
            "trellis_k3_pmcgx",
            true,
            512,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre8_t"],
        ),
        (
            "trellis_k4_pmcgx",
            true,
            2048,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre16_k4_t"],
        ),
        (
            "trellis_mix_pmcgx",
            false,
            512,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre8_gen"],
        ),
        (
            "trellis_mix",
            true,
            2048,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre16_gen"],
        ),
        (
            "trellis_k4_pmul1x",
            true,
            2048,
            Compute::Bf16,
            &["ptr_group", "ptr_prep", "ptr_pre16_k4_pmul1x_t"],
        ),
        (
            "trellis_k4_pmul1x",
            true,
            2048,
            Compute::Exact,
            &["ptr_group", "ptr_pf4_k4_pmul1x"],
        ),
    ];
    for (fname, turned, m, compute, want_entries) in cases {
        let g = picked_trellis([128, 8, 2304, 1152], turned, true, 0);
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(compute)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let got = entries(&plan, |rule| rule.starts_with("picked_trellis"));
        assert_eq!(
            got, want_entries,
            "{fname} turned={turned} m={m} compute={compute:?}"
        );
        let r = explain(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "{fname} m={m}: {}", r.format(10));
    }
}

#[test]
fn cuda_prefill_sm_fallback() {
    let form = named("trellis_mix_pmcgx").unwrap();
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    for arch in ["sm_80", "sm_89"] {
        let ids = ["cuda", arch, &format!("NVIDIA {arch}")];
        let dev = Device::default()
            .on(gpu_platform(
                ids,
                188,
                1792e9,
                [48 * 1024, 99 * 1024],
                false,
            ))
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, 2048)], &dev).unwrap();
        let got = entries(&plan, |rule| rule.starts_with("picked_trellis"));
        assert_eq!(got, vec!["ptr_group", "ptr_pf4_pmcgx_t"], "arch={arch}");
    }
}

#[test]
fn cuda_prefill_exact_override() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    let mut g = picked_softcap_graph([128, 8, 2304, 1152], true, 3, 25.0);
    let mm_idx = g
        .nodes
        .iter()
        .position(|n| n.op == Op::Matmul)
        .expect("missing Matmul");
    scope_node(&mut g, NodeId(mm_idx as u32));
    let recipe = scoped_recipe(Pins::default().pin("w", form), Compute::Exact);
    let dev = Device::default().on(cuda).with(&recipe);
    let plan = lower(&g, 0, &[(Rows, 2048)], &dev).unwrap();
    assert!(
        !plan
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_prefill"),
        "per-Matmul Exact override inside Bf16 graph must skip picked_trellis_prefill"
    );
}

fn moe_mix_graph(experts: usize, top_k: usize, mix_axis: u32, bf16_x: bool, bf16_w: bool) -> Graph {
    let spec = MoeSpec {
        bf16_io: bf16_x,
        bf16_w,
        mix_axis: Some(mix_axis),
        axis_shapes: true,
        ..MoeSpec::plain(experts, top_k)
    };
    moe_graph(spec, None)
}

#[test]
fn cuda_prefill_mix_axis0() {
    let cuda = cuda_platform();
    let pins = moe_pins("trellis_mix_pmcgx", false);
    let dev = Device::default()
        .on(cuda.clone())
        .with_compute(Compute::Bf16)
        .pinned(pins.clone());
    let plan = lower(
        &moe_mix_graph(8, 4, 0, false, false),
        0,
        &[(Rows, 512)],
        &dev,
    )
    .unwrap();
    let last_rule = plan.steps.last().unwrap().rule;
    assert_ne!(last_rule, "picked_trellis_prefill");
    assert_ne!(last_rule, "picked_trellis_moe_prefill");

    let dev_pf = Device::default().on(cuda).with(&Recipe {
        pins,
        compute: Compute::Bf16,
        favor: Some("picked_trellis_prefill".into()),
        ..Recipe::default()
    });
    // Positive Mix(1) fuses down+Mix and reports Order::Any.
    let plan1 = lower(
        &moe_mix_graph(8, 4, 1, false, false),
        0,
        &[(Rows, 512)],
        &dev_pf,
    )
    .unwrap();
    assert_eq!(plan1.steps.last().unwrap().rule, "picked_trellis_prefill");
    assert_eq!(
        plan1.steps.last().unwrap().kernel.order(),
        tessera_graph::Order::Any
    );
    use tessera_graph::Order::{Any, PerConfig};
    let orders: Vec<_> = plan1
        .steps
        .iter()
        .filter(|s| s.rule == "picked_trellis_prefill" && s.kernel.name().contains("picked_pre"))
        .map(|s| s.kernel.order())
        .collect();
    assert_eq!(orders, vec![PerConfig, PerConfig, Any]);

    let dev_bf = Device::default().on(cuda_platform()).with(&Recipe {
        pins: moe_pins("trellis_mix_pmcgx", true),
        compute: Compute::Bf16,
        favor: Some("picked_trellis_prefill".into()),
        ..Recipe::default()
    });
    for bf_w in [false, true] {
        let p = lower(
            &moe_mix_graph(8, 4, 1, true, bf_w),
            0,
            &[(Rows, 512)],
            &dev_bf,
        )
        .unwrap();
        assert_eq!(p.steps.last().unwrap().rule, "picked_trellis_prefill");
        assert!(
            p.steps
                .iter()
                .any(|s| s.rule == "picked_trellis_prefill" && s.kernel.order() == Any)
        );
        assert!(p.steps.iter().any(|s| matches!(
            s.kernel.source(),
            Source::Fixed { entry, .. } if entry.ends_with("_mwb")
        )));
    }

    // GPU 512-term F32 accum and parent-override isolation check.
    let Some((base_settings, platform)) = live_cuda() else {
        return;
    };
    if platform.row.as_ref().is_none_or(|r| r.mxfp8_tile.is_none()) {
        return;
    }
    let dir = tessera_testkit::scratch(&format!("trellis-r2-iso-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for p in [
        "ptr_prep",
        "ptr_prep2",
        "ptr_prep_f16",
        "ptr_prep2_f16",
        "ptr_pre8_t",
        "ptr_pre16_t",
        "ptr_pre8_pmcgx_t",
        "ptr_pre16_pmcgx_t",
        "ptr_pre8_k4_t",
        "ptr_pre16_k4_t",
        "ptr_pre8_gen",
        "ptr_pre16_gen",
    ] {
        std::fs::write(dir.join(format!("{p}.cu")), "INVALID;").unwrap();
        std::fs::write(dir.join(format!("{p}.launch.toml")), "threads = 999999\n").unwrap();
    }
    let mut settings = base_settings;
    settings.kernels = Some(dir.clone());
    let (experts, m, form_k3) = (4usize, 2usize, named("trellis_k3_pmcgx").unwrap());
    let mut rng = Noise(0xF32A_CC51);
    let ws: Vec<Vec<u8>> = (0..3)
        .map(|_| pack_form([experts, 128, 128], "trellis_k3_pmcgx", None, 1, &mut rng))
        .collect();
    let ones = Tensor::f32(vec![experts, 128], vec![1.0; experts * 128]);
    let ref_w: Vec<Tensor> = ws
        .iter()
        .flat_map(|w| {
            [
                Tensor::f32(vec![experts, 128, 128], form_k3.unpack_all(w)),
                ones.clone(),
                ones.clone(),
            ]
        })
        .collect();
    let x_in = Tensor::f32(
        vec![m, 128],
        (0..m * 128)
            .map(|i| 0.5 + 0.005 * (i % 128) as f32)
            .collect(),
    );
    let dev_gpu = Device::default().on(platform).with(&Recipe {
        pins: moe_pins("trellis_k3_pmcgx", true),
        compute: Compute::Bf16,
        favor: Some("picked_trellis_prefill".into()),
        ..Recipe::default()
    });
    let run_mix = |top_k: usize| -> Vec<f32> {
        let plan = lower(
            &moe_mix_graph(experts, top_k, 1, true, true),
            0,
            &[(Rows, m as u64)],
            &dev_gpu,
        )
        .unwrap();
        let entries = entries(&plan, |_| true);
        for pat in ["ptr_prep2_bf16", "_yb", "_ob", "_mwb", "ptr_cast_bf16"] {
            assert!(
                entries.iter().any(|e| e.ends_with(pat)),
                "{pat} in {entries:?}"
            );
        }
        assert!(!plan.steps.iter().any(|s| s.rule == "mean"), "{entries:?}");
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in ws.iter().enumerate() {
            runner
                .load_weight((i * 3) as u32, &Weight::Packed(form_k3, w.clone()))
                .unwrap();
            runner.load((i * 3 + 1) as u32, ones.view()).unwrap();
            runner.load((i * 3 + 2) as u32, ones.view()).unwrap();
        }
        let inputs = [
            x_in.clone(),
            Tensor::u32(vec![m, top_k], vec![0u32; m * top_k]),
            Tensor::f32(vec![m, top_k], vec![1.0 / top_k as f32; m * top_k]),
        ];
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        runner
            .run(&views)
            .unwrap()
            .remove(0)
            .floats()
            .unwrap()
            .to_vec()
    };
    let (got_64, got_512) = (run_mix(64), run_mix(512));
    let peak = got_64.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(
        peak > 0.25
            && cosine_f32(&got_512, &got_64) >= 0.9999
            && max_abs_diff(&got_512, &got_64) < 0.015 * peak
    );
    let want = run(
        &moe_mix_graph(experts, 2, 1, true, true),
        &ref_w,
        0,
        &[
            x_in,
            Tensor::u32(vec![m, 2], vec![0u32; m * 2]),
            Tensor::f32(vec![m, 2], vec![0.5; m * 2]),
        ],
    )
    .unwrap();
    let want_v = want[0].floats().unwrap();
    let ratio = (got_512.iter().map(|v| v * v).sum::<f32>()
        / want_v.iter().map(|v| v * v).sum::<f32>())
    .sqrt();
    assert!(cosine_f32(&got_512, want_v) >= 0.999 && (0.92..=1.08).contains(&ratio));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cuda_picked_trellis_parity() {
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0xC0DA_91C3);
    type Shape<'a> = (u64, bool, Option<&'a str>);
    let run_gpu = |compute, g: &Graph, fix: &PickedFix, inputs: &[Tensor], shape: Shape<'_>| {
        fix.run(
            picked_plan(&platform, compute, g, fix, shape),
            &settings,
            inputs,
        )
    };
    let mix_w = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let cases = [
        ("trellis_k2_pmcgx", None, true, true, 0u32, 1u32, 1u64),
        ("trellis_k3_pmcgx", None, true, false, 1, 2, 4),
        ("trellis_k4_pmcgx", None, true, true, 2, 1, 1),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 0, 1, 1),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, false, 1, 2, 4),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 2, 1, 4),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), false, true, 0, 1, 2),
        ("trellis_mix", Some(&mix_w[..]), true, true, 0, 1, 1),
        ("trellis_mix_mul1", Some(&mix_w[..]), true, true, 0, 2, 2),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 0, 1, 64),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, false, 2, 2, 72),
        ("trellis_k2_pmul1x", None, true, true, 0, 1, 1),
        ("trellis_k3_pmul1x", None, true, false, 1, 2, 4),
        ("trellis_k4_pmul1x", None, true, true, 0, 2, 64),
        ("trellis_mix_pmul1x", Some(&mix_w[..]), true, true, 0, 1, 64),
    ];
    for (fname, widths, turned, repeat, post, side, m) in cases {
        let case = PickedCase {
            dims: DIMS,
            fname,
            widths,
            side,
            turned,
            repeat,
            post,
        };
        let (g, fix) = (case.graph(), case.fixture(&mut rng));
        let inputs = case.inputs(m as usize, None, &mut rng);
        let want = fix.want(&g, &inputs);
        let got = run_gpu(Compute::Exact, &g, &fix, &inputs, (m, false, None));
        let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
        assert!(
            cos >= 0.9999,
            "{fname} turned={turned} post={post} side={side} m={m}: cos={cos} max_abs={diff}"
        );
        if fname == "trellis_mix_pmcgx" && post == 0 {
            let got_bf = run_gpu(Compute::Exact, &g, &fix, &inputs, (m, true, None));
            let want_bf = BF16_FORM.roundtrip(&want);
            assert!(cosine_f32(&got_bf, &want_bf) >= 0.9999, "{fname} bf16");
        }
    }
    let base = PickedCase {
        widths: Some(&mix_w[..]),
        ..PickedCase::plain(DIMS, "trellis_mix_pmcgx")
    };
    let fix = base.fixture(&mut rng);
    for (post, cap, m, compute, min_cos) in [
        (3u32, 25.0f32, 1u64, Compute::Exact, 0.9999f32),
        (3, 15.0, 64, Compute::Exact, 0.9999),
        (3, 15.0, 64, Compute::Bf16, 0.995),
        (3, 15.0, 200, Compute::Bf16, 0.995),
        (4, 4.0, 1, Compute::Exact, 0.9999),
        (4, 6.5, 4, Compute::Exact, 0.9999),
        (4, 5.0, 8, Compute::Exact, 0.9999),
        (4, 4.0, 65, Compute::Exact, 0.9999),
        (4, 4.0, 65, Compute::Bf16, 0.995),
        (4, 4.0, 205, Compute::Bf16, 0.995),
    ] {
        let g = picked_softcap_graph(DIMS.map(|d| d as u64), true, post, cap);
        let inputs = PickedCase { post, ..base }.inputs(m as usize, None, &mut rng);
        let want = fix.want(&g, &inputs);
        let got = run_gpu(compute, &g, &fix, &inputs, (m, false, None));
        let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
        assert!(
            cos >= min_cos,
            "softcap post={post} cap={cap} m={m} compute={compute:?}: cos={cos} max_abs={diff}"
        );
    }

    // Cover bm=8 (ptr_pf1_*): count=16, m=8 -> rows=32.
    let pf1_dims = [16, DIMS[1], DIMS[2], DIMS[3]];
    let mix16 = [2u32, 3, 4, 3, 2, 4, 3, 4, 3, 2, 4, 2, 3, 4, 2, 3];
    let pf1_cases = [
        (
            "trellis_mix_pmcgx",
            Some(&mix16[..]),
            true,
            0u32,
            "ptr_pf1_pmcgx_t",
        ),
        (
            "trellis_mix_pmcgx",
            Some(&mix16[..]),
            false,
            2,
            "ptr_pf1_pmcgx_t",
        ),
        (
            "trellis_mix_pmcgx",
            Some(&mix16[..]),
            true,
            4,
            "ptr_pf1_pmcgx_t",
        ),
        ("trellis_k3_pmcgx", None, true, 0, "ptr_pf1_t"),
        ("trellis_k4_pmcgx", None, true, 0, "ptr_pf1_k4_t"),
        ("trellis_mix", Some(&mix16[..]), true, 0, "ptr_pf1_gen"),
        ("trellis_k2_pmul1x", None, true, 0, "ptr_pf1_k2_pmul1x"),
        ("trellis_k4_pmul1x", None, true, 0, "ptr_pf1_k4_pmul1x"),
    ];
    for (fname, widths, repeat, post, want_entry) in pf1_cases {
        let case = PickedCase {
            widths,
            repeat,
            post,
            ..PickedCase::plain(pf1_dims, fname)
        };
        let g = if post == 4 {
            picked_softcap_graph(pf1_dims.map(|d| d as u64), repeat, 4, 5.0)
        } else {
            case.graph()
        };
        let fix = case.fixture(&mut rng);
        let inputs = case.inputs(8, None, &mut rng);
        let want = fix.want(&g, &inputs);
        let got = run_gpu(
            Compute::Exact,
            &g,
            &fix,
            &inputs,
            (8, false, Some(want_entry)),
        );
        let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
        assert!(
            cos >= 0.9999,
            "pf1 {fname} post={post}: cos={cos} max_abs={diff}"
        );
        if fname == "trellis_mix_pmcgx" && post == 0 {
            let got_bf = run_gpu(
                Compute::Exact,
                &g,
                &fix,
                &inputs,
                (8, true, Some(want_entry)),
            );
            let cos_bf = cosine_f32(&got_bf, &BF16_FORM.roundtrip(&want));
            assert!(cos_bf >= 0.9999, "pf1 {fname} bf16: cos={cos_bf}");
        }
    }
}

#[test]
fn cuda_picked_group_shared() {
    let (cuda, form) = (cuda_platform(), named("trellis_mix_pmcgx").unwrap());
    let mut g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let out0 = g.entries[0].outputs[0].node;
    let ty = g.nodes[out0.0 as usize].ty.clone();
    let w0 = g.weights.len() as u32;
    for i in 0..3 {
        let mut w = g.weights[i].clone();
        w.path.push(PathSeg::Field("2".into()));
        g.weights.push(w);
    }
    let (orig_len, mut remap) = (g.nodes.len(), vec![NodeId(0); g.nodes.len()]);
    for i in 0..orig_len {
        let n = g.nodes[i].clone();
        remap[i] = match n.op {
            Op::Input { .. } => NodeId(i as u32),
            op => {
                let op = match op {
                    Op::Weight(k) => Op::Weight(k + w0),
                    o => o,
                };
                let args = n.args.iter().map(|a| remap[a.0 as usize]).collect();
                push_node(&mut g, op, args, n.ty)
            }
        };
    }
    let add = Op::Row(Row(vec![Stage::Add]));
    let pair = vec![out0, remap[out0.0 as usize]];
    g.entries[0].outputs[0].node = push_node(&mut g, add, pair, ty);
    let dev = Device::default()
        .on(cuda)
        .pinned(Pins::default().pin("w", form).pin("w.2", form));
    let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
    let (mut g_n, mut p_n) = (0, 0);
    for s in &plan.steps {
        g_n += usize::from(s.kernel.name() == "picked_trellis_group");
        p_n += usize::from(s.rule == "picked_trellis");
    }
    assert_eq!((g_n, p_n - g_n), (1, 2));
}
