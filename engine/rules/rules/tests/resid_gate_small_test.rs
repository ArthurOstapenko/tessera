//! Lowering, decline guards, and CUDA parity for `resid_gate_small`.

mod resid_gate_common;

use resid_gate_common::{
    add_weighted, bf16_act_pins, bf16_all_pins, check_declines_prefix, check_low_limits,
    check_lowered_grid, check_roots_keys, check_zero_shape, cuda_plat, draw, make_inputs, model_of,
    moe_graph, moe_weighted, post_graph, post_weighted, row_port, run_cuda_case, trace_gate,
    vec_port,
};
use tessera_rules as _;

use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_interp::{Tensor, run};
use tessera_lower::form::{F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Norm, Role};

fn check_lowered_step(g: &Graph, rows: u64, dev: &Device, want: (&str, &str), save_x: bool) {
    check_lowered_grid(g, rows, dev, want, 1024, save_x);
}

fn check_declines(g: &Graph, rows: u64, dev: &Device) {
    check_declines_prefix(g, rows, dev, "cuda_rgn_small_");
}

fn run_variants_cuda(width: usize, rows: usize) {
    let m1 = model_of(16, width);
    let [a, b, r, g, wn] = m1.entry(
        EntryKind::Forward,
        [row_port(), row_port(), row_port(), vec_port(), vec_port()],
    );
    let x1 = trace_gate(&a.add(&b).rms(1e-6), &r, &g);
    let h1 = x1.rms_norm(&Norm::of(wn), 1e-6);
    let g1 = m1.finish([(Role::Logits, &h1), (Role::Logits, &x1)]);

    let m2 = model_of(16, width);
    let [br, r2, g2] = m2.entry(EntryKind::Forward, [row_port(), row_port(), vec_port()]);
    let h2 = trace_gate(&br, &r2, &g2).rms(1e-6);
    let g2_graph = m2.finish([(Role::Logits, &h2)]);

    let m3 = model_of(16, width);
    let [a3, r3, wp3, g3] = m3.entry(
        EntryKind::Forward,
        [row_port(), row_port(), vec_port(), vec_port()],
    );
    let x3 = trace_gate(&a3.rms_norm(&Norm::of(wp3), 1e-6), &r3, &g3);
    let g3_graph = m3.finish([(Role::Logits, &x3)]);

    let cases = [
        (
            g1,
            make_inputs(3, 2, rows, width, 601),
            Pins::all(F32_FORM),
            Compute::Exact,
            "cuda_rgn_small_t1_gen_f32",
            1e-4,
        ),
        (
            g2_graph,
            make_inputs(2, 1, rows, width, 602),
            bf16_all_pins(),
            Compute::Bf16,
            "cuda_rgn_small_t1_gen_mix",
            3e-2,
        ),
        (
            g3_graph,
            make_inputs(2, 2, rows, width, 603),
            Pins::all(F32_FORM),
            Compute::Exact,
            "cuda_rgn_small_t1_gen_f32",
            1e-4,
        ),
    ];
    for (graph, inputs, pins, compute, entry, tol) in cases {
        run_cuda_case(&graph, rows, &[], &inputs, pins, compute, (entry, tol));
    }
}

#[test]
fn small_lowers_entries() {
    let sm121 = cuda_plat("sm_121a", 48);
    let dev_bf16 = Device::default().on(sm121.clone()).pinned(bf16_act_pins());
    let dev_f32 = Device::default()
        .on(sm121.clone())
        .pinned(Pins::all(F32_FORM));
    let dev_mix = Device::default().on(sm121.clone()).pinned(bf16_all_pins());

    for rows in [1u64, 4, 8] {
        for width in [6144usize, 8192] {
            for (save_x, suf, ns) in [(true, "_save", ""), (false, "", "_ns")] {
                let moe_k = format!("cuda_norm_add_post_resid_gate_norm{suf}");
                let post_k = format!("cuda_post_resid_gate_norm{suf}");
                let moe_e = format!("cuda_rgn_small_t1_moe{ns}_bf16");
                let post_e = format!("cuda_rgn_small_t1_post{ns}_bf16");
                check_lowered_step(
                    &moe_weighted(16, width, save_x),
                    rows,
                    &dev_bf16,
                    (&moe_k, &moe_e),
                    save_x,
                );
                check_lowered_step(
                    &post_weighted(16, width, save_x),
                    rows,
                    &dev_bf16,
                    (&post_k, &post_e),
                    save_x,
                );
            }
            let fixed = [
                (
                    add_weighted(16, width, true),
                    &dev_bf16,
                    "cuda_add_post_resid_gate_norm_save",
                    "cuda_rgn_small_t1_add_bf16",
                    true,
                ),
                (
                    moe_graph(16, width, false, true, false),
                    &dev_f32,
                    "cuda_norm_add_post_resid_gate_norm_save",
                    "cuda_rgn_small_t1_moe_f32",
                    true,
                ),
                (
                    post_graph(16, width, 1e-12, true, false),
                    &dev_f32,
                    "cuda_post_resid_gate_norm_save",
                    "cuda_rgn_small_t1_post_f32",
                    true,
                ),
                (
                    post_graph(16, width, 1e-12, false, false),
                    &dev_f32,
                    "cuda_post_resid_gate_norm",
                    "cuda_rgn_small_t1_gen_f32",
                    false,
                ),
                (
                    moe_graph(16, width, false, true, false),
                    &dev_mix,
                    "cuda_norm_add_post_resid_gate_norm_save",
                    "cuda_rgn_small_t1_gen_mix",
                    true,
                ),
            ];
            for (g, dev, kname, entry, save_x) in fixed {
                check_lowered_step(&g, rows, dev, (kname, entry), save_x);
            }
        }
    }

    for width in [12288usize, 16384] {
        check_lowered_step(
            &moe_graph(16, width, false, true, false),
            2,
            &dev_f32,
            (
                "cuda_norm_add_post_resid_gate_norm_save",
                "cuda_rgn_small_wide_f32",
            ),
            true,
        );
        check_lowered_step(
            &moe_weighted(16, width, false),
            4,
            &dev_bf16,
            (
                "cuda_norm_add_post_resid_gate_norm",
                "cuda_rgn_small_wide_mix",
            ),
            false,
        );
    }
}

#[test]
fn small_low_capacity_safety() {
    // 1-SM sm_75 lowers with zero scratch or counters.
    let one_sm = cuda_plat("sm_75", 1);
    let dev_1sm = Device::default().on(one_sm).pinned(Pins::all(F32_FORM));
    let gp = post_graph(16, 8192, 1e-6, true, false);
    for rows in [1u64, 8] {
        check_lowered_step(
            &gp,
            rows,
            &dev_1sm,
            (
                "cuda_post_resid_gate_norm_save",
                "cuda_rgn_small_t1_post_f32",
            ),
            true,
        );
    }

    // Low thread or shared-memory limits decline cleanly.
    check_low_limits(&gp, 1, 512, 128, "cuda_rgn_small_");
}

#[test]
fn small_declines_guards() {
    let sm121 = cuda_plat("sm_121a", 48);
    let g_ok = post_graph(16, 8192, 1e-6, true, false);
    check_declines(&g_ok, 9, &Device::default().on(sm121.clone()));
    check_declines(&g_ok, 1, &Device::guess(&host()));
    check_declines(
        &g_ok,
        1,
        &Device::default()
            .on(sm121.clone())
            .pinned(Pins::all(FP8_FORM).activations(FP8_FORM).outputs(FP8_FORM)),
    );
    for bad_w in [1536usize, 2052, 65_544] {
        let gb = post_graph(16, bad_w, 1e-6, true, false);
        check_declines(&gb, 1, &Device::default().on(sm121.clone()));
    }
    let mut rocm = cuda_plat("gfx942", 64);
    rocm.backend = "rocm".into();
    check_declines(&g_ok, 1, &Device::default().on(rocm));
}

#[test]
fn small_declines_zero_shape() {
    check_zero_shape("cuda_resid_gate_small", 16, 1);
}

#[test]
fn small_roots_keys() {
    check_roots_keys(cuda_plat("sm_121a", 48), 16, 1);
}

#[test]
fn small_cuda_parity() {
    for (rows, width) in [(1usize, 8192usize), (4, 8192), (8, 8192), (2, 6144)] {
        let acts = make_inputs(3, 0, rows, width, 700 + width as u64 + rows as u64);
        let wts = make_inputs(0, 4, 1, width, 750 + width as u64);
        let cases = [
            (
                moe_weighted(16, width, true),
                &wts[..],
                &acts[..],
                "cuda_rgn_small_t1_moe_bf16",
            ),
            (
                moe_weighted(16, width, false),
                &wts[..],
                &acts[..],
                "cuda_rgn_small_t1_moe_ns_bf16",
            ),
            (
                post_weighted(16, width, true),
                &wts[..3],
                &acts[..2],
                "cuda_rgn_small_t1_post_bf16",
            ),
            (
                post_weighted(16, width, false),
                &wts[..3],
                &acts[..2],
                "cuda_rgn_small_t1_post_ns_bf16",
            ),
            (
                add_weighted(16, width, true),
                &wts[..3],
                &acts[..],
                "cuda_rgn_small_t1_add_bf16",
            ),
        ];
        for (g, w, a, entry) in cases {
            run_cuda_case(
                &g,
                rows,
                w,
                a,
                bf16_act_pins(),
                Compute::Bf16,
                (entry, 3e-2),
            );
        }
    }

    let gm_f32 = moe_graph(16, 8192, true, true, false);
    let in_m = make_inputs(3, 4, 4, 8192, 777);
    run_cuda_case(
        &gm_f32,
        4,
        &[],
        &in_m,
        Pins::all(F32_FORM),
        Compute::Exact,
        ("cuda_rgn_small_t1_moe_f32", 1e-4),
    );
    let gp_f32 = post_graph(16, 8192, 1e-12, true, false);
    let in_p = make_inputs(2, 3, 8, 8192, 778);
    run_cuda_case(
        &gp_f32,
        8,
        &[],
        &in_p,
        Pins::all(F32_FORM),
        Compute::Exact,
        ("cuda_rgn_small_t1_post_f32", 1e-4),
    );

    for (rows, width, save_x) in [(2usize, 12288usize, true), (4, 16384, false)] {
        let acts = make_inputs(3, 0, rows, width, 790 + width as u64);
        let wts = make_inputs(0, 4, 1, width, 795 + width as u64);
        run_cuda_case(
            &moe_weighted(16, width, save_x),
            rows,
            &wts,
            &acts,
            Pins::all(F32_FORM),
            Compute::Exact,
            ("cuda_rgn_small_wide_f32", 1e-4),
        );
        run_cuda_case(
            &moe_weighted(16, width, save_x),
            rows,
            &wts,
            &acts,
            bf16_act_pins(),
            Compute::Bf16,
            ("cuda_rgn_small_wide_mix", 3e-2),
        );
    }

    run_variants_cuda(8192, 2);
}

#[test]
fn small_cuda_mixed_multicall() {
    let width = 8192usize;
    let g = moe_weighted(16, width, true);
    let weights = make_inputs(0, 4, 1, width, 811);
    let pins = bf16_act_pins();
    for settings in runs() {
        if settings.gpu().map(|b| b.name()) != Some("cuda") {
            continue;
        }
        let dev = Device::guess(&settings).pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, 2)], &dev).unwrap();
        let mut exe = open(plan, &settings).unwrap();
        for (i, w) in weights.iter().enumerate() {
            exe.load(i as u32, w.view()).unwrap();
        }
        for call in 0..3u64 {
            let acts = make_inputs(3, 0, 2, width, 820 + call);
            let want = run(&g, &weights, 0, &acts).unwrap();
            let views: Vec<_> = acts.iter().map(Tensor::view).collect();
            let got = exe.run(&views).unwrap();
            for (go, wo) in got.iter().zip(&want) {
                assert!(max_abs_diff(go.floats().unwrap(), wo.floats().unwrap()) < 3e-2);
            }
        }
    }
}

#[test]
fn small_cuda_two_chains() {
    let (rows, width) = (2usize, 8192usize);
    let m = model_of(16, width);
    let [a0, r0, wp0, g0, wn0, a1, r1, wp1, g1, wn1] = m.entry(
        EntryKind::Forward,
        [
            row_port(),
            row_port(),
            vec_port(),
            vec_port(),
            vec_port(),
            row_port(),
            row_port(),
            vec_port(),
            vec_port(),
            vec_port(),
        ],
    );
    let h0 =
        trace_gate(&a0.rms_norm(&Norm::of(wp0), 1e-6), &r0, &g0).rms_norm(&Norm::of(wn0), 1e-6);
    let h1 =
        trace_gate(&a1.rms_norm(&Norm::of(wp1), 1e-6), &r1, &g1).rms_norm(&Norm::of(wn1), 1e-6);
    let g = m.finish([(Role::Logits, &h0), (Role::Logits, &h1)]);
    for settings in runs() {
        if settings.gpu().map(|b| b.name()) != Some("cuda") {
            continue;
        }
        let dev = Device::guess(&settings)
            .with_compute(Compute::Exact)
            .pinned(Pins::all(F32_FORM));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let small_steps = plan
            .steps
            .iter()
            .filter(|s| {
                matches!(
                    s.kernel.source(),
                    Source::Fixed { entry, .. } if entry == "cuda_rgn_small_t1_gen_f32"
                )
            })
            .count();
        assert_eq!(
            small_steps, 2,
            "expected 2 independent resid_gate_small steps"
        );
        let mut exe = open(plan, &settings).unwrap();
        for call in 0..3u64 {
            let mut noise = Noise(910 + call);
            let mut inputs = Vec::with_capacity(10);
            for _ in 0..2 {
                inputs.push(draw(vec![rows, width], &mut noise));
                inputs.push(draw(vec![rows, width], &mut noise));
                inputs.push(draw(vec![width], &mut noise));
                inputs.push(draw(vec![width], &mut noise));
                inputs.push(draw(vec![width], &mut noise));
            }
            let want = run(&g, &[], 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = exe.run(&views).unwrap();
            for (go, wo) in got.iter().zip(&want) {
                assert!(max_abs_diff(go.floats().unwrap(), wo.floats().unwrap()) < 1e-4);
            }
        }
    }
}

#[test]
fn small_knobs_override() {
    let sm121 = cuda_plat("sm_121a", 48);
    let base = Device::default().on(sm121).pinned(bf16_act_pins());
    let g = post_weighted(32, 8192, true);
    let find_small = |plan: &tessera_lower::Plan| -> Option<(String, u64)> {
        plan.steps.iter().find_map(|s| match s.kernel.source() {
            Source::Fixed { text, entry, .. } if entry.starts_with("cuda_rgn_small_") => Some((
                text[tessera_device::Backend::Cuda]
                    .lines()
                    .take_while(|l| l.starts_with("#define "))
                    .collect::<Vec<_>>()
                    .join("\n"),
                s.kernel.load_key().unwrap(),
            )),
            _ => None,
        })
    };

    // Default keeps the base source and `MAX_ROWS` bound.
    let p_def = lower(&g, 0, &[(Rows, 8)], &base).unwrap();
    let (def_src, _def_key) = find_small(&p_def).expect("small at rows=8");
    assert!(!def_src.starts_with("#define RGN_SMALL_MIN_BLOCKS"));
    assert!(find_small(&lower(&g, 0, &[(Rows, 12)], &base).unwrap()).is_none());

    // Override `max_rows` above and below default.
    let mut dev_hi = base.clone();
    dev_hi
        .knobs
        .parse("cuda_resid_gate_norm:min_rows=32")
        .unwrap();
    assert!(find_small(&lower(&g, 0, &[(Rows, 12)], &dev_hi).unwrap()).is_none());
    dev_hi
        .knobs
        .parse("cuda_resid_gate_small:max_rows=16")
        .unwrap();
    assert!(find_small(&lower(&g, 0, &[(Rows, 12)], &dev_hi).unwrap()).is_some());

    let mut dev_lo = base.clone();
    dev_lo
        .knobs
        .parse("cuda_resid_gate_small:max_rows=4")
        .unwrap();
    assert!(find_small(&lower(&g, 0, &[(Rows, 8)], &dev_lo).unwrap()).is_none());
}
