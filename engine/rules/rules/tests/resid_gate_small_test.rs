//! Lowering, decline guards, and CUDA parity for `resid_gate_small`.

use tessera_rules as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{
    Compute, Device, Limits, Pins, Platform, Shape, Source, T, Tree, lower, rules,
};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role, Tensor as TrTensor, Vector};

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

fn row_port() -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    }
}

fn vec_port() -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new([Hidden], DType::F32),
    }
}

fn model_of(max_rows: u64, width: usize) -> Model {
    Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, width as u64),
    ])
}

fn trace_gate(branch: &TrTensor, resid: &TrTensor, w: &TrTensor) -> TrTensor {
    let b = w.act(Act::Sigmoid);
    let r = b
        .shift(1.0)
        .act(Act::SignedSqrt)
        .mul(&w.act(Act::Softplus).scale(-0.5).act(Act::Exp));
    branch
        .mul_vector(&Vector::of(b))
        .add(&resid.mul_vector(&Vector::of(r)))
}

fn bf16_all_pins() -> Pins {
    Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
}

fn bf16_act_pins() -> Pins {
    Pins::all(F32_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
}

fn cuda_plat(arch: &str, units: usize) -> Platform {
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    let mut plat = Platform::assumed(lim);
    (plat.backend, plat.arch, plat.units) = ("cuda".into(), arch.into(), units);
    plat.bandwidth = 273e9;
    plat
}

fn make_inputs(n_rows: usize, n_vecs: usize, rows: usize, width: usize, seed: u64) -> Vec<Tensor> {
    let mut noise = Noise(seed);
    let mut out = Vec::with_capacity(n_rows + n_vecs);
    for _ in 0..n_rows {
        out.push(draw(vec![rows, width], &mut noise));
    }
    for _ in 0..n_vecs {
        out.push(draw(vec![width], &mut noise));
    }
    out
}

fn post_graph(max_rows: u64, width: usize, eps: f32, save_x: bool, root_post: bool) -> Graph {
    let m = model_of(max_rows, width);
    let [a, resid, wp, gate, wn] = m.entry(
        EntryKind::Forward,
        [row_port(), row_port(), vec_port(), vec_port(), vec_port()],
    );
    let post = a.rms_norm(&Norm::of(wp), eps);
    let x = trace_gate(&post, &resid, &gate);
    let h = x.rms_norm(&Norm::of(wn), eps);
    match (save_x, root_post) {
        (true, true) => m.finish([
            (Role::Logits, &h),
            (Role::Logits, &x),
            (Role::Logits, &post),
        ]),
        (true, false) => m.finish([(Role::Logits, &h), (Role::Logits, &x)]),
        (false, _) => m.finish([(Role::Logits, &h)]),
    }
}

fn post_weighted(max_rows: u64, width: usize, save_x: bool) -> Graph {
    let m = model_of(max_rows, width);
    let [a_in, r_in] = m.entry(EntryKind::Forward, [row_port(), row_port()]);
    let (a, r) = (a_in.scale(1.0), r_in.scale(1.0));
    let wp = m.weight(&[PathSeg::Index(0)], TensorType::new([Hidden], DType::F32));
    let gate = m.weight(&[PathSeg::Index(1)], TensorType::new([Hidden], DType::F32));
    let wn = m.weight(&[PathSeg::Index(2)], TensorType::new([Hidden], DType::F32));
    let post = a.rms_norm(&Norm::of(wp), 1e-12);
    let x = trace_gate(&post, &r, &gate);
    let h = x.rms_norm(&Norm::of(wn), 1e-12);
    if save_x {
        m.finish([(Role::Logits, &h), (Role::Logits, &x)])
    } else {
        m.finish([(Role::Logits, &h)])
    }
}

fn moe_graph(max_rows: u64, width: usize, swap_add: bool, save_x: bool, root_sh: bool) -> Graph {
    let m = model_of(max_rows, width);
    let [sh_in, routed, resid, w_sh, w_post, gate, w_next] = m.entry(
        EntryKind::Forward,
        [
            row_port(),
            row_port(),
            row_port(),
            vec_port(),
            vec_port(),
            vec_port(),
            vec_port(),
        ],
    );
    let shared = sh_in.rms_norm(&Norm::of(w_sh), 1e-12);
    let sum = if swap_add {
        shared.add(&routed)
    } else {
        routed.add(&shared)
    };
    let post = sum.rms_norm(&Norm::of(w_post), 1e-12);
    let x = trace_gate(&post, &resid, &gate);
    let h = x.rms_norm(&Norm::of(w_next), 1e-12);
    match (save_x, root_sh) {
        (true, true) => m.finish([
            (Role::Logits, &h),
            (Role::Logits, &x),
            (Role::Logits, &shared),
        ]),
        (true, false) => m.finish([(Role::Logits, &h), (Role::Logits, &x)]),
        (false, _) => m.finish([(Role::Logits, &h)]),
    }
}

fn moe_weighted(max_rows: u64, width: usize, save_x: bool) -> Graph {
    let m = model_of(max_rows, width);
    let [sh_in, rt_in, r_in] = m.entry(EntryKind::Forward, [row_port(), row_port(), row_port()]);
    let (sh, rt, r) = (sh_in.scale(1.0), rt_in.scale(1.0), r_in.scale(1.0));
    let w_sh = m.weight(&[PathSeg::Index(0)], TensorType::new([Hidden], DType::F32));
    let wp = m.weight(&[PathSeg::Index(1)], TensorType::new([Hidden], DType::F32));
    let gate = m.weight(&[PathSeg::Index(2)], TensorType::new([Hidden], DType::F32));
    let wn = m.weight(&[PathSeg::Index(3)], TensorType::new([Hidden], DType::F32));
    let post = rt
        .add(&sh.rms_norm(&Norm::of(w_sh), 1e-12))
        .rms_norm(&Norm::of(wp), 1e-12);
    let x = trace_gate(&post, &r, &gate);
    let h = x.rms_norm(&Norm::of(wn), 1e-12);
    if save_x {
        m.finish([(Role::Logits, &h), (Role::Logits, &x)])
    } else {
        m.finish([(Role::Logits, &h)])
    }
}

fn add_weighted(max_rows: u64, width: usize, save_x: bool) -> Graph {
    let m = model_of(max_rows, width);
    let [a_in, b_in, r_in] = m.entry(EntryKind::Forward, [row_port(), row_port(), row_port()]);
    let (a, b, r) = (a_in.scale(1.0), b_in.scale(1.0), r_in.scale(1.0));
    let wp = m.weight(&[PathSeg::Index(0)], TensorType::new([Hidden], DType::F32));
    let gate = m.weight(&[PathSeg::Index(1)], TensorType::new([Hidden], DType::F32));
    let wn = m.weight(&[PathSeg::Index(2)], TensorType::new([Hidden], DType::F32));
    let post = a.add(&b).rms_norm(&Norm::of(wp), 1e-12);
    let x = trace_gate(&post, &r, &gate);
    let h = x.rms_norm(&Norm::of(wn), 1e-12);
    if save_x {
        m.finish([(Role::Logits, &h), (Role::Logits, &x)])
    } else {
        m.finish([(Role::Logits, &h)])
    }
}

fn check_lowered_step(g: &Graph, rows: u64, dev: &Device, want: (&str, &str), save_x: bool) {
    let plan = lower(g, 0, &[(Rows, rows)], dev).expect("lowers");
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == want.0)
        .unwrap_or_else(|| {
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            panic!("expected {} in {:?}", want.0, names);
        });
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected Fixed source");
    };
    assert_eq!(entry, want.1);
    assert_eq!(
        step.kernel.shape(),
        Some(Shape::Grid {
            across: rows as usize,
            down: 1,
            threads: 1024,
        })
    );
    let launches = step.kernel.launches(step);
    assert_eq!(launches.len(), 1);
    assert_eq!(launches[0].args.len(), 15);
    assert_eq!(step.also.len(), usize::from(save_x));
}

fn check_declines(g: &Graph, rows: u64, dev: &Device) {
    let plan = lower(g, 0, &[(Rows, rows)], dev).expect("fallback lowers");
    for step in &plan.steps {
        if let Source::Fixed { entry, .. } = step.kernel.source() {
            assert!(
                !entry.starts_with("cuda_rgn_small_"),
                "unexpected small kernel {entry}"
            );
        }
    }
}

fn run_cuda_case(
    g: &Graph,
    rows: usize,
    weights: &[Tensor],
    inputs: &[Tensor],
    pins: Pins,
    compute: Compute,
    check: (&str, f32),
) {
    let (want_entry, tol) = check;
    let want = run(g, weights, 0, inputs).unwrap();
    for settings in runs() {
        let Some(gpu) = settings.gpu() else {
            continue;
        };
        if gpu.name() != "cuda" {
            continue;
        }
        let dev = Device::guess(&settings)
            .with_compute(compute)
            .pinned(pins.clone());
        let plan = lower(g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let has_entry = plan.steps.iter().any(
            |s| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == want_entry),
        );
        assert!(has_entry, "expected {want_entry}");
        let mut exe = open(plan, &settings).unwrap();
        for (i, w) in weights.iter().enumerate() {
            exe.load(i as u32, w.view()).unwrap();
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = exe.run(&views).unwrap();
        assert_eq!(got.len(), want.len());
        for (g_out, w_out) in got.iter().zip(&want) {
            let diff = max_abs_diff(g_out.floats().unwrap(), w_out.floats().unwrap());
            assert!(diff < tol, "{want_entry}: diff={diff:.3e} >= {tol:.3e}");
        }
    }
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
    let mut low_threads = cuda_plat("sm_75", 16);
    low_threads.limits.group_threads = 512;
    check_declines(&gp, 1, &Device::default().on(low_threads));

    let mut low_smem = cuda_plat("sm_75", 16);
    low_smem.limits.group_bytes = 128;
    check_declines(&gp, 1, &Device::default().on(low_smem));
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
    let rule = rules()
        .into_iter()
        .find(|r| r.name == "cuda_resid_gate_small")
        .expect("cuda_resid_gate_small registered");
    for (rows, width) in [(1u64, 0usize), (0, 8192)] {
        let g = post_graph(16, width, 1e-6, true, false);
        let tree = Tree::new(
            &g,
            0,
            &[(Rows, rows)],
            &Pins::all(F32_FORM),
            Device::default().kept,
        )
        .unwrap();
        for idx in 0..tree.len() {
            assert!(rule.propose.at(&tree, T(idx as u32)).is_none());
        }
    }
}

#[test]
fn small_roots_keys() {
    let sm121 = cuda_plat("sm_121a", 48);
    let dev = Device::default()
        .on(sm121.clone())
        .pinned(Pins::all(F32_FORM));
    let g_root_post = post_graph(16, 8192, 1e-6, true, true);
    let p_post = lower(&g_root_post, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(p_post.steps.len(), 2);
    assert!(
        p_post
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_resid_gate_norm_save")
    );

    let g_root_sh = moe_graph(16, 8192, false, true, true);
    let p_sh = lower(&g_root_sh, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(p_sh.steps.len(), 2);
    assert!(
        p_sh.steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_add_post_resid_gate_norm_save")
    );

    let key = |eps: f32, save_x: bool, pins: Pins| -> u64 {
        let g = post_graph(16, 8192, eps, save_x, false);
        let d = Device::default().on(sm121.clone()).pinned(pins);
        lower(&g, 0, &[(Rows, 1)], &d).unwrap().steps[0]
            .kernel
            .load_key()
            .unwrap()
    };
    let k0 = key(1e-6, true, Pins::all(F32_FORM));
    assert_ne!(k0, key(1e-12, true, Pins::all(F32_FORM)));
    assert_ne!(k0, key(1e-6, false, Pins::all(F32_FORM)));
    assert_ne!(k0, key(1e-6, true, bf16_all_pins()));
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
