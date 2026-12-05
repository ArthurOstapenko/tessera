//! Lowering, parity, edge-case, and benchmark tests for `mxfp8_k32`.

mod common;

use tessera_cuda_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use common::{cuda_asked, step_entry, step_text, try_cuda_runner, with_knobs};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Pins, Settings, explain, lower};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn cuda_platform(arch: &str, name: &str) -> Platform {
    cuda_asked(arch, name, 48 * 1024, 273e9, false)
}

fn row_dims(batch: Option<u64>, tail: &[DimExpr]) -> Vec<DimExpr> {
    let mut d = vec![DimExpr::from(Rows)];
    if let Some(b) = batch {
        d.push(b.into());
    }
    d.extend_from_slice(tail);
    d
}

fn hc_up_graph_batch(
    hc: u64,
    h: u64,
    k: u64,
    swap_mul: bool,
    expose_mix_w: bool,
    batch: Option<u64>,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 2048)]);
    let up = Linear::of(m.weight(
        &[PathSeg::Field("up".into())],
        TensorType::new(vec![(hc * h).into(), k.into()], DType::F32),
    ));
    let [down, hn] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Logits,
                ty: TensorType::new(row_dims(batch, &[k.into()]), DType::F32),
            },
            Port {
                role: Role::Logits,
                ty: TensorType::new(row_dims(batch, &[(hc * h).into()]), DType::F32),
            },
        ],
    );
    let mix_w = down.matmul(&up).act(Act::Sigmoid);
    let prod = if swap_mul {
        mix_w.mul(&hn)
    } else {
        hn.mul(&mix_w)
    };
    let axis = if batch.is_some() { 2 } else { 1 };
    let out = prod
        .reshape(row_dims(batch, &[hc.into(), h.into()]))
        .mean(axis);
    if expose_mix_w {
        m.finish([(Role::Logits, &out), (Role::Logits, &mix_w)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn hc_up_graph(hc: u64, h: u64, k: u64, swap_mul: bool, expose_mix_w: bool) -> Graph {
    hc_up_graph_batch(hc, h, k, swap_mul, expose_mix_w, None)
}

fn mm_graph_batch(n: u64, k: u64, batch: Option<u64>) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 4096)]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], DType::F32),
    ));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(row_dims(batch, &[k.into()]), DType::F32),
        }],
    );
    m.finish([(Role::Logits, &x.matmul(&w))])
}

fn mm_graph(n: u64, k: u64) -> Graph {
    mm_graph_batch(n, k, None)
}

fn cuda_live() -> Option<Settings> {
    try_cuda_runner()
        .filter(|(_, gpu)| gpu.bf16_tile().is_some())
        .map(|(set, _)| set)
}

fn rand_tensor(rng: &mut Noise, shape: Vec<usize>, scale: f32, form: &dyn Stored) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * scale).collect();
    Tensor::f32(shape, form.roundtrip(&raw))
}

#[allow(clippy::too_many_arguments)]
fn run_k32_parity(
    settings: &Settings,
    g: &Graph,
    w_key: &str,
    rule: &str,
    m: usize,
    compute: Compute,
    act_form: &'static dyn Stored,
    w_t: &Tensor,
    ins: &[Tensor],
    tols: (f32, f32),
    label: &str,
) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let dev = Device::guess(settings)
        .pinned(Pins::all(act_form).pin(w_key, mx8))
        .with_compute(compute);
    let plan = lower(g, 0, &[(Rows, m as u64)], &dev).expect("lower k32");
    assert_eq!(
        plan.steps.len(),
        1,
        "expected single step for {label}, got {:?}\n{:#?}",
        plan.steps
            .iter()
            .map(|s| (s.rule, s.kernel.name()))
            .collect::<Vec<_>>(),
        explain(g, 0, &[(Rows, m as u64)], &dev).unwrap()
    );
    assert_eq!(plan.steps[0].rule, rule, "wrong rule for {label}");
    let ref_out = run(g, std::slice::from_ref(w_t), 0, ins)
        .expect("interp k32")
        .remove(0);
    let mut runner = open(plan, settings).expect("open k32");
    runner.load(0, w_t.view()).expect("load w");
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let gpu_out = runner.run(&views).expect("run k32").remove(0);
    let (r, got) = (ref_out.floats().unwrap(), gpu_out.floats().unwrap());
    let (max_abs, cos) = (max_abs_diff(r, got), cosine_f32(r, got));
    assert!(
        max_abs <= tols.0 && cos >= tols.1,
        "{label} mismatch: max_abs={max_abs:e} cos={cos:.6}"
    );
}

#[allow(clippy::too_many_arguments)]
fn check_hc_up(
    settings: &Settings,
    m: usize,
    hc: u64,
    h: u64,
    k: u64,
    compute: Compute,
    act_bf16: bool,
    swap_mul: bool,
) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act: &'static dyn Stored = if act_bf16 { BF16_FORM } else { F32_FORM };
    let g = hc_up_graph(hc, h, k, swap_mul, false);
    let mut rng = Noise(100 + m as u64 + k);
    let down = rand_tensor(&mut rng, vec![m, k as usize], 0.5, act);
    let hn = rand_tensor(&mut rng, vec![m, (hc * h) as usize], 0.5, act);
    let up = rand_tensor(&mut rng, vec![(hc * h) as usize, k as usize], 0.25, mx8);
    let tols = if m >= 2 && compute == Compute::Bf16 {
        (0.05, 0.995)
    } else if act_bf16 {
        (0.02, 0.999)
    } else {
        (1e-4, 0.999999)
    };
    let label = format!("hc_up m={m} hc={hc} h={h} k={k} {compute:?} bf16={act_bf16}");
    run_k32_parity(
        settings,
        &g,
        "up",
        "cuda_hc_up_mix_mxfp8",
        m,
        compute,
        act,
        &up,
        &[down, hn],
        tols,
        &label,
    );
}

fn check_mm_k32(
    settings: &Settings,
    m: usize,
    n: u64,
    k: u64,
    compute: Compute,
    act_bf16: bool,
    seed: u64,
) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act: &'static dyn Stored = if act_bf16 { BF16_FORM } else { F32_FORM };
    let g = mm_graph(n, k);
    let mut rng = Noise(seed);
    let x = rand_tensor(&mut rng, vec![m, k as usize], 0.5, act);
    let w = rand_tensor(&mut rng, vec![n as usize, k as usize], 0.25, mx8);
    let tols = if m >= 2 && compute == Compute::Bf16 {
        (0.25, 0.995)
    } else if act_bf16 {
        (0.05, 0.999)
    } else {
        (1e-4, 0.999999)
    };
    let label = format!("mm_k32 m={m} n={n} k={k} {compute:?} bf16={act_bf16}");
    run_k32_parity(
        settings,
        &g,
        "w",
        "cuda_mm_mxfp8_k32",
        m,
        compute,
        act,
        &w,
        &[x],
        tols,
        &label,
    );
}

fn check_select_guards() {
    let settings = Settings::default();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let gb10 = cuda_platform("sm_121", "NVIDIA GB10");
    let sm75 = cuda_platform("sm_75", "NVIDIA T4");
    let g_hc = hc_up_graph(4, 64, 320, false, false);
    let g_mm = mm_graph(256, 320);

    for act in [F32_FORM, BF16_FORM] {
        let pins = Pins::all(act).pin("up", mx8).pin("w", mx8);
        for compute in [Compute::Exact, Compute::Bf16] {
            let dev_gb10 = Device::guess(&settings)
                .on(gb10.clone())
                .pinned(pins.clone())
                .with_compute(compute);
            let dev_sm75 = Device::guess(&settings)
                .on(sm75.clone())
                .pinned(pins.clone())
                .with_compute(compute);
            for m in [1u64, 3, 64] {
                let p_hc = lower(&g_hc, 0, &[(Rows, m)], &dev_gb10).expect("gb10 hc");
                assert_eq!(p_hc.steps.len(), 1);
                assert_eq!(p_hc.steps[0].rule, "cuda_hc_up_mix_mxfp8");
                let p_mm = lower(&g_mm, 0, &[(Rows, m)], &dev_gb10).expect("gb10 mm");
                assert_eq!(p_mm.steps.len(), 1);
                assert_eq!(p_mm.steps[0].rule, "cuda_mm_mxfp8_k32");

                if let Ok(p) = lower(&g_hc, 0, &[(Rows, m)], &dev_sm75) {
                    assert!(p.steps.iter().all(|s| s.rule != "cuda_hc_up_mix_mxfp8"));
                }
                if let Ok(p) = lower(&g_mm, 0, &[(Rows, m)], &dev_sm75) {
                    assert!(p.steps.iter().all(|s| s.rule != "cuda_mm_mxfp8_k32"));
                }
            }
        }
    }

    let dev = Device::guess(&settings)
        .on(gb10)
        .pinned(Pins::all(F32_FORM).pin("up", mx8).pin("w", mx8))
        .with_compute(Compute::Bf16);

    // Multi-consumer mix_w must not fuse.
    let g_exposed = hc_up_graph(4, 64, 320, false, true);
    let p_exp = lower(&g_exposed, 0, &[(Rows, 3)], &dev).expect("lower exposed");
    assert!(p_exp.steps.iter().all(|s| s.rule != "cuda_hc_up_mix_mxfp8"));

    // K % 256 == 0 skips mm_k32, but fuses hc_up_mix.
    let g_mm256 = mm_graph(2560, 256);
    let g_hc256 = hc_up_graph(4, 2048, 256, false, false);
    let g_hc512 = hc_up_graph(4, 64, 512, false, false);
    for m in [1u64, 3, 64] {
        let p_mm = lower(&g_mm256, 0, &[(Rows, m)], &dev).expect("lower mm256");
        assert!(p_mm.steps.iter().all(|s| s.rule != "cuda_mm_mxfp8_k32"));
        for g in [&g_hc256, &g_hc512] {
            let p = lower(g, 0, &[(Rows, m)], &dev).expect("lower hc k256");
            assert_eq!(p.steps[0].rule, "cuda_hc_up_mix_mxfp8");
        }
    }
}

fn check_edges(settings: &Settings) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let g = mm_graph(32, 96);
    let pins = Pins::all(F32_FORM).pin("w", mx8);
    for &(m, compute) in &[
        (1usize, Compute::Exact),
        (32, Compute::Bf16),
        (129, Compute::Bf16),
    ] {
        let dev = Device::guess(settings)
            .pinned(pins.clone())
            .with_compute(compute);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower edge");
        assert_eq!(plan.steps[0].rule, "cuda_mm_mxfp8_k32");

        // Large finite values must not overflow or produce NaN.
        let x_big = Tensor::f32(vec![m, 96], vec![131072.0f32; m * 96]);
        let w_unit = Tensor::f32(vec![32, 96], mx8.roundtrip(&vec![0.5f32; 32 * 96]));
        let mut runner = open(plan, settings).expect("open edge");
        runner.load(0, w_unit.view()).expect("load w");
        let out_big = runner.run(&[x_big.view()]).expect("run big").remove(0);
        let vals = out_big.floats().unwrap();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "m={m} non-finite output"
        );
        let want = 96.0 * 131072.0 * 0.5;
        let rel = (vals[0] - want).abs() / want;
        assert!(rel < 0.05, "m={m} got={} want={want}", vals[0]);

        // Row 0 NaN must not poison row 1.
        let mut x_nan_v = vec![1.0f32; m * 96];
        x_nan_v[7] = f32::NAN;
        let x_nan = Tensor::f32(vec![m, 96], x_nan_v);
        let out_nan = runner.run(&[x_nan.view()]).expect("run nan").remove(0);
        let nv = out_nan.floats().unwrap();
        assert!(nv[0].is_nan(), "m={m} expected NaN in row 0, got {}", nv[0]);
        if m > 1 {
            assert!(nv[32].is_finite(), "m={m} row 1 poisoned by row 0 NaN");
        }
    }
}

#[test]
fn hc_up_mxfp8_parity() {
    let Some(settings) = cuda_live() else {
        return;
    };
    for &(m, hc, h, k, compute, bf16, swap) in &[
        (1, 4, 256, 320, Compute::Exact, false, false),
        (1, 4, 256, 320, Compute::Bf16, true, true),
        (3, 4, 256, 320, Compute::Bf16, true, false),
        (4, 4, 48, 96, Compute::Exact, false, true),
        (8, 4, 64, 160, Compute::Bf16, false, false),
        (12, 4, 48, 320, Compute::Bf16, true, false),
        (17, 4, 48, 320, Compute::Bf16, true, false),
        (64, 4, 64, 320, Compute::Bf16, true, false),
        (65, 4, 64, 320, Compute::Bf16, true, false),
        (129, 4, 64, 320, Compute::Bf16, true, false),
        (129, 4, 16, 384, Compute::Bf16, false, true),
        (256, 4, 128, 320, Compute::Bf16, true, false),
        (1, 4, 256, 256, Compute::Bf16, true, false),
        (1, 4, 64, 512, Compute::Exact, false, false),
        (65, 4, 128, 256, Compute::Bf16, true, false),
        (33, 2, 64, 640, Compute::Bf16, true, false),
        (19, 4, 32, 32, Compute::Exact, false, false),
    ] {
        check_hc_up(&settings, m, hc, h, k, compute, bf16, swap);
    }
    check_hc4_tc_rounding(&settings);
}

fn check_hc4_tc_rounding(settings: &Settings) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let (hc, h, k) = (4u64, 64u64, 32u64);
    let g = hc_up_graph(hc, h, k, false, false);
    let pins = Pins::all(BF16_FORM).pin("up", mx8);
    let dev = Device::guess(settings)
        .pinned(pins)
        .with_compute(Compute::Bf16);

    // Exact MXFP8 inputs isolate BF16 rounding flags.
    let down_row: Vec<f32> = (0..k as usize)
        .map(|i| match i % 4 {
            0 => 1.0,
            1 => -0.5,
            2 => 0.0078125,
            _ => 0.25,
        })
        .collect();
    let up_raw: Vec<f32> = (0..(hc * h * k) as usize)
        .map(|i| match (i * 7 + 3) % 5 {
            0 => 1.0,
            1 => -0.5,
            2 => 0.25,
            3 => 0.5,
            _ => -1.0,
        })
        .collect();
    let hn_row: Vec<f32> = (0..(hc * h) as usize)
        .map(|i| 8.0 + ((i % 7) as f32) * 1.25)
        .collect();
    let up_t = Tensor::f32(vec![(hc * h) as usize, k as usize], up_raw);

    let run_rows = |m: usize| -> Vec<f32> {
        let down = down_row.repeat(m);
        let hn = hn_row.repeat(m);
        let down_t = Tensor::f32(vec![m, k as usize], BF16_FORM.roundtrip(&down));
        let hn_t = Tensor::f32(vec![m, (hc * h) as usize], BF16_FORM.roundtrip(&hn));
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower hc4 round");
        assert_eq!(plan.steps[0].rule, "cuda_hc_up_mix_mxfp8");
        let mut runner = open(plan, settings).expect("open hc4 round");
        runner.load(0, up_t.view()).expect("load up");
        runner
            .run(&[down_t.view(), hn_t.view()])
            .expect("run hc4 round")
            .remove(0)
            .floats()
            .unwrap()
            .to_vec()
    };

    let ref_m1 = run_rows(1);
    for m in [17usize, 65] {
        let got = run_rows(m);
        for row in 0..m {
            let slice = &got[row * h as usize..(row + 1) * h as usize];
            let diff = max_abs_diff(&ref_m1, slice);
            assert!(
                diff <= 1e-4,
                "hc4 rounding drift m={m} row={row}: max_abs={diff:e}"
            );
        }
    }
}

#[test]
fn mm_mxfp8_k32_parity() {
    let Some(settings) = cuda_live() else {
        return;
    };
    for &(m, n, k, compute, bf16) in &[
        (1, 256, 320, Compute::Exact, false),
        (1, 256, 320, Compute::Bf16, true),
        (3, 256, 320, Compute::Bf16, true),
        (4, 48, 96, Compute::Exact, false),
        (8, 64, 160, Compute::Bf16, false),
        (12, 48, 320, Compute::Bf16, true),
        (17, 48, 320, Compute::Bf16, true),
        (64, 128, 320, Compute::Bf16, true),
        (129, 128, 320, Compute::Bf16, true),
        (129, 64, 640, Compute::Bf16, false),
        (256, 256, 320, Compute::Bf16, true),
        (19, 16, 32, Compute::Exact, false),
    ] {
        check_mm_k32(&settings, m, n, k, compute, bf16, 200 + m as u64 + k);
    }
}

#[test]
fn mxfp8_k32_guards() {
    check_select_guards();
}

#[test]
fn mxfp8_k32_knobs_scope() {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let base = Device::default()
        .on(cuda_platform("sm_121", "NVIDIA GB10"))
        .pinned(Pins::all(F32_FORM).pin("up", mx8).pin("w", mx8))
        .with_compute(Compute::Bf16);
    let (g_hc, g_mm) = (hc_up_graph(4, 64, 320, false, false), mm_graph(256, 320));
    let step = |g, r, d: &Device| lower(g, 0, &[(Rows, r)], d).unwrap().steps.remove(0);

    let tuned = with_knobs(
        base.clone(),
        "mxfp8_k32",
        &["str_min=4", "m16_min=6", "tc_min=1"],
    );
    for g in [&g_hc, &g_mm] {
        let (s0, s1) = (step(g, 1, &base), step(g, 1, &tuned));
        for (s, vals) in [(&s0, [8, 2, 2]), (&s1, [4, 6, 1])] {
            let txt = step_text(s);
            for (k, v) in ["MK_STR_MIN", "MK_M16_MIN", "MK_TC_MIN"]
                .into_iter()
                .zip(vals)
            {
                assert!(txt.contains(&format!("#define {k} {v}")));
            }
        }
        assert_ne!(s0.kernel.load_key(), s1.kernel.load_key());
    }

    let dev_lo = with_knobs(base.clone(), "mxfp8_k32", &["m128_min_rows=33"]);
    let dev_hi = with_knobs(base.clone(), "mxfp8_k32", &["m128_min_rows=128"]);
    for (g, e64, e128) in [
        (&g_hc, "mk_hc4_tc", "mk_hc4_128_tc"),
        (&g_mm, "mk_mm_tc", "mk_mm128_tc"),
    ] {
        let (s64, s65) = (step(g, 64, &base), step(g, 65, &base));
        let (s64_lo, s65_hi) = (step(g, 64, &dev_lo), step(g, 65, &dev_hi));
        assert_eq!(
            [&s64, &s65, &s64_lo, &s65_hi].map(step_entry),
            [e64, e128, e128, e64]
        );
        assert_ne!(s64.kernel.load_key(), s64_lo.kernel.load_key());
        assert_ne!(s65.kernel.load_key(), s65_hi.kernel.load_key());
    }

    let (d_hc, d_mm) = (
        hc_up_graph_batch(4, 64, 320, false, false, Some(2)),
        mm_graph_batch(256, 320, Some(2)),
    );
    let dev_sc = with_knobs(
        base,
        "mxfp8_k32",
        &["str_min=4,rows=1..16", "m128_min_rows=33,rows=1..20"],
    );
    for (g, e64, e128) in [
        (&d_hc, "mk_hc4_tc", "mk_hc4_128_tc"),
        (&d_mm, "mk_mm_tc", "mk_mm128_tc"),
    ] {
        assert!(step_text(&step(g, 16, &dev_sc)).contains("#define MK_STR_MIN 4"));
        assert!(step_text(&step(g, 17, &dev_sc)).contains("#define MK_STR_MIN 8"));
        assert_eq!(
            [20, 21].map(|r| step_entry(&step(g, r, &dev_sc))),
            [e128, e64]
        );
    }
}

#[test]
fn mxfp8_k32_edges() {
    let Some(settings) = cuda_live() else {
        return;
    };
    check_edges(&settings);
}

#[test]
#[ignore]
fn bench_qwen38_mxfp8_k32() {
    let Some(settings) = cuda_live() else {
        return;
    };
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let mut rng = Noise(42);
    let run_one = |g: &Graph, pins: Pins, w: &Tensor, m: usize, ins: &[Tensor]| {
        let dev = Device::guess(&settings)
            .pinned(pins)
            .with_compute(Compute::Bf16);
        let plan = lower(g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let n = plan.steps.len();
        let mut r = open(plan, &settings).unwrap();
        r.load(0, w.view()).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        r.run(&views).unwrap();
        let iters = if m >= 1024 { 50 } else { 300 };
        let us: f64 = (0..n).map(|s| r.repeat(s, iters).unwrap() * 1e6).sum();
        (us, names)
    };
    let rand_bf = |rng: &mut Noise, r: usize, c: usize, s: f32| {
        let v: Vec<f32> = (0..r * c).map(|_| rng.draw() * s).collect();
        Tensor::f32(vec![r, c], BF16_FORM.roundtrip(&v))
    };
    let mut bench = |tag: &str, g: &Graph, key: &str, rows: usize, k: usize, ms: &[usize], hc| {
        let raw: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.25).collect();
        let w_mx = Tensor::f32(vec![rows, k], mx8.roundtrip(&raw));
        let w_bf = Tensor::f32(vec![rows, k], BF16_FORM.roundtrip(&raw));
        for &m in ms {
            let mut ins = vec![rand_bf(&mut rng, m, k, 0.5)];
            if hc {
                ins.push(rand_bf(&mut rng, m, rows, 0.5));
            }
            let (us_mx, nm_mx) = run_one(g, Pins::all(BF16_FORM).pin(key, mx8), &w_mx, m, &ins);
            let (us_bf, nm_bf) = run_one(g, Pins::all(BF16_FORM), &w_bf, m, &ins);
            println!(
                "{tag} M={m:4}: MXFP8={us_mx:7.2} us {nm_mx:?} | BF16={us_bf:7.2} us {nm_bf:?} | {:.2}x",
                us_bf / us_mx
            );
        }
    };
    bench(
        "hc_up",
        &hc_up_graph(4, 2560, 320, false, false),
        "up",
        10240,
        320,
        &[1, 3, 4, 8, 16, 1024],
        true,
    );
    bench(
        "shared_down",
        &mm_graph(2560, 320),
        "w",
        2560,
        320,
        &[1, 3, 4, 8, 16, 1280, 2048],
        false,
    );
}
