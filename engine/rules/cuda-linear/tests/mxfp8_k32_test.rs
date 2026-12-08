//! Lowering, parity, edge-case, and benchmark tests for `mxfp8_k32`.

mod common;

use tessera_cuda_linear as _;

use common::{assert_close, cuda_asked, gpu_out, names, rand_tensor, ref_out, step_entry};
use common::{cuda_runner, step_text, with_knobs};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Compute, Device, Pins, Settings, explain, lower};
use tessera_run::open;
use tessera_testkit::{Noise, max_abs_diff};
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

fn f32_port(d: Vec<DimExpr>) -> Port {
    Port {
        role: Role::Logits,
        ty: TensorType::new(d, DType::F32),
    }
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
            f32_port(row_dims(batch, &[k.into()])),
            f32_port(row_dims(batch, &[(hc * h).into()])),
        ],
    );
    let mix_w = down.matmul(&up).act(Act::Sigmoid);
    let prod = if swap_mul {
        mix_w.mul(&hn)
    } else {
        hn.mul(&mix_w)
    };
    let out = prod
        .reshape(row_dims(batch, &[hc.into(), h.into()]))
        .mean(if batch.is_some() { 2 } else { 1 });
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
    let [x] = m.entry(EntryKind::Forward, [f32_port(row_dims(batch, &[k.into()]))]);
    m.finish([(Role::Logits, &x.matmul(&w))])
}

fn mm_graph(n: u64, k: u64) -> Graph {
    mm_graph_batch(n, k, None)
}

fn cuda_live() -> Option<Settings> {
    cuda_runner()
        .filter(|(_, gpu)| gpu.fp16_tile().is_some())
        .map(|(set, _)| set)
}

fn run_k32_parity(
    settings: &Settings,
    g: &Graph,
    (w_key, rule, label): (&str, &str, &str),
    (m, compute, act_form): (usize, Compute, &'static dyn Stored),
    (w_t, ins): (&Tensor, &[Tensor]),
    tols: (f32, f32),
) {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let dev = Device::guess(settings)
        .pinned(Pins::all(act_form).pin(w_key, mx8))
        .with_compute(compute)
        .favoring(rule);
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
    let want = ref_out(g, std::slice::from_ref(w_t), ins);
    let got = gpu_out(plan, settings, &[w_t], ins);
    assert_close(&want, &got, tols.1, tols.0, label);
}

#[allow(clippy::too_many_arguments)]
fn check_hc_up(
    s: &Settings,
    m: usize,
    hc: u64,
    h: u64,
    k: u64,
    compute: Compute,
    act_bf16: bool,
    swap_mul: bool,
) {
    let (mx8, act): (_, &'static dyn Stored) = (
        named("mxfp8").unwrap(),
        if act_bf16 { BF16_FORM } else { F32_FORM },
    );
    let (g, mut rng) = (
        hc_up_graph(hc, h, k, swap_mul, false),
        Noise(100 + m as u64 + k),
    );
    let down = rand_tensor(&mut rng, vec![m, k as usize], 0.5, act);
    let hn = rand_tensor(&mut rng, vec![m, (hc * h) as usize], 0.5, act);
    let up = rand_tensor(&mut rng, vec![(hc * h) as usize, k as usize], 0.25, mx8);
    let tols = match (m >= 2 && compute == Compute::Bf16, act_bf16) {
        (true, _) => (0.05, 0.995),
        (false, true) => (0.02, 0.999),
        _ => (1e-4, 0.999999),
    };
    let lbl = format!("hc_up m={m} hc={hc} h={h} k={k} {compute:?} bf16={act_bf16}");
    run_k32_parity(
        s,
        &g,
        ("up", "cuda_hc_up_mix_mxfp8", &lbl),
        (m, compute, act),
        (&up, &[down, hn]),
        tols,
    );
}

fn check_mm_k32(
    s: &Settings,
    m: usize,
    n: u64,
    k: u64,
    compute: Compute,
    act_bf16: bool,
    seed: u64,
) {
    let (mx8, act): (_, &'static dyn Stored) = (
        named("mxfp8").unwrap(),
        if act_bf16 { BF16_FORM } else { F32_FORM },
    );
    let (g, mut rng) = (mm_graph(n, k), Noise(seed));
    let x = rand_tensor(&mut rng, vec![m, k as usize], 0.5, act);
    let w = rand_tensor(&mut rng, vec![n as usize, k as usize], 0.25, mx8);
    let tols = match (m >= 2 && compute == Compute::Bf16, act_bf16) {
        (true, _) => (0.25, 0.995),
        (false, true) => (0.05, 0.999),
        _ => (1e-4, 0.999999),
    };
    let lbl = format!("mm_k32 m={m} n={n} k={k} {compute:?} bf16={act_bf16}");
    run_k32_parity(
        s,
        &g,
        ("w", "cuda_mm_mxfp8_k32", &lbl),
        (m, compute, act),
        (&w, &[x]),
        tols,
    );
}

fn check_select_guards() {
    let settings = Settings::default();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let gb10 = cuda_platform("sm_121", "NVIDIA GB10");
    let cases = [
        (gb10.clone(), true),
        (cuda_platform("sm_70", "Tesla V100"), true),
        (cuda_platform("sm_61", "NVIDIA GTX 1080 Ti"), false),
    ];
    let (g_hc, g_mm) = (hc_up_graph(4, 64, 320, false, false), mm_graph(256, 320));
    let has_early = |st: &tessera_lower::Step| {
        assert!(st.kernel.pdl());
        let ls = st.kernel.launches(st);
        matches!(ls[0].args.last(), Some(tessera_lower::Arg::Value(b)) if u32::from_ne_bytes(b[..4].try_into().unwrap()) & 64 != 0)
    };
    let mk_dev = |p: &Platform, pins: &Pins, c| {
        Device::guess(&settings)
            .on(p.clone())
            .pinned(pins.clone())
            .with_compute(c)
    };

    for act in [F32_FORM, BF16_FORM] {
        let pins = Pins::all(act).pin("up", mx8).pin("w", mx8);
        for compute in [Compute::Exact, Compute::Bf16] {
            for (plat, hit) in &cases {
                let dev = mk_dev(plat, &pins, compute);
                for m in [1u64, 3, 64] {
                    for (g, rule) in [
                        (&g_hc, "cuda_hc_up_mix_mxfp8"),
                        (&g_mm, "cuda_mm_mxfp8_k32"),
                    ] {
                        let p = lower(g, 0, &[(Rows, m)], &dev);
                        if *hit {
                            let p = p.expect(rule);
                            assert_eq!((p.steps.len(), p.steps[0].rule), (1, rule));
                            assert!(has_early(&p.steps[0]));
                        } else if let Ok(p) = p {
                            assert!(p.steps.iter().all(|s| s.rule != rule));
                        }
                    }
                }
            }
        }
    }

    let dev = mk_dev(
        &gb10,
        &Pins::all(F32_FORM).pin("up", mx8).pin("w", mx8),
        Compute::Bf16,
    );
    // Multi-consumer mix_w must not fuse.
    let p_exp = lower(&hc_up_graph(4, 64, 320, false, true), 0, &[(Rows, 3)], &dev).unwrap();
    assert!(p_exp.steps.iter().all(|s| s.rule != "cuda_hc_up_mix_mxfp8"));

    // K % 256 == 0 skips mm_k32, but fuses hc_up_mix.
    let g_mm256 = mm_graph(2560, 256);
    let (g_hc256, g_hc512) = (
        hc_up_graph(4, 2048, 256, false, false),
        hc_up_graph(4, 64, 512, false, false),
    );
    for m in [1u64, 3, 64] {
        let p_mm = lower(&g_mm256, 0, &[(Rows, m)], &dev).expect("lower mm256");
        assert!(p_mm.steps.iter().all(|s| s.rule != "cuda_mm_mxfp8_k32"));
        for g in [&g_hc256, &g_hc512] {
            let p = lower(g, 0, &[(Rows, m)], &dev).expect("lower hc k256");
            assert_eq!(p.steps[0].rule, "cuda_hc_up_mix_mxfp8");
        }
    }

    // Non-weighed Entry inputs never lower to mxfp8 k32 rules.
    let m1 = Model::new(vec![Dim::bounded(Rows, 64)]);
    let [d, hn, up] = m1.entry(
        EntryKind::Forward,
        [
            f32_port(vec![Rows.into(), 320.into()]),
            f32_port(vec![Rows.into(), 256.into()]),
            f32_port(vec![256.into(), 320.into()]),
        ],
    );
    let mm = d.matmul(&Linear::of(up));
    let o1 = hn
        .mul(&mm.act(Act::Sigmoid))
        .reshape(vec![Rows.into(), 4.into(), 64.into()])
        .mean(1);
    let g_in = m1.finish([(Role::Logits, &o1), (Role::Logits, &mm)]);
    let p_in = lower(&g_in, 0, &[(Rows, 1)], &dev).unwrap();
    assert!(
        p_in.steps
            .iter()
            .all(|s| !matches!(s.rule, "cuda_hc_up_mix_mxfp8" | "cuda_mm_mxfp8_k32"))
    );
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
            .with_compute(compute)
            .favoring("cuda_mm_mxfp8_k32");
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower edge");
        assert_eq!(plan.steps[0].rule, "cuda_mm_mxfp8_k32");

        // Large finite values must not overflow or produce NaN.
        let x_big = Tensor::f32(vec![m, 96], vec![131072.0f32; m * 96]);
        let w_unit = Tensor::f32(vec![32, 96], mx8.roundtrip(&vec![0.5f32; 32 * 96]));
        let mut runner = open(plan, settings).expect("open edge");
        runner.load(0, w_unit.view()).expect("load w");
        let out_big = runner.run(&[x_big.view()]).expect("run big").remove(0);
        let vals = out_big.floats().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()), "m={m} non-finite");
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
fn hc_up_m1_parity() {
    let Some(s) = cuda_live() else { return };
    for &(hc, h, k, c, bf, sw) in &[
        (2, 64, 32, Compute::Exact, false, false),
        (3, 64, 96, Compute::Exact, false, true),
        (4, 256, 256, Compute::Exact, false, false),
        (4, 256, 256, Compute::Bf16, true, true),
        (4, 2048, 256, Compute::Bf16, true, false),
    ] {
        check_hc_up(&s, 1, hc, h, k, c, bf, sw);
    }
}

#[test]
fn hc_up_mxfp8_parity() {
    let Some(s) = cuda_live() else { return };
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
        check_hc_up(&s, m, hc, h, k, compute, bf16, swap);
    }
    check_hc4_tc_rounding(&s);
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
        .map(|i| [1.0, -0.5, 0.0078125, 0.25][i % 4])
        .collect();
    let up_raw: Vec<f32> = (0..(hc * h * k) as usize)
        .map(|i| [1.0, -0.5, 0.25, 0.5, -1.0][(i * 7 + 3) % 5])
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
        let out = runner.run(&[down_t.view(), hn_t.view()]).unwrap().remove(0);
        out.floats().unwrap().to_vec()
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
    if let Some(settings) = cuda_live() {
        let cases = [
            (1, 256, 320, Compute::Exact, false),
            (1, 256, 320, Compute::Bf16, true),
            (1, 64, 544, Compute::Exact, false),
            (1, 64, 800, Compute::Bf16, true),
            (3, 256, 320, Compute::Bf16, true),
            (4, 48, 96, Compute::Exact, false),
            (4, 64, 736, Compute::Bf16, true),
            (4, 64, 800, Compute::Exact, false),
            (8, 64, 160, Compute::Bf16, false),
            (8, 64, 800, Compute::Bf16, true),
            (12, 48, 320, Compute::Bf16, true),
            (17, 48, 320, Compute::Bf16, true),
            (64, 128, 320, Compute::Bf16, true),
            (129, 128, 320, Compute::Bf16, true),
            (129, 64, 640, Compute::Bf16, false),
            (256, 256, 320, Compute::Bf16, true),
            (19, 16, 32, Compute::Exact, false),
        ];
        for (m, n, k, compute, bf16) in cases {
            check_mm_k32(&settings, m, n, k, compute, bf16, 200 + m as u64 + k);
        }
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
    let Some(s) = cuda_live() else { return };
    check_edges(&s);
}

#[test]
#[ignore]
fn bench_qwen38_mxfp8_k32() {
    let Some(s) = cuda_live() else { return };
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let mut rng = Noise(42);
    let run_one = |g: &Graph, pins: Pins, w: &Tensor, m: usize, ins: &[Tensor]| {
        let dev = Device::guess(&s).pinned(pins).with_compute(Compute::Bf16);
        let plan = lower(g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let names = names(&plan);
        let n = plan.steps.len();
        let mut r = open(plan, &s).unwrap();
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
    let (g1, g2) = (hc_up_graph(4, 2560, 320, false, false), mm_graph(2560, 320));
    bench(
        "hc_up",
        &g1,
        "up",
        10240,
        320,
        &[1, 3, 4, 8, 16, 1024],
        true,
    );
    bench(
        "shared_down",
        &g2,
        "w",
        2560,
        320,
        &[1, 3, 4, 8, 16, 1280, 2048],
        false,
    );
}
