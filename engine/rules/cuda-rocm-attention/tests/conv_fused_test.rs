//! Fused CUDA decode conv SiLU and per-head RMS tests.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;

mod common;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{COMMIT, Device, PEEK, Pins, Platform, Shape, Source, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

struct Case(u64, u64, u32, u64, Option<f32>, bool);

fn build_graph_rows(c: &Case, fixed_rows: Option<u64>) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 6),
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, c.0),
    ]);
    let (r, h): (DimExpr, DimExpr) = (fixed_rows.map_or(Rows.into(), Into::into), Hidden.into());
    let tap_shape = vec![h.clone(), c.1.into()];
    let p = |role, sh, dt| Port {
        role,
        ty: TensorType::new(sh, dt),
    };
    let row_p = p(Role::Tokens, vec![r.clone(), h.clone()], DType::F32);
    let slot_p = p(Role::Slots, vec![r.clone()], DType::U32);
    let pos_p = p(Role::Positions, vec![r.clone()], DType::U32);
    let (x, w, slots, positions) = if c.5 {
        let w = m.weight(
            &[PathSeg::Field("conv_w".into())],
            TensorType::new(tap_shape, DType::F32),
        );
        let [x, s, p] = m.entry(EntryKind::Step, [row_p, slot_p, pos_p]);
        (x, w, s, p)
    } else {
        let wp = p(Role::Tokens, tap_shape, DType::F32);
        let [x, w, s, p] = m.entry(EntryKind::Step, [row_p, wp, slot_p, pos_p]);
        (x, w, s, p)
    };
    let hist = (c.1 - 1) * u64::from(c.2);
    let kept = m.kept(TensorType::new(
        vec![Seqs.into(), hist.into(), h],
        DType::F32,
    ));
    let act = x
        .conv_rows_dynamic(&w, c.2, &kept, [&slots, &positions])
        .act(Act::Silu);
    let out = if let Some(heads) = c.0.checked_div(c.3) {
        let n = act
            .reshape(vec![r, heads.into(), c.3.into()])
            .rms(1e-6 / c.3 as f32);
        c.4.map_or(n.clone(), |s| n.scale(s))
    } else {
        act
    };
    m.finish([(Role::Logits, &out)])
}

fn build_graph(c: &Case) -> Graph {
    build_graph_rows(c, None)
}

fn cuda_run() -> Option<tessera_lower::Settings> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
}

fn run1(r: &mut dyn Run, inp: &[Tensor]) -> Tensor {
    let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
    r.run(&vs).unwrap().remove(0)
}

fn make_inputs(at: &[(u32, u32)], c: &Case, rng: &mut Noise) -> Vec<Tensor> {
    let n = at.len();
    let x = Tensor::f32(
        vec![n, c.0 as usize],
        (0..n * c.0 as usize).map(|_| rng.draw()).collect(),
    );
    let slots = Tensor::u32(vec![n], at.iter().map(|&(s, _)| s).collect());
    let pos = Tensor::u32(vec![n], at.iter().map(|&(_, p)| p).collect());
    if c.5 {
        vec![x, slots, pos]
    } else {
        let w = Tensor::f32(
            vec![c.0 as usize, c.1 as usize],
            (0..(c.0 * c.1) as usize).map(|_| rng.draw()).collect(),
        );
        vec![x, w, slots, pos]
    }
}

fn cuda_entry(src: Source) -> &'static str {
    match src {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) => panic!("expected fixed cuda entry"),
    }
}

fn grid_xy(step: &tessera_lower::Step) -> (usize, usize) {
    match step.kernel.launches(step)[0].shape {
        Shape::Grid { across, down, .. } => (across, down),
        _ => panic!("expected grid launch"),
    }
}

fn synthetic_cuda_device() -> Device {
    let plat = Platform {
        units: 48,
        bandwidth: 273e9,
        ..common::test_platform("cuda", "sm_121", 96 * 1024)
    };
    Device::guess(&host()).on(plat).pinned(Pins::all(BF16_FORM))
}

#[test]
fn row1_lowering_and_guards() {
    let dev = synthetic_cuda_device();
    let sc = Some(128f32.sqrt().recip());
    let qwen_cases: &[(Case, &str, usize)] = &[
        (Case(2048, 4, 1, 128, None, true), "cf_row1_rms_bf16", 16),
        (Case(2048, 4, 1, 128, sc, true), "cf_row1_rms_bf16", 16),
        (Case(6144, 4, 1, 0, None, true), "cf_row1_silu_bf16", 48),
        (Case(10240, 4, 3, 0, None, true), "cf_row1_silu_bf16", 80),
        (Case(2048, 4, 1, 0, None, false), "cf_row1_silu_f32", 16),
    ];

    for (case, want_entry, want_across) in qwen_cases {
        let g = build_graph(case);
        let plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1, "expected single fused step");
        assert_eq!(cuda_entry(plan.steps[0].kernel.source()), *want_entry);
        assert_eq!(grid_xy(&plan.steps[0]).0, *want_across);

        // Peek plan exposes cf_row1_commit on commit twin with identical grid.
        let peek = lower(&g, 0, &[(Seqs, 6), (Rows, 1), (PEEK, 1)], &dev).unwrap();
        let cmt_range = peek.commit();
        assert_eq!(cmt_range.len(), 1, "expected single commit step");
        let cmt_step = &peek.steps[cmt_range.start];
        assert_eq!(cuda_entry(cmt_step.kernel.source()), "cf_row1_commit");
        assert_eq!(grid_xy(cmt_step).0, *want_across);
    }

    // Multi-row batches run one CTA row per slot.
    let g_r = build_graph(&Case(2048, 4, 1, 128, sc, true));
    let plan2 = lower(&g_r, 0, &[(Seqs, 6), (Rows, 2)], &dev).unwrap();
    assert_eq!(plan2.steps.len(), 1);
    assert_eq!(
        cuda_entry(plan2.steps[0].kernel.source()),
        "cf_rows_rms_bf16"
    );
    assert_eq!(grid_xy(&plan2.steps[0]), (16, 6));
    let peek2 = lower(&g_r, 0, &[(Seqs, 6), (Rows, 3), (PEEK, 1)], &dev).unwrap();
    let cmt2 = &peek2.steps[peek2.commit().start];
    assert_eq!(cuda_entry(cmt2.kernel.source()), "cf_rows_commit");

    // Dilated multi-row convs keep conv_rows_cuda.
    let g_dil = build_graph(&Case(2048, 4, 3, 0, None, true));
    let plan_dil = lower(&g_dil, 0, &[(Seqs, 6), (Rows, 2)], &dev).unwrap();
    assert_eq!(
        cuda_entry(plan_dil.steps[0].kernel.source()),
        "cc_rows32_bf16_s_io"
    );

    // BF16 activations at rows=1 still lower via conv_rows_cuda (_io).
    let bf16_act = dev
        .clone()
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM));
    let g_v = build_graph(&Case(2048, 4, 1, 0, None, true));
    let plan_bf16 = lower(&g_v, 0, &[(Seqs, 6), (Rows, 1)], &bf16_act).unwrap();
    assert_eq!(plan_bf16.steps.len(), 1);
    assert_eq!(
        cuda_entry(plan_bf16.steps[0].kernel.source()),
        "cc_rows32_bf16_s_io"
    );

    // Non-128-aligned width declines fused RMS cleanly.
    let g_bad = build_graph(&Case(192, 4, 1, 64, None, true));
    assert!(lower(&g_bad, 0, &[(Seqs, 6), (Rows, 1)], &dev).is_err());
}

#[test]
fn fused_live_parity() {
    let Some(settings) = cuda_run() else {
        return;
    };
    let sc = Some(128f32.sqrt().recip());
    let cases = [
        Case(256, 4, 1, 0, None, false),
        Case(256, 4, 1, 0, None, true),
        Case(256, 4, 3, 0, None, true),
        Case(256, 3, 2, 0, None, true),
        Case(256, 4, 1, 128, None, false),
        Case(256, 4, 1, 128, sc, true),
        Case(256, 4, 1, 64, sc, false),
        Case(260, 4, 1, 0, None, true),
    ];

    // Single rows, then batches with repeats and restarts.
    let steps: &[&[(u32, u32)]] = &[
        &[(0, 0)],
        &[(0, 1)],
        &[(2, 0)],
        &[(0, 2)],
        &[(0, 3)],
        &[(0, 4)],
        &[(2, 1)],
        &[(5, 0)],
        &[(0, 5)],
        &[(0, 0)],
        &[(0, 1), (2, 2)],
        &[(2, 3), (0, 2), (0, 3), (0, 4)],
        &[(5, 1), (5, 2), (5, 2), (1, 0)],
        &[(1, 1), (0, 0), (0, 1), (1, 2), (5, 3)],
    ];
    // A prefill-like batch spans more than one warp of rows.
    let long: Vec<(u32, u32)> = (0..40).map(|p| (3, p)).chain([(0, 2)]).collect();
    let steps: Vec<&[(u32, u32)]> = steps.iter().copied().chain([&long[..]]).collect();

    for c in cases {
        let g = build_graph(&c);
        let base_dev = Device::guess(&settings);
        let dev = if c.5 {
            base_dev.pinned(Pins::all(BF16_FORM))
        } else {
            base_dev
        };
        let mut rng = Noise(0xC04F_0001 ^ (c.0 << 8) ^ (c.3 << 2) ^ u64::from(c.2));
        let static_w = c.5.then(|| {
            let vals: Vec<f32> = (0..(c.0 * c.1) as usize).map(|_| rng.draw()).collect();
            Tensor::f32(vec![c.0 as usize, c.1 as usize], BF16_FORM.roundtrip(&vals))
        });
        // Favor the fused rule so long batches run it too.
        let dev = dev.favoring("conv_silu_rms_cuda");
        let plan_at = |rows: usize| lower(&g, 0, &[(Seqs, 6), (Rows, rows as u64)], &dev).unwrap();
        // Open at the widest batch so every buffer fits.
        let mut runner = open(plan_at(long.len()), &settings).unwrap();
        if let Some(w) = &static_w {
            runner.load(0, w.view()).unwrap();
        }
        let mut store = Store::default();
        let tol = if c.5 { 1e-3 } else { 1e-4 };
        for (si, &batch) in steps.iter().enumerate() {
            // Dilated or odd-tap multi-row batches lower to conv_rows_cuda.
            if batch.len() > 1 && (c.1 != 4 || c.2 != 1) {
                continue;
            }
            let plan = plan_at(batch.len());
            if c.3 > 0 && c.1 == 4 && c.2 == 1 {
                let fused = |p: &tessera_lower::Plan| {
                    p.steps.iter().any(|s| s.rule == "conv_silu_rms_cuda")
                };
                assert!(fused(&plan), "w={} rms={} batch={batch:?}", c.0, c.3);
                // At `walk_rows` rows the walk declines the site.
                if batch.len() > 1 {
                    let walk = common::with_knobs(
                        &dev,
                        &[&format!("conv_silu_rms_cuda:walk_rows={}", batch.len())],
                    );
                    let walked = lower(&g, 0, &[(Seqs, 6), (Rows, batch.len() as u64)], &walk);
                    assert!(walked.map_or(true, |p| !fused(&p)));
                }
            }
            runner.replan(&plan).unwrap();
            let inp = make_inputs(batch, &c, &mut rng);
            let expected = run_kept(&g, static_w.as_slice(), &mut store, 0, &inp).unwrap();
            let actual = run1(runner.as_mut(), &inp);
            let diff = max_abs_diff(actual.floats().unwrap(), expected[0].floats().unwrap());
            assert!(
                diff < tol,
                "w={} rms={} bf16={} step={si} diff={diff:e}",
                c.0,
                c.3,
                c.5
            );
        }
    }
}

#[test]
fn fused_peek_commit() {
    let Some(settings) = cuda_run() else {
        return;
    };
    let c = Case(256, 4, 1, 128, Some(128f32.sqrt().recip()), false);
    let g = build_graph(&c);
    let dev = Device::guess(&settings);
    // Peek `rows` rows from position 3, commit `keep`.
    for (rows, keep) in [(1usize, 1u32), (3, 2)] {
        let mut rng = Noise(0x9EED_4242 + rows as u64);
        let mut store = Store::default();
        let store_plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
        let peek_plan = lower(&g, 0, &[(Seqs, 6), (Rows, rows as u64), (PEEK, 1)], &dev).unwrap();
        let mut runner: Box<dyn Run> = open(store_plan.clone(), &settings).unwrap();

        // Advance 3 normal decode steps.
        for pos in 0..3u32 {
            let inp = make_inputs(&[(0, pos)], &c, &mut rng);
            let want = run_kept(&g, &[], &mut store, 0, &inp).unwrap();
            let got = run1(runner.as_mut(), &inp);
            assert!(max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()) < 1e-4);
        }

        // Commit zero rows, then peek again and commit `keep`.
        runner.replan(&peek_plan).unwrap();
        let at: Vec<(u32, u32)> = (0..rows as u32).map(|i| (0, 3 + i)).collect();
        let mut accept_inp = Vec::new();
        for commit in [0, keep] {
            accept_inp = make_inputs(&at, &c, &mut rng);
            let av: Vec<_> = accept_inp.iter().map(Tensor::view).collect();
            runner.feed(&av).unwrap();
            let fwd = runner.plan().forward();
            runner.submit(fwd).unwrap();
            let cmt = runner.plan().commit();
            runner.bind(COMMIT, commit);
            runner.submit(cmt).unwrap();
        }
        let (n, wd) = (keep as usize, c.0 as usize);
        let x = accept_inp[0].floats().unwrap()[..n * wd].to_vec();
        let kept = vec![
            Tensor::f32(vec![n, wd], x),
            accept_inp[1].clone(),
            Tensor::u32(vec![n], at[..n].iter().map(|&(s, _)| s).collect()),
            Tensor::u32(vec![n], at[..n].iter().map(|&(_, p)| p).collect()),
        ];
        let _ = run_kept(&g, &[], &mut store, 0, &kept).unwrap();

        // Decode the next position and compare against the accepted rows.
        runner.replan(&store_plan).unwrap();
        let next_inp = make_inputs(&[(0, 3 + keep)], &c, &mut rng);
        let want_next = run_kept(&g, &[], &mut store, 0, &next_inp).unwrap();
        let got_next = run1(runner.as_mut(), &next_inp);
        let diff = max_abs_diff(got_next.floats().unwrap(), want_next[0].floats().unwrap());
        assert!(diff < 1e-4, "rows={rows} post-commit diff={diff:e}");
    }
}

#[test]
fn row1_large_scale_finite() {
    let Some(s) = cuda_run() else {
        return;
    };
    let c = Case(256, 4, 1, 128, Some(3e38), false);
    let g = build_graph(&c);
    let dev = Device::guess(&s);
    let plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].kernel.name(), "conv_silu_rms_cuda");

    // Keep large scale finite without inv * scale overflow.
    let (w, t) = (c.0 as usize, c.1 as usize);
    let mut w_vals = vec![0.0f32; w * t];
    for ch in 0..w {
        w_vals[ch * t + (t - 1)] = 1.0;
    }
    let inp = vec![
        Tensor::f32(vec![1, w], vec![1.0; w]),
        Tensor::f32(vec![w, t], w_vals),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
    ];

    let mut store = Store::default();
    let want = run_kept(&g, &[], &mut store, 0, &inp).unwrap();
    let mut runner = open(plan, &s).unwrap();
    let got = run1(runner.as_mut(), &inp);
    let (g_vals, w_ref) = (got.floats().unwrap(), want[0].floats().unwrap());
    assert!(
        g_vals.iter().all(|v| v.is_finite()),
        "got {:?}",
        &g_vals[..4]
    );
    let max_rel = g_vals
        .iter()
        .zip(w_ref.iter())
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(
        max_rel < 1e-5,
        "max_rel={max_rel:e} got={} want={}",
        g_vals[0],
        w_ref[0]
    );
}

fn build_tri_graph(wq: u64, wk: u64, wv: u64, rms: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Seqs, 6), Dim::bounded(Rows, 16)]);
    let r: DimExpr = Rows.into();
    let p = |role, sh, dt| Port {
        role,
        ty: TensorType::new(sh, dt),
    };
    let ins = m.entry_many(
        EntryKind::Step,
        &[
            p(Role::Tokens, vec![r.clone(), wq.into()], DType::F32),
            p(Role::Tokens, vec![r.clone(), wk.into()], DType::F32),
            p(Role::Tokens, vec![r.clone(), wv.into()], DType::F32),
            p(Role::Slots, vec![r.clone()], DType::U32),
            p(Role::Positions, vec![r.clone()], DType::U32),
        ],
    );
    let mk_w = |nm: &str, w: u64| {
        m.weight(
            &[PathSeg::Field(nm.into())],
            TensorType::new(vec![w.into(), 4u64.into()], DType::F32),
        )
    };
    let mk_k = |w: u64| {
        m.kept(TensorType::new(
            vec![Seqs.into(), 3u64.into(), w.into()],
            DType::F32,
        ))
    };
    let (cwq, cwk, cwv) = (mk_w("cq", wq), mk_w("ck", wk), mk_w("cv", wv));
    let (kq, kk, kv) = (mk_k(wq), mk_k(wk), mk_k(wv));
    let ids = [&ins[3], &ins[4]];
    let q = ins[0]
        .conv_rows_dynamic(&cwq, 1, &kq, ids)
        .act(Act::Silu)
        .reshape(vec![r.clone(), (wq / rms).into(), rms.into()])
        .rms(1e-6 / rms as f32);
    let k = ins[1]
        .conv_rows_dynamic(&cwk, 1, &kk, ids)
        .act(Act::Silu)
        .reshape(vec![r.clone(), (wk / rms).into(), rms.into()])
        .rms(1e-6 / rms as f32)
        .scale((rms as f32).sqrt().recip());
    let v = ins[2]
        .conv_rows_dynamic(&cwv, 1, &kv, ids)
        .act(Act::Silu)
        .reshape(vec![r, (wv / rms).into(), rms.into()]);
    let (oq, ok, ov) = (q.add(&q), k.add(&k), v.add(&v));
    m.finish([
        (Role::Logits, &oq),
        (Role::Logits, &ok),
        (Role::Logits, &ov),
    ])
}

#[test]
fn tri_selection() {
    let plat = Platform {
        units: 170,
        ..common::test_platform("cuda", "sm_120", 96 * 1024)
    };
    let cases = [
        (false, 1, "cf_row1_tri_f32"),
        (true, 1, "cf_row1_tri_bf16"),
        (false, 4, "cf_rows_tri_f32"),
        (true, 4, "cf_rows_tri_bf16"),
    ];
    for (bf16_w, rows, want) in cases {
        let g = build_tri_graph(2048, 2048, 4096, 128);
        let mut dev = Device::default().on(plat.clone());
        if bf16_w {
            dev = dev.pinned(Pins::all(BF16_FORM));
        }
        let plan = lower(&g, 0, &[(Seqs, 2), (Rows, rows)], &dev).unwrap();
        let entry = plan.steps.iter().find_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.rule == "conv_silu_rms_cuda" => Some(entry),
            _ => None,
        });
        assert_eq!(entry, Some(want), "bf16_w={bf16_w} rows={rows}");
    }
}

#[test]
fn tri_parity() {
    let Some(s) = cuda_run() else {
        return;
    };
    let mut rng = Noise(0xC047_3333);
    for bf16_w in [false, true] {
        let (wq, wk, wv, rms) = (512usize, 512usize, 1024usize, 128usize);
        let g = build_tri_graph(wq as u64, wk as u64, wv as u64, rms as u64);
        let mut dev = Device::guess(&s);
        if bf16_w {
            dev = dev.pinned(Pins::all(BF16_FORM));
        }
        let plan_at = |rows: usize| {
            let plan = lower(&g, 0, &[(Seqs, 2), (Rows, rows as u64)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|st| st.kernel.name().contains("conv_silu_tri_cuda"))
            );
            plan
        };
        let mut runner = open(plan_at(4), &s).unwrap();
        let mut ref_w = Vec::new();
        for (idx, w) in [wq, wk, wv].into_iter().enumerate() {
            let vals: Vec<f32> = (0..w * 4).map(|_| rng.draw() * 0.5).collect();
            let (form, packed, ref_v) = if bf16_w {
                let p = BF16_FORM.pack(&vals);
                let u = BF16_FORM.unpack_all(&p);
                (BF16_FORM, p, u)
            } else {
                let b: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                (tessera_lower::form::F32_FORM, b, vals)
            };
            ref_w.push(Tensor::f32(vec![w, 4], ref_v));
            let wt = tessera_lower::Weight::Packed(form, packed);
            runner.load_weight(idx as u32, &wt).unwrap();
        }
        let mut store = Store::default();
        let batches: &[&[(u32, u32)]] = &[
            &[(0, 0)],
            &[(0, 1)],
            &[(0, 2)],
            &[(1, 0)],
            &[(0, 3)],
            &[(1, 1)],
            &[(0, 4), (1, 2)],
            &[(1, 3), (1, 4), (0, 5), (0, 6)],
            &[(0, 7), (0, 7), (1, 0)],
        ];
        for &batch in batches {
            runner.replan(&plan_at(batch.len())).unwrap();
            let n = batch.len();
            let mk_x = |w: usize, r: &mut Noise| {
                Tensor::f32(vec![n, w], (0..n * w).map(|_| r.draw()).collect())
            };
            let inp = vec![
                mk_x(wq, &mut rng),
                mk_x(wk, &mut rng),
                mk_x(wv, &mut rng),
                Tensor::u32(vec![n], batch.iter().map(|&(s, _)| s).collect()),
                Tensor::u32(vec![n], batch.iter().map(|&(_, p)| p).collect()),
            ];
            let want = run_kept(&g, &ref_w, &mut store, 0, &inp).unwrap();
            let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
            let got = runner.run(&vs).unwrap();
            for (oi, (gt, wt)) in got.iter().zip(want.iter()).enumerate() {
                let diff = max_abs_diff(gt.floats().unwrap(), wt.floats().unwrap());
                assert!(diff < 1e-4, "tri bf16_w={bf16_w} oi={oi}: diff={diff:e}");
            }
        }
    }
}

#[test]
fn row1_knobs() {
    let cu_src = include_str!("../src/conv/conv_fused.cu");
    assert_eq!(
        tessera_registry::module::bare_bounds(cu_src, Backend::Cuda),
        0
    );
    assert!(tessera_lower::knob_faults().is_empty());
    let (dev, rule) = (synthetic_cuda_device(), "conv_silu_rms_cuda");
    let bad = [
        "conv_silu_rms_cuda:min_blocks=0",
        "conv_silu_rms_cuda:min_blocks=17",
        "conv_silu_rms_cuda:tri=2",
    ];
    common::assert_bad_knobs(&dev, &bad);
    let kt = |g, sizes, name| common::KnobTarget::new(g, sizes, &dev, Backend::Cuda, rule, name);

    // Single conv and its PEEK commit twin honor min_blocks.
    let g1 = build_graph(&Case(2048, 4, 1, 128, None, true));
    let sz1 = [(Seqs, 6), (Rows, 1)];
    let mb4 = ["conv_silu_rms_cuda:min_blocks=4"];
    kt(&g1, &sz1, None).check_prefix(&mb4, "#define CF_MIN_BLOCKS 4\n", true);
    let sz_pk = [(Seqs, 6), (Rows, 1), (PEEK, 1)];
    let p0 = lower(&g1, 0, &sz_pk, &dev).unwrap();
    let p1 = lower(&g1, 0, &sz_pk, &common::with_knobs(&dev, &mb4)).unwrap();
    let (c0, c1) = (&p0.steps[p0.commit().start], &p1.steps[p1.commit().start]);
    let fsrc = |s: &tessera_lower::Step| common::fixed_src(s.kernel.source(), Backend::Cuda);
    assert_eq!(&*c1.kernel.entry(), "cf_row1_commit");
    assert!(!fsrc(c0).starts_with("#define CF_MIN_BLOCKS"));
    assert!(fsrc(c1).starts_with("#define CF_MIN_BLOCKS 4\n"));
    assert_ne!(c0.kernel.load_key(), c1.kernel.load_key());

    // Tri conv honors min_blocks and tri=0 disables tri fusion.
    let g_tri = build_tri_graph(2048, 2048, 4096, 128);
    let sz_tri = [(Seqs, 2), (Rows, 1)];
    let tri_nm = Some("conv_silu_tri_cuda_bf16");
    let mb6 = ["conv_silu_rms_cuda:min_blocks=6"];
    kt(&g_tri, &sz_tri, tri_nm).check_prefix(&mb6, "#define CF_MIN_BLOCKS 6\n", true);
    let d_nt = common::with_knobs(&dev, &["conv_silu_rms_cuda:tri=0"]);
    let p_nt = lower(&g_tri, 0, &sz_tri, &d_nt).unwrap();
    assert!(
        p_nt.steps
            .iter()
            .all(|s| !s.kernel.name().starts_with("conv_silu_tri_cuda"))
    );
    assert_eq!(p_nt.steps.iter().filter(|s| s.rule == rule).count(), 3);

    // Plan Rows=4 drives rows= and chip= scoping.
    let g_f1 = build_graph_rows(&Case(2048, 4, 1, 128, None, true), Some(1));
    let sz_fix = [(Seqs, 6), (Rows, 4)];
    kt(&g_f1, &sz_fix, None).check_scoped(
        "conv_silu_rms_cuda:min_blocks=3",
        "#define CF_MIN_BLOCKS 3\n",
        &[
            ("rows=4..4,chip=sm_121", true),
            ("rows=1..1,chip=sm_121", false),
            ("rows=4..4,chip=sm_89", false),
        ],
    );
    let g_f2 = build_graph_rows(&Case(2048, 4, 1, 128, None, true), Some(2));
    for (tail, want) in [
        ("rows=4..4,chip=sm_121", false),
        ("rows=2..2,chip=sm_121", true),
        ("rows=4..4,chip=sm_89", true),
    ] {
        let d = common::with_knobs(&dev, &[&format!("{rule}:walk_rows=2,{tail}")]);
        let fused =
            lower(&g_f2, 0, &sz_fix, &d).is_ok_and(|p| p.steps.iter().any(|s| s.rule == rule));
        assert_eq!(fused, want, "{tail}");
    }
}
