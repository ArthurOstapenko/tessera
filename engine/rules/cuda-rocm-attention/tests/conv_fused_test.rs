//! Fused CUDA decode conv SiLU and per-head RMS tests.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{COMMIT, Device, Limits, PEEK, Pins, Platform, Shape, Source, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

struct Case {
    width: u64,
    taps: u64,
    dil: u32,
    rms: u64,
    scale: Option<f32>,
    bf16_w: bool,
}

impl Case {
    fn new(width: u64, taps: u64, dil: u32, rms: u64, scale: Option<f32>, bf16_w: bool) -> Self {
        Self {
            width,
            taps,
            dil,
            rms,
            scale,
            bf16_w,
        }
    }
}

fn build_graph(c: &Case) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 6),
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, c.width),
    ]);
    let rows_dim: DimExpr = Rows.into();
    let hidden_dim: DimExpr = Hidden.into();
    let tap_shape = vec![hidden_dim.clone(), c.taps.into()];
    let row_port = Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![rows_dim.clone(), hidden_dim.clone()], DType::F32),
    };
    let slot_port = Port {
        role: Role::Slots,
        ty: TensorType::new(vec![rows_dim.clone()], DType::U32),
    };
    let pos_port = Port {
        role: Role::Positions,
        ty: TensorType::new(vec![rows_dim.clone()], DType::U32),
    };

    let (x, w, slots, positions) = if c.bf16_w {
        let w = m.weight(
            &[PathSeg::Field("conv_w".into())],
            TensorType::new(tap_shape, DType::F32),
        );
        let [x, s, p] = m.entry(EntryKind::Step, [row_port, slot_port, pos_port]);
        (x, w, s, p)
    } else {
        let w_port = Port {
            role: Role::Tokens,
            ty: TensorType::new(tap_shape, DType::F32),
        };
        let [x, w, s, p] = m.entry(EntryKind::Step, [row_port, w_port, slot_port, pos_port]);
        (x, w, s, p)
    };

    let hist = (c.taps - 1) * u64::from(c.dil);
    let kept = m.kept(TensorType::new(
        vec![Seqs.into(), hist.into(), hidden_dim],
        DType::F32,
    ));
    let activated = x
        .conv_rows_dynamic(&w, c.dil, &kept, [&slots, &positions])
        .act(Act::Silu);
    let final_out = if let Some(heads) = c.width.checked_div(c.rms) {
        let normed = activated
            .reshape(vec![rows_dim, heads.into(), c.rms.into()])
            .rms(1e-6 / c.rms as f32);
        match c.scale {
            Some(s) => normed.scale(s),
            None => normed,
        }
    } else {
        activated
    };
    m.finish([(Role::Logits, &final_out)])
}

fn make_inputs(at: &[(u32, u32)], c: &Case, rng: &mut Noise) -> Vec<Tensor> {
    let n = at.len();
    let x = Tensor::f32(
        vec![n, c.width as usize],
        (0..n * c.width as usize).map(|_| rng.draw()).collect(),
    );
    let slots = Tensor::u32(vec![n], at.iter().map(|&(s, _)| s).collect());
    let pos = Tensor::u32(vec![n], at.iter().map(|&(_, p)| p).collect());
    if c.bf16_w {
        vec![x, slots, pos]
    } else {
        let w = Tensor::f32(
            vec![c.width as usize, c.taps as usize],
            (0..(c.width * c.taps) as usize)
                .map(|_| rng.draw())
                .collect(),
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

fn synthetic_cuda_device() -> Device {
    let mut plat = Platform::assumed(Limits::assumed());
    plat.backend = "cuda".into();
    plat.arch = "sm_121".into();
    plat.units = 48;
    plat.bandwidth = 273e9;
    Device::guess(&host()).on(plat).pinned(Pins::all(BF16_FORM))
}

#[test]
fn row1_lowering_and_guards() {
    let dev = synthetic_cuda_device();
    let sc = Some(128f32.sqrt().recip());

    let qwen_cases = [
        (
            Case::new(2048, 4, 1, 128, None, true),
            "cf_row1_rms_bf16",
            16usize,
        ),
        (Case::new(2048, 4, 1, 128, sc, true), "cf_row1_rms_bf16", 16),
        (
            Case::new(6144, 4, 1, 0, None, true),
            "cf_row1_silu_bf16",
            48,
        ),
        (
            Case::new(10240, 4, 3, 0, None, true),
            "cf_row1_silu_bf16",
            80,
        ),
        (
            Case::new(2048, 4, 1, 0, None, false),
            "cf_row1_silu_f32",
            16,
        ),
    ];

    for (case, want_entry, want_across) in qwen_cases {
        let g = build_graph(&case);
        let plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1, "expected single fused step");
        let step = &plan.steps[0];
        assert_eq!(cuda_entry(step.kernel.source()), want_entry);
        let Shape::Grid { across, .. } = step.kernel.launches(step)[0].shape else {
            panic!("expected grid launch");
        };
        assert_eq!(across, want_across);

        // Peek plan exposes cf_row1_commit on commit twin with identical grid.
        let peek = lower(&g, 0, &[(Seqs, 6), (Rows, 1), (PEEK, 1)], &dev).unwrap();
        let cmt_range = peek.commit();
        assert_eq!(cmt_range.len(), 1, "expected single commit step");
        let cmt_step = &peek.steps[cmt_range.start];
        assert_eq!(cuda_entry(cmt_step.kernel.source()), "cf_row1_commit");
        let Shape::Grid {
            across: cmt_across, ..
        } = cmt_step.kernel.launches(cmt_step)[0].shape
        else {
            panic!("expected grid launch on commit");
        };
        assert_eq!(cmt_across, want_across);
    }

    // Multi-row batches run one CTA row per slot.
    let g_r = build_graph(&Case::new(2048, 4, 1, 128, sc, true));
    let plan2 = lower(&g_r, 0, &[(Seqs, 6), (Rows, 2)], &dev).unwrap();
    assert_eq!(plan2.steps.len(), 1);
    assert_eq!(
        cuda_entry(plan2.steps[0].kernel.source()),
        "cf_rows_rms_bf16"
    );
    let Shape::Grid { across, down, .. } = plan2.steps[0].kernel.launches(&plan2.steps[0])[0].shape
    else {
        panic!("expected grid launch");
    };
    assert_eq!((across, down), (16, 6));
    let peek2 = lower(&g_r, 0, &[(Seqs, 6), (Rows, 3), (PEEK, 1)], &dev).unwrap();
    let cmt2 = &peek2.steps[peek2.commit().start];
    assert_eq!(cuda_entry(cmt2.kernel.source()), "cf_rows_commit");

    // Dilated multi-row convs keep conv_rows_cuda.
    let g_dil = build_graph(&Case::new(2048, 4, 3, 0, None, true));
    let plan_dil = lower(&g_dil, 0, &[(Seqs, 6), (Rows, 2)], &dev).unwrap();
    assert_eq!(
        cuda_entry(plan_dil.steps[0].kernel.source()),
        "cc_rows32_bf16_s_io"
    );

    // BF16 activations at rows=1 still lower via conv_rows_cuda (_io).
    let bf16_act = dev
        .clone()
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM));
    let g_v = build_graph(&Case::new(2048, 4, 1, 0, None, true));
    let plan_bf16 = lower(&g_v, 0, &[(Seqs, 6), (Rows, 1)], &bf16_act).unwrap();
    assert_eq!(plan_bf16.steps.len(), 1);
    assert_eq!(
        cuda_entry(plan_bf16.steps[0].kernel.source()),
        "cc_rows32_bf16_s_io"
    );

    // Non-128-aligned width declines fused RMS cleanly.
    let g_bad = build_graph(&Case::new(192, 4, 1, 64, None, true));
    assert!(lower(&g_bad, 0, &[(Seqs, 6), (Rows, 1)], &dev).is_err());
}

#[test]
fn fused_live_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let sc = Some(128f32.sqrt().recip());
    let cases = [
        Case::new(256, 4, 1, 0, None, false),
        Case::new(256, 4, 1, 0, None, true),
        Case::new(256, 4, 3, 0, None, true),
        Case::new(256, 3, 2, 0, None, true),
        Case::new(256, 4, 1, 128, None, false),
        Case::new(256, 4, 1, 128, sc, true),
        Case::new(256, 4, 1, 64, sc, false),
        Case::new(260, 4, 1, 0, None, true),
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
        let dev = if c.bf16_w {
            base_dev.pinned(Pins::all(BF16_FORM))
        } else {
            base_dev
        };
        let mut rng = Noise(0xC04F_0001 ^ (c.width << 8) ^ (c.rms << 2) ^ u64::from(c.dil));
        let static_w = c.bf16_w.then(|| {
            let vals: Vec<f32> = (0..(c.width * c.taps) as usize)
                .map(|_| rng.draw())
                .collect();
            Tensor::f32(
                vec![c.width as usize, c.taps as usize],
                BF16_FORM.roundtrip(&vals),
            )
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
        let tol = if c.bf16_w { 1e-3 } else { 1e-4 };
        for (si, &batch) in steps.iter().enumerate() {
            // Dilated or odd-tap multi-row batches lower to conv_rows_cuda.
            if batch.len() > 1 && (c.taps != 4 || c.dil != 1) {
                continue;
            }
            let plan = plan_at(batch.len());
            if c.rms > 0 && c.taps == 4 && c.dil == 1 {
                let fused = |p: &tessera_lower::Plan| {
                    p.steps.iter().any(|s| s.rule == "conv_silu_rms_cuda")
                };
                assert!(fused(&plan), "w={} rms={} batch={batch:?}", c.width, c.rms);
                // At `walk_rows` rows the walk declines the site.
                if batch.len() > 1 {
                    let mut walk = dev.clone();
                    let knob = format!("conv_silu_rms_cuda:walk_rows={}", batch.len());
                    walk.knobs.parse(&knob).unwrap();
                    let rows = (Rows, batch.len() as u64);
                    let walked = lower(&g, 0, &[(Seqs, 6), rows], &walk);
                    assert!(walked.map_or(true, |p| !fused(&p)));
                }
            }
            runner.replan(&plan).unwrap();
            let inp = make_inputs(batch, &c, &mut rng);
            let expected = run_kept(&g, static_w.as_slice(), &mut store, 0, &inp).unwrap();
            let views: Vec<_> = inp.iter().map(Tensor::view).collect();
            let actual = runner.run(&views).unwrap().remove(0);
            let diff = max_abs_diff(actual.floats().unwrap(), expected[0].floats().unwrap());
            assert!(
                diff < tol,
                "w={} taps={} dil={} rms={} bf16={} step={si} diff={diff:e}",
                c.width,
                c.taps,
                c.dil,
                c.rms,
                c.bf16_w
            );
        }
    }
}

#[test]
fn fused_peek_commit() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let c = Case {
        width: 256,
        taps: 4,
        dil: 1,
        rms: 128,
        scale: Some(128f32.sqrt().recip()),
        bf16_w: false,
    };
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
            let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
            let got = runner.run(&vs).unwrap().remove(0);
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
        let (n, wd) = (keep as usize, c.width as usize);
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
        let nv: Vec<_> = next_inp.iter().map(Tensor::view).collect();
        let got_next = runner.run(&nv).unwrap().remove(0);
        let diff = max_abs_diff(got_next.floats().unwrap(), want_next[0].floats().unwrap());
        assert!(diff < 1e-4, "rows={rows} post-commit diff={diff:e}");
    }
}

#[test]
fn row1_large_scale_finite() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|r| r.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let c = Case::new(256, 4, 1, 128, Some(3e38), false);
    let g = build_graph(&c);
    let dev = Device::guess(&s);
    let plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].kernel.name(), "conv_silu_rms_cuda");

    // Keep large scale finite without inv * scale overflow.
    let mut w_vals = vec![0.0f32; (c.width * c.taps) as usize];
    for ch in 0..c.width as usize {
        w_vals[ch * c.taps as usize + (c.taps as usize - 1)] = 1.0;
    }
    let x_t = Tensor::f32(vec![1, c.width as usize], vec![1.0; c.width as usize]);
    let w_t = Tensor::f32(vec![c.width as usize, c.taps as usize], w_vals);
    let sl_t = Tensor::u32(vec![1], vec![0]);
    let ps_t = Tensor::u32(vec![1], vec![0]);
    let inp = vec![x_t, w_t, sl_t, ps_t];

    let mut store = Store::default();
    let want = run_kept(&g, &[], &mut store, 0, &inp).unwrap();
    let mut runner = open(plan, &s).unwrap();
    let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
    let got = runner.run(&vs).unwrap().remove(0);

    let g_vals = got.floats().unwrap();
    let w_ref = want[0].floats().unwrap();
    assert!(
        g_vals.iter().all(|v| v.is_finite()),
        "expected finite output for large scale, got {:?}",
        &g_vals[..4]
    );
    let max_rel = g_vals
        .iter()
        .zip(w_ref.iter())
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(
        max_rel < 1e-5,
        "large-scale row1 rms mismatch: max_rel={max_rel:e} got={} want={}",
        g_vals[0],
        w_ref[0]
    );
}

fn build_tri_graph(wq: u64, wk: u64, wv: u64, rms: u64, bf16_w: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Seqs, 6), Dim::bounded(Rows, 16)]);
    let rows_dim: DimExpr = Rows.into();
    let port = |role, ty| Port { role, ty };
    let ins = m.entry_many(
        EntryKind::Step,
        &[
            port(
                Role::Tokens,
                TensorType::new(vec![rows_dim.clone(), wq.into()], DType::F32),
            ),
            port(
                Role::Tokens,
                TensorType::new(vec![rows_dim.clone(), wk.into()], DType::F32),
            ),
            port(
                Role::Tokens,
                TensorType::new(vec![rows_dim.clone(), wv.into()], DType::F32),
            ),
            port(
                Role::Slots,
                TensorType::new(vec![rows_dim.clone()], DType::U32),
            ),
            port(
                Role::Positions,
                TensorType::new(vec![rows_dim.clone()], DType::U32),
            ),
        ],
    );
    let mk_w = |name: &str, w: u64| {
        let _ = bf16_w;
        m.weight(
            &[PathSeg::Field(name.into())],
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
    let q_m = ins[0].conv_rows_dynamic(&cwq, 1, &kq, ids).act(Act::Silu);
    let k_m = ins[1].conv_rows_dynamic(&cwk, 1, &kk, ids).act(Act::Silu);
    let v_m = ins[2].conv_rows_dynamic(&cwv, 1, &kv, ids).act(Act::Silu);
    let q = q_m
        .reshape(vec![rows_dim.clone(), (wq / rms).into(), rms.into()])
        .rms(1e-6 / rms as f32);
    let k = k_m
        .reshape(vec![rows_dim.clone(), (wk / rms).into(), rms.into()])
        .rms(1e-6 / rms as f32)
        .scale((rms as f32).sqrt().recip());
    let v = v_m.reshape(vec![rows_dim, (wv / rms).into(), rms.into()]);
    let oq = q.add(&q);
    let ok = k.add(&k);
    let ov = v.add(&v);
    m.finish([
        (Role::Logits, &oq),
        (Role::Logits, &ok),
        (Role::Logits, &ov),
    ])
}

#[test]
fn tri_selection() {
    let mut plat = Platform::assumed(Limits::assumed());
    plat.backend = "cuda".into();
    plat.arch = "sm_120".into();
    plat.units = 170;
    plat.bandwidth = 1792e9;
    let cases = [
        (false, 1, "cf_row1_tri_f32"),
        (true, 1, "cf_row1_tri_bf16"),
        (false, 4, "cf_rows_tri_f32"),
        (true, 4, "cf_rows_tri_bf16"),
    ];
    for (bf16_w, rows, want) in cases {
        let g = build_tri_graph(2048, 2048, 4096, 128, bf16_w);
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
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|r| r.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let mut rng = Noise(0xC047_3333);
    for bf16_w in [false, true] {
        let (wq, wk, wv, rms) = (512usize, 512usize, 1024usize, 128usize);
        let g = build_tri_graph(wq as u64, wk as u64, wv as u64, rms as u64, bf16_w);
        let mut dev = Device::guess(&s);
        if bf16_w {
            dev = dev.pinned(Pins::all(BF16_FORM));
        }
        let plan_at = |rows: usize| {
            let plan = lower(&g, 0, &[(Seqs, 2), (Rows, rows as u64)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|st| st.kernel.name().contains("conv_silu_tri_cuda")),
                "expected conv_silu_tri_cuda at rows={rows}"
            );
            plan
        };
        let mut runner = open(plan_at(4), &s).unwrap();
        let mut ref_w = Vec::new();
        for (idx, w) in [wq, wk, wv].into_iter().enumerate() {
            let vals: Vec<f32> = (0..w * 4).map(|_| rng.draw() * 0.5).collect();
            if bf16_w {
                let packed = BF16_FORM.pack(&vals);
                ref_w.push(Tensor::f32(vec![w, 4], BF16_FORM.unpack_all(&packed)));
                runner
                    .load_weight(
                        idx as u32,
                        &tessera_lower::Weight::Packed(BF16_FORM, packed),
                    )
                    .unwrap();
            } else {
                let t = Tensor::f32(vec![w, 4], vals.clone());
                ref_w.push(t);
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                runner
                    .load_weight(
                        idx as u32,
                        &tessera_lower::Weight::Packed(tessera_lower::form::F32_FORM, bytes),
                    )
                    .unwrap();
            }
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
                assert!(
                    diff < 1e-4,
                    "tri bf16_w={bf16_w} batch={batch:?} oi={oi}: diff={diff:e}"
                );
            }
        }
    }
}
