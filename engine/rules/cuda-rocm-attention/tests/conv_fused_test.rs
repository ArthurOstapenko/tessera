//! Fused CUDA decode conv SiLU and per-head RMS tests.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;

mod common;
use common::as_f32;

use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{COMMIT, Device, PEEK, Pins, Platform, Shape, Source, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

struct Case(u64, u64, u32, u64, Option<f32>, bool);

fn port(role: Role, sh: Vec<DimExpr>, dt: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(sh, dt),
    }
}

fn io_pins(w_bf16: bool, io_bf16: bool, out_bf16: bool) -> Pins {
    let p = if w_bf16 {
        Pins::all(BF16_FORM)
    } else {
        Pins::default()
    };
    let p = if io_bf16 { p.activations(BF16_FORM) } else { p };
    if out_bf16 { p.outputs(BF16_FORM) } else { p }
}

fn build_graph_io(c: &Case, fixed_rows: Option<u64>, scale_in: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 6),
        Dim::bounded(Rows, 64),
        Dim::fixed(Hidden, c.0),
    ]);
    let (r, h): (DimExpr, DimExpr) = (fixed_rows.map_or(Rows.into(), Into::into), Hidden.into());
    let tap_sh = vec![h.clone(), c.1.into()];
    let (row_p, slot_p, pos_p) = (
        port(Role::Tokens, vec![r.clone(), h.clone()], DType::F32),
        port(Role::Slots, vec![r.clone()], DType::U32),
        port(Role::Positions, vec![r.clone()], DType::U32),
    );
    let (x, w, slots, positions) = if c.5 {
        let w = m.weight(
            &[PathSeg::Field("conv_w".into())],
            TensorType::new(tap_sh, DType::F32),
        );
        let [x, s, p] = m.entry(EntryKind::Step, [row_p, slot_p, pos_p]);
        (x, w, s, p)
    } else {
        let wp = port(Role::Tokens, tap_sh, DType::F32);
        let [x, w, s, p] = m.entry(EntryKind::Step, [row_p, wp, slot_p, pos_p]);
        (x, w, s, p)
    };
    let x = if scale_in { x.scale(1.0) } else { x };
    let kept = m.kept(TensorType::new(
        vec![Seqs.into(), ((c.1 - 1) * u64::from(c.2)).into(), h],
        DType::F32,
    ));
    let act = x
        .conv_rows_dynamic(&w, c.2, &kept, [&slots, &positions])
        .act(Act::Silu);
    let out = match c.0.checked_div(c.3) {
        Some(heads) => {
            let n = act
                .reshape(vec![r, heads.into(), c.3.into()])
                .rms(1e-6 / c.3 as f32);
            c.4.map_or(n.clone(), |s| n.scale(s))
        }
        None => act,
    };
    m.finish([(Role::Logits, &out)])
}

fn make_inputs(at: &[(u32, u32)], c: &Case, rng: &mut Noise) -> Vec<Tensor> {
    let (n, w) = (at.len(), c.0 as usize);
    let x = Tensor::f32(vec![n, w], (0..n * w).map(|_| rng.draw()).collect());
    let slots = Tensor::u32(vec![n], at.iter().map(|&(s, _)| s).collect());
    let pos = Tensor::u32(vec![n], at.iter().map(|&(_, p)| p).collect());
    if c.5 {
        vec![x, slots, pos]
    } else {
        let t = c.1 as usize;
        let wt = Tensor::f32(vec![w, t], (0..w * t).map(|_| rng.draw()).collect());
        vec![x, wt, slots, pos]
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

fn conv_step(p: &tessera_lower::Plan) -> &tessera_lower::Step {
    common::find_step(p, "conv_silu_rms_cuda", None)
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
    let cases = [
        (Case(2048, 4, 1, 128, None, true), "cf_row1_rms_bf16", 16),
        (Case(2048, 4, 1, 128, sc, true), "cf_row1_rms_bf16", 16),
        (Case(6144, 4, 1, 0, None, true), "cf_row1_silu_bf16", 48),
        (Case(10240, 4, 3, 0, None, true), "cf_row1_silu_bf16", 80),
        (Case(2048, 4, 1, 0, None, false), "cf_row1_silu_f32", 16),
    ];
    for (case, want, across) in &cases {
        let g = build_graph_io(case, None, false);
        let plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(cuda_entry(plan.steps[0].kernel.source()), *want);
        assert_eq!(grid_xy(&plan.steps[0]).0, *across);
        let pk = lower(&g, 0, &[(Seqs, 6), (Rows, 1), (PEEK, 1)], &dev).unwrap();
        assert_eq!(pk.commit().len(), 1);
        let cs = &pk.steps[pk.commit().start];
        assert_eq!(cuda_entry(cs.kernel.source()), "cf_row1_commit");
        assert_eq!(grid_xy(cs).0, *across);
    }

    // Multi-row batches run one CTA row per slot.
    let e0 = |p: &tessera_lower::Plan| cuda_entry(p.steps[0].kernel.source());
    let g_r = build_graph_io(&Case(2048, 4, 1, 128, sc, true), None, false);
    let p2 = lower(&g_r, 0, &[(Seqs, 6), (Rows, 2)], &dev).unwrap();
    assert_eq!(
        (p2.steps.len(), e0(&p2), grid_xy(&p2.steps[0])),
        (1, "cf_rows_rms_bf16", (16, 6))
    );
    let pk2 = lower(&g_r, 0, &[(Seqs, 6), (Rows, 3), (PEEK, 1)], &dev).unwrap();
    assert_eq!(
        cuda_entry(pk2.steps[pk2.commit().start].kernel.source()),
        "cf_rows_commit"
    );

    // Dilated multi-row and mixed F32/BF16 keep conv_rows_cuda.
    let g_dil = build_graph_io(&Case(2048, 4, 3, 0, None, true), None, false);
    assert_eq!(
        e0(&lower(&g_dil, 0, &[(Seqs, 6), (Rows, 2)], &dev).unwrap()),
        "cc_rows32_bf16_s_io"
    );
    let bf16_act = dev.clone().pinned(io_pins(true, true, false));
    let g_v = build_graph_io(&Case(2048, 4, 1, 0, None, true), None, false);
    assert_eq!(
        e0(&lower(&g_v, 0, &[(Seqs, 6), (Rows, 1)], &bf16_act).unwrap()),
        "cc_rows32_bf16_s_io"
    );

    // Uniform BF16 activations lower to _io fused and commit entries.
    let d_bf = dev.clone().pinned(io_pins(true, true, true));
    let d_f32 = dev.clone().pinned(io_pins(false, true, true));
    let d_fav = d_bf.clone().favoring("conv_silu_rms_cuda");
    let g_r_bf = build_graph_io(&Case(2048, 4, 1, 128, sc, true), None, true);
    let g_rf_bf = build_graph_io(&Case(2048, 4, 1, 128, sc, false), None, true);
    let g_v_bf = build_graph_io(&Case(2048, 4, 1, 0, None, true), None, true);
    let gs = [(&g_r_bf, &d_bf), (&g_rf_bf, &d_f32), (&g_v_bf, &d_fav)];
    for (gi, rows, want, cmt) in [
        (0, 1u64, "cf_row1_rms_bf16_io", "cf_row1_commit_io"),
        (1, 1, "cf_row1_rms_f32_io", "cf_row1_commit_io"),
        (0, 4, "cf_rows_rms_bf16_io", "cf_rows_commit_io"),
        (0, 8, "cf_rows_rms_bf16_io", "cf_rows_commit_io"),
        (2, 1, "cf_row1_silu_bf16_io", "cf_row1_commit_io"),
        (2, 4, "cf_rows_silu_bf16_io", "cf_rows_commit_io"),
    ] {
        let (g, d) = gs[gi];
        let p = lower(g, 0, &[(Seqs, 6), (Rows, rows)], d).unwrap();
        assert_eq!(cuda_entry(conv_step(&p).kernel.source()), want);
        let pk = lower(g, 0, &[(Seqs, 6), (Rows, rows), (PEEK, 1)], d).unwrap();
        assert_eq!(cuda_entry(pk.steps[pk.commit().start].kernel.source()), cmt);
    }
    let p_f32 = lower(&g_r, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
    let p_bf = lower(&g_r_bf, 0, &[(Seqs, 6), (Rows, 1)], &d_bf).unwrap();
    let (s_f32, s_bf) = (&p_f32.steps[0].kernel, &conv_step(&p_bf).kernel);
    assert_ne!(s_f32.load_key(), s_bf.load_key());
    assert!(s_bf.load(0).unwrap().written < s_f32.load(0).unwrap().written);

    // Non-128-aligned width declines fused RMS cleanly.
    let g_bad = build_graph_io(&Case(192, 4, 1, 64, None, true), None, false);
    assert!(lower(&g_bad, 0, &[(Seqs, 6), (Rows, 1)], &dev).is_err());
}

#[test]
fn fused_live_parity() {
    let Some(settings) = common::live(Backend::Cuda) else {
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
    let singles = [
        (0, 0),
        (0, 1),
        (2, 0),
        (0, 2),
        (0, 3),
        (0, 4),
        (2, 1),
        (5, 0),
        (0, 5),
        (0, 0),
    ];
    let multi: &[&[(u32, u32)]] = &[
        &[(0, 1), (2, 2)],
        &[(2, 3), (0, 2), (0, 3), (0, 4)],
        &[(5, 1), (5, 2), (5, 2), (1, 0)],
        &[(1, 1), (0, 0), (0, 1), (1, 2), (5, 3)],
    ];
    let long: Vec<(u32, u32)> = (0..40).map(|p| (3, p)).chain([(0, 2)]).collect();
    let mut steps: Vec<&[(u32, u32)]> = singles.chunks(1).collect();
    steps.extend(multi.iter().copied().chain([&long[..]]));

    for io_bf16 in [false, true] {
        for c in &cases {
            let g = build_graph_io(c, None, io_bf16);
            let dev = Device::guess(&settings)
                .pinned(io_pins(c.5, io_bf16, io_bf16))
                .favoring("conv_silu_rms_cuda");
            let mut rng = Noise(0xC04F_0001 ^ (c.0 << 8) ^ (c.3 << 2) ^ u64::from(c.2));
            let static_w = c.5.then(|| {
                let vals: Vec<f32> = (0..(c.0 * c.1) as usize).map(|_| rng.draw()).collect();
                Tensor::f32(vec![c.0 as usize, c.1 as usize], BF16_FORM.roundtrip(&vals))
            });
            let plan_at = |r: usize| lower(&g, 0, &[(Seqs, 6), (Rows, r as u64)], &dev).unwrap();
            let mut runner = open(plan_at(long.len()), &settings).unwrap();
            if let Some(w) = &static_w {
                runner.load(0, w.view()).unwrap();
            }
            let (mut store, tol) = (
                Store::default(),
                if io_bf16 {
                    3e-2
                } else if c.5 {
                    1e-3
                } else {
                    1e-4
                },
            );
            for (si, &batch) in steps.iter().enumerate() {
                if batch.len() > 1 && (c.1 != 4 || c.2 != 1) {
                    continue;
                }
                let plan = plan_at(batch.len());
                if c.3 > 0 && c.1 == 4 && c.2 == 1 {
                    let fused = |p: &tessera_lower::Plan| {
                        p.steps.iter().any(|s| s.rule == "conv_silu_rms_cuda")
                    };
                    assert!(fused(&plan), "w={} rms={} io={io_bf16}", c.0, c.3);
                    if !io_bf16 && batch.len() > 1 {
                        let k = format!("conv_silu_rms_cuda:walk_rows={}", batch.len());
                        let walk = common::with_knobs(&dev, &[&k]);
                        let w = lower(&g, 0, &[(Seqs, 6), (Rows, batch.len() as u64)], &walk);
                        assert!(w.map_or(true, |p| !fused(&p)));
                    }
                }
                runner.replan(&plan).unwrap();
                let inp = make_inputs(batch, c, &mut rng);
                let want = run_kept(&g, static_w.as_slice(), &mut store, 0, &inp).unwrap();
                let diff = max_abs_diff(
                    &as_f32(&common::run_step(runner.as_mut(), &inp)),
                    want[0].floats().unwrap(),
                );
                assert!(
                    diff < tol,
                    "w={} rms={} io={io_bf16} s={si} d={diff:e}",
                    c.0,
                    c.3
                );
            }
        }
    }
}

#[test]
fn fused_peek_commit() {
    let Some(settings) = common::live(Backend::Cuda) else {
        return;
    };
    let c = Case(256, 4, 1, 128, Some(128f32.sqrt().recip()), false);
    for io_bf16 in [false, true] {
        let g = build_graph_io(&c, None, io_bf16);
        let dev = Device::guess(&settings).pinned(io_pins(false, io_bf16, io_bf16));
        let tol = if io_bf16 { 3e-2 } else { 1e-4 };
        for (rows, keep) in [(1usize, 1u32), (3, 2)] {
            let mut rng = Noise(0x9EED_4242 + rows as u64);
            let mut store = Store::default();
            let sp = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &dev).unwrap();
            let pp = lower(&g, 0, &[(Seqs, 6), (Rows, rows as u64), (PEEK, 1)], &dev).unwrap();
            let mut runner: Box<dyn Run> = open(sp.clone(), &settings).unwrap();
            for pos in 0..3u32 {
                let inp = make_inputs(&[(0, pos)], &c, &mut rng);
                let want = run_kept(&g, &[], &mut store, 0, &inp).unwrap();
                let got = common::run_step(runner.as_mut(), &inp);
                assert!(max_abs_diff(&as_f32(&got), want[0].floats().unwrap()) < tol);
            }
            runner.replan(&pp).unwrap();
            let at: Vec<(u32, u32)> = (0..rows as u32).map(|i| (0, 3 + i)).collect();
            let mut acc = Vec::new();
            for commit in [0, keep] {
                acc = make_inputs(&at, &c, &mut rng);
                let av: Vec<_> = acc.iter().map(Tensor::view).collect();
                runner.feed(&av).unwrap();
                let (fwd, cmt) = (runner.plan().forward(), runner.plan().commit());
                runner.submit(fwd).unwrap();
                runner.bind(COMMIT, commit);
                runner.submit(cmt).unwrap();
            }
            let (n, wd) = (keep as usize, c.0 as usize);
            let kept = vec![
                Tensor::f32(vec![n, wd], acc[0].floats().unwrap()[..n * wd].to_vec()),
                acc[1].clone(),
                Tensor::u32(vec![n], at[..n].iter().map(|&(s, _)| s).collect()),
                Tensor::u32(vec![n], at[..n].iter().map(|&(_, p)| p).collect()),
            ];
            let _ = run_kept(&g, &[], &mut store, 0, &kept).unwrap();
            runner.replan(&sp).unwrap();
            let nxt = make_inputs(&[(0, 3 + keep)], &c, &mut rng);
            let want = run_kept(&g, &[], &mut store, 0, &nxt).unwrap();
            let diff = max_abs_diff(
                &as_f32(&common::run_step(runner.as_mut(), &nxt)),
                want[0].floats().unwrap(),
            );
            assert!(diff < tol, "io={io_bf16} rows={rows} diff={diff:e}");
        }
    }
}

#[test]
fn row1_large_scale_finite() {
    let Some(s) = common::live(Backend::Cuda) else {
        return;
    };
    let c = Case(256, 4, 1, 128, Some(3e38), false);
    let g = build_graph_io(&c, None, false);
    let plan = lower(&g, 0, &[(Seqs, 6), (Rows, 1)], &Device::guess(&s)).unwrap();
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].kernel.name(), "conv_silu_rms_cuda");
    let (w, t) = (c.0 as usize, c.1 as usize);
    let mut w_vals = vec![0.0f32; w * t];
    (0..w).for_each(|ch| w_vals[ch * t + t - 1] = 1.0);
    let inp = vec![
        Tensor::f32(vec![1, w], vec![1.0; w]),
        Tensor::f32(vec![w, t], w_vals),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
    ];
    let want = run_kept(&g, &[], &mut Store::default(), 0, &inp).unwrap();
    let got = common::run_step(open(plan, &s).unwrap().as_mut(), &inp);
    let (gv, wv) = (got.floats().unwrap(), want[0].floats().unwrap());
    assert!(gv.iter().all(|v| v.is_finite()), "got {:?}", &gv[..4]);
    let rel = gv
        .iter()
        .zip(wv)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(rel < 1e-5, "rel={rel:e} got={} want={}", gv[0], wv[0]);
}

fn build_tri_io(
    wq: u64,
    wk: u64,
    wv: u64,
    rms: u64,
    scale_in: bool,
    kimi: bool,
    bias: bool,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Seqs, 6), Dim::bounded(Rows, 64)]);
    let r: DimExpr = Rows.into();
    let ins = m.entry_many(
        EntryKind::Step,
        &[
            port(Role::Tokens, vec![r.clone(), wq.into()], DType::F32),
            port(Role::Tokens, vec![r.clone(), wk.into()], DType::F32),
            port(Role::Tokens, vec![r.clone(), wv.into()], DType::F32),
            port(Role::Slots, vec![r.clone()], DType::U32),
            port(Role::Positions, vec![r.clone()], DType::U32),
        ],
    );
    let mk_w = |nm: &str, sh: Vec<DimExpr>| {
        m.weight(
            &[PathSeg::Field(nm.into())],
            TensorType::new(sh, DType::F32),
        )
    };
    let mk_k = |w: u64| {
        m.kept(TensorType::new(
            vec![Seqs.into(), 3u64.into(), w.into()],
            DType::F32,
        ))
    };
    let filt = |i: usize, nm: &str, w: u64| {
        let cw = mk_w(nm, vec![w.into(), 4u64.into()]);
        let cb = bias.then(|| mk_w(&format!("{nm}_b"), vec![w.into()]));
        let k = mk_k(w);
        let x = if scale_in {
            ins[i].scale(1.0)
        } else {
            ins[i].clone()
        };
        let c = x.conv_rows_dynamic(&cw, 1, &k, [&ins[3], &ins[4]]);
        let c = cb.as_ref().map_or(c.clone(), |b| c.add(b));
        let sh = vec![r.clone(), (w / rms).into(), rms.into()];
        c.act(Act::Silu).reshape(sh)
    };
    let (eps, sc) = (1e-6 / rms as f32, (rms as f32).sqrt().recip());
    let (q, k, v) = if bias {
        (filt(0, "cq", wq), filt(1, "ck", wk), filt(2, "cv", wv))
    } else if kimi {
        let (q, k, v) = (filt(0, "cq", wq), filt(1, "ck", wk), filt(2, "cv", wv));
        (q.rms(eps), k.rms(eps).scale(sc), v)
    } else {
        let q = filt(0, "cq", wq).rms(eps);
        let k = filt(1, "ck", wk).rms(eps).scale(sc);
        (q, k, filt(2, "cv", wv))
    };
    let [oq, ok, ov] = [&q, &k, &v].map(|t| t.add(t));
    m.finish([&oq, &ok, &ov].map(|t| (Role::Logits, t)))
}

#[test]
fn tri_selection() {
    let plat = Platform {
        units: 170,
        ..common::test_platform("cuda", "sm_120", 96 * 1024)
    };
    for (w_bf, io_bf, rows, kimi, want) in [
        (false, false, 1u64, false, "cf_row1_tri_f32"),
        (true, false, 1, false, "cf_row1_tri_bf16"),
        (false, false, 4, false, "cf_rows_tri_f32"),
        (true, false, 4, false, "cf_rows_tri_bf16"),
        (false, true, 1, false, "cf_row1_tri_f32_io"),
        (true, true, 1, false, "cf_row1_tri_bf16_io"),
        (false, true, 4, false, "cf_rows_tri_f32_io"),
        (true, true, 4, false, "cf_rows_tri_bf16_io"),
        (true, true, 1, true, "cf_row1_tri_bf16_io"),
        (true, true, 8, true, "cf_rows_tri_bf16_io"),
    ] {
        let g = build_tri_io(2048, 2048, 4096, 128, io_bf, kimi, false);
        let dev = Device::default()
            .on(plat.clone())
            .pinned(io_pins(w_bf, io_bf, false));
        let plan = lower(&g, 0, &[(Seqs, 2), (Rows, rows)], &dev).unwrap();
        assert_eq!(cuda_entry(conv_step(&plan).kernel.source()), want);
    }
    // Kimi PEEK verify lowers via tri peek + commit.
    let g_k = build_tri_io(2048, 2048, 4096, 128, true, true, false);
    let d_k = Device::default()
        .on(plat)
        .pinned(io_pins(true, true, false));
    let pk = lower(&g_k, 0, &[(Seqs, 2), (Rows, 6), (PEEK, 1)], &d_k).unwrap();
    let cnt = |sl: &[tessera_lower::Step], e| sl.iter().filter(|s| &*s.kernel.entry() == e).count();
    let (sk, ck) = (&pk.steps[pk.forward()], &pk.steps[pk.commit()]);
    assert_eq!(
        (
            cnt(sk, "cf_rows_tri_bf16_peek_io"),
            cnt(ck, "cf_rows_tri_commit_io"),
            pk.promotes
        ),
        (1, 1, 0)
    );
    // CUDA and ROCm fuse 1D bias into tri/single convs.
    let g_b = build_tri_io(4096, 1024, 1024, 64, false, false, true);
    let g_b_io = build_tri_io(4096, 1024, 1024, 64, true, false, true);
    for (be, chip, smem) in [
        ("cuda", "sm_121", 96 << 10),
        ("cuda", "sm_120", 96 << 10),
        ("rocm", "gfx1151", 64 << 10),
        ("rocm", "gfx1100", 64 << 10),
        ("rocm", "gfx1201", 64 << 10),
    ] {
        let mut rp = common::test_platform(be, chip, smem);
        rp.units = 48;
        for (w_bf, io_bf, rows, want) in [
            (false, false, 1u64, "cf_row1_btri_f32"),
            (true, false, 1, "cf_row1_btri_bf16"),
            (false, false, 4, "cf_rows_btri_f32"),
            (true, false, 4, "cf_rows_btri_bf16"),
            (true, true, 1, "cf_row1_btri_bf16_io"),
            (true, true, 4, "cf_rows_btri_bf16_io"),
        ] {
            let g = if io_bf { &g_b_io } else { &g_b };
            let d = Device::default()
                .on(rp.clone())
                .pinned(io_pins(w_bf, io_bf, false));
            let p = lower(g, 0, &[(Seqs, 4), (Rows, rows)], &d).unwrap();
            assert_eq!(cnt(&p.steps, want), 1, "{be}/{chip}/{want}");
        }
        let d = Device::default().on(rp).pinned(io_pins(true, false, false));
        let pk = lower(&g_b, 0, &[(Seqs, 2), (Rows, 4), (PEEK, 1)], &d).unwrap();
        let (s, c) = (&pk.steps[pk.forward()], &pk.steps[pk.commit()]);
        assert_eq!(
            (
                cnt(s, "cf_rows_btri_bf16_peek"),
                cnt(c, "cf_rows_tri_commit"),
                pk.promotes
            ),
            (1, 1, 0)
        );
    }
}

fn load_packed(
    r: &mut dyn Run,
    slot: usize,
    sh: Vec<usize>,
    w_bf: bool,
    rng: &mut Noise,
) -> Tensor {
    let vals: Vec<f32> = (0..sh.iter().product()).map(|_| rng.draw() * 0.5).collect();
    let (form, bytes, ref_v) = if w_bf {
        let p = BF16_FORM.pack(&vals);
        (BF16_FORM, p.clone(), BF16_FORM.unpack_all(&p))
    } else {
        let raw = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        (tessera_lower::form::F32_FORM, raw, vals)
    };
    r.load_weight(slot as u32, &tessera_lower::Weight::Packed(form, bytes))
        .unwrap();
    Tensor::f32(sh, ref_v)
}

fn run_tri_batches(
    s: &tessera_lower::Settings,
    g: &Graph,
    ws: [usize; 3],
    flags: [bool; 4],
    sub: &str,
    batches: &[&[(u32, u32)]],
    rng: &mut Noise,
) {
    let [w_bf, io_bf, bias, peek] = flags;
    let dev = Device::guess(s).pinned(io_pins(w_bf, io_bf, false));
    let plan_for = |rows: usize| {
        let mut sz = vec![(Seqs, 2), (Rows, rows as u64)];
        if peek {
            sz.push((PEEK, 1));
        }
        lower(g, 0, &sz, &dev).unwrap()
    };
    let mut runner = open(plan_for(4), s).unwrap();
    let mut ref_w = Vec::new();
    for (i, w) in ws.into_iter().enumerate() {
        let b = if bias { 2 * i } else { i };
        ref_w.push(load_packed(runner.as_mut(), b, vec![w, 4], w_bf, rng));
        if bias {
            ref_w.push(load_packed(runner.as_mut(), b + 1, vec![w], w_bf, rng));
        }
    }
    let (mut store, tol) = (Store::default(), if io_bf { 1e-2 } else { 1e-4 });
    let mk_in = |b: &[(u32, u32)], r: &mut Noise| {
        let m = b.len();
        let mut mk = |w: usize| {
            let v: Vec<f32> = (0..m * w).map(|_| r.draw()).collect();
            Tensor::f32(vec![m, w], if io_bf { BF16_FORM.roundtrip(&v) } else { v })
        };
        let u = |f: fn(&(u32, u32)) -> u32| Tensor::u32(vec![m], b.iter().map(f).collect());
        [mk(ws[0]), mk(ws[1]), mk(ws[2]), u(|x| x.0), u(|x| x.1)]
    };
    for &batch in batches {
        let (n, p) = (batch.len(), plan_for(batch.len()));
        assert!(p.steps.iter().any(|st| st.kernel.name().contains(sub)));
        if peek {
            assert_eq!(p.promotes, 0);
        }
        runner.replan(&p).unwrap();
        let inp = mk_in(batch, rng);
        let want = run_kept(g, &ref_w, &mut store, 0, &inp).unwrap();
        let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
        if peek {
            runner.bind(COMMIT, n as u32);
        }
        for (oi, (gt, wt)) in runner.run(&vs).unwrap().iter().zip(&want).enumerate() {
            let wv = wt.floats().unwrap();
            let top = wv.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            assert!(max_abs_diff(&as_f32(gt), wv) < tol * top, "{sub} #{oi}");
        }
    }
    if peek {
        for (rows, keep, p0) in [(1usize, 1u32, 8u32), (4, 2, 9)] {
            runner.replan(&plan_for(rows)).unwrap();
            let at: Vec<(u32, u32)> = (0..rows as u32).map(|i| (0, p0 + i)).collect();
            let mut acc = None;
            for commit in [0u32, keep] {
                let inp = mk_in(&at, rng);
                let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
                runner.feed(&vs).unwrap();
                let (fwd, cmt) = (runner.plan().forward(), runner.plan().commit());
                runner.submit(fwd).unwrap();
                runner.bind(COMMIT, commit);
                runner.submit(cmt).unwrap();
                acc = Some(inp);
            }
            let (acc, n) = (acc.unwrap(), keep as usize);
            let sl = |i: usize| {
                Tensor::f32(
                    vec![n, ws[i]],
                    acc[i].floats().unwrap()[..n * ws[i]].to_vec(),
                )
            };
            let u =
                |f: fn(&(u32, u32)) -> u32| Tensor::u32(vec![n], at[..n].iter().map(f).collect());
            let _ = run_kept(
                g,
                &ref_w,
                &mut store,
                0,
                &[sl(0), sl(1), sl(2), u(|x| x.0), u(|x| x.1)],
            )
            .unwrap();
        }
        runner.replan(&plan_for(1)).unwrap();
        let nxt = mk_in(&[(0, 11)], rng);
        let want = run_kept(g, &ref_w, &mut store, 0, &nxt).unwrap();
        let vs: Vec<_> = nxt.iter().map(Tensor::view).collect();
        runner.bind(COMMIT, 1);
        for (oi, (gt, wt)) in runner.run(&vs).unwrap().iter().zip(&want).enumerate() {
            let wv = wt.floats().unwrap();
            let top = wv.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            assert!(
                max_abs_diff(&as_f32(gt), wv) < tol * top,
                "{sub} partial #{oi}"
            );
        }
    }
}

#[test]
fn tri_parity() {
    let mut rng = Noise(0xC047_3333);
    let s1 = [(0, 0), (0, 1), (0, 2), (1, 0), (0, 3), (1, 1)];
    let mut batches: Vec<&[(u32, u32)]> = s1.chunks(1).collect();
    batches.extend([
        &[(0, 4), (1, 2)][..],
        &[(1, 3), (1, 4), (0, 5), (0, 6)],
        &[(0, 7), (0, 7), (1, 0)],
    ]);
    for (be, tag) in [(Backend::Cuda, "cuda"), (Backend::Rocm, "rocm")] {
        let Some(s) = common::live(be) else { continue };
        let run = |g, ws, f, sub: &str, r: &mut Noise| {
            run_tri_batches(&s, &g, ws, f, sub, &batches, r);
        };
        if be == Backend::Cuda {
            for (wb, ib, km, pk) in [
                (false, false, false, false),
                (true, false, false, false),
                (false, true, false, false),
                (true, true, true, false),
                (true, true, true, true),
            ] {
                let g = build_tri_io(512, 512, 1024, 128, ib, km, false);
                run(
                    g,
                    [512, 512, 1024],
                    [wb, ib, false, pk],
                    "conv_silu_tri_cuda",
                    &mut rng,
                );
            }
        }
        for (wb, ib, pk) in [
            (false, false, false),
            (true, false, false),
            (true, true, false),
            (true, false, true),
        ] {
            let g = build_tri_io(512, 256, 256, 64, ib, false, true);
            let sub = format!("conv_silu_tri_{tag}");
            run(g, [512, 256, 256], [wb, ib, true, pk], &sub, &mut rng);
        }
    }
}

#[test]
fn row1_knobs() {
    let cu = include_str!("../src/conv/conv_fused.cu");
    assert_eq!(tessera_registry::module::bare_bounds(cu, Backend::Cuda), 0);
    assert!(tessera_lower::knob_faults().is_empty());
    let (dev, rule) = (synthetic_cuda_device(), "conv_silu_rms_cuda");
    let bad = [
        "conv_silu_rms_cuda:min_blocks=0",
        "conv_silu_rms_cuda:min_blocks=17",
        "conv_silu_rms_cuda:tri=2",
    ];
    common::assert_bad_knobs(&dev, &bad);
    let kt = |g, sz, nm| common::KnobTarget::new(g, sz, &dev, Backend::Cuda, rule, nm);
    let c = Case(2048, 4, 1, 128, None, true);

    // Single conv and its PEEK commit twin honor min_blocks.
    let g1 = build_graph_io(&c, None, false);
    let mb4 = ["conv_silu_rms_cuda:min_blocks=4"];
    kt(&g1, &[(Seqs, 6), (Rows, 1)], None).check_prefix(&mb4, "#define CF_MIN_BLOCKS 4\n", true);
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
    let (g_tri, sz_tri) = (
        build_tri_io(2048, 2048, 4096, 128, false, false, false),
        [(Seqs, 2), (Rows, 1)],
    );
    let mb6 = ["conv_silu_rms_cuda:min_blocks=6"];
    kt(&g_tri, &sz_tri, Some("conv_silu_tri_cuda_bf16")).check_prefix(
        &mb6,
        "#define CF_MIN_BLOCKS 6\n",
        true,
    );
    let d_nt = common::with_knobs(&dev, &["conv_silu_rms_cuda:tri=0"]);
    let p_nt = lower(&g_tri, 0, &sz_tri, &d_nt).unwrap();
    assert!(!p_nt.steps.iter().any(|s| s.kernel.name().contains("_tri_")));
    assert_eq!(p_nt.steps.iter().filter(|s| s.rule == rule).count(), 3);

    // Plan Rows=4 drives rows= and chip= scoping.
    let (g_f1, g_f2, sz_fix) = (
        build_graph_io(&c, Some(1), false),
        build_graph_io(&c, Some(2), false),
        [(Seqs, 6), (Rows, 4)],
    );
    kt(&g_f1, &sz_fix, None).check_scoped(
        "conv_silu_rms_cuda:min_blocks=3",
        "#define CF_MIN_BLOCKS 3\n",
        &[
            ("rows=4..4,chip=sm_121", true),
            ("rows=1..1,chip=sm_121", false),
            ("rows=4..4,chip=sm_89", false),
        ],
    );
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
