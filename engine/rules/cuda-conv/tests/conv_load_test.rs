//! Knob and Spark selection checks for the CUDA ragged conv.

use tessera_attention as _;
use tessera_cuda_conv as _;
use tessera_kernels as _;

use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{
    Arg, Backend, COMMIT, Device, Limits, PEEK, Pins, Plan, Platform, Shape, Source, Step, lower,
};
use tessera_rule_cases::testing::{gpu_runs, visible};
use tessera_run::{Run, open};
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{ConvPost, ConvRows, conv_rows};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn spark_dev() -> Device {
    let base = Platform::assumed(Limits::assumed());
    Device::guess(&host()).on(Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        units: 48,
        bandwidth: 273e9,
        ..base
    })
}

fn conv_g(width: u64, max_rows: u64, taps: u64, dilation: u32, dynamic: bool) -> Graph {
    let post = [ConvPost::Plain, ConvPost::Residual][usize::from(dynamic)];
    conv_rows(&ConvRows {
        max_rows,
        width,
        taps,
        dilation,
        dynamic,
        weight: false,
        post,
    })
}

fn noise(sh: Vec<usize>, d: &mut Noise) -> Tensor {
    let n = sh.iter().product();
    Tensor::f32(sh, (0..n).map(|_| d.draw()).collect())
}

fn port(role: Role, sh: Vec<DimExpr>, dt: DType) -> Port {
    let ty = TensorType::new(sh, dt);
    Port { role, ty }
}

fn run_of(s: u32, p: u32, n: u32) -> Vec<(u32, u32)> {
    (p..p + n).map(|x| (s, x)).collect()
}

fn cuda_src(src: Source) -> (&'static str, &'static str) {
    let Source::Fixed { entry, text, .. } = src else {
        panic!("expected fixed cuda source")
    };
    (entry, text[Backend::Cuda])
}

fn run_t(r: &mut Box<dyn Run>, inp: &[Tensor]) -> Vec<Tensor> {
    let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
    r.run(&vs).unwrap()
}

fn lo(g: &Graph, s: u64, r: u64, pk: bool, d: &Device) -> Plan {
    let a = [(Seqs, s), (Rows, r), (PEEK, 1)];
    lower(g, 0, &a[..2 + usize::from(pk)], d).unwrap()
}

fn step_of(base: &Device, g: &Graph, r: u64, sp: &str, nm: &str) -> Option<Step> {
    let mut d = base.clone();
    sp.split(';')
        .filter(|s| !s.is_empty())
        .for_each(|s| d.knobs.parse(s).unwrap());
    let steps = lo(g, 4, r, false, &d).steps;
    steps.into_iter().find(|s| s.kernel.name() == nm)
}

#[test]
fn conv_knobs_lower() {
    let (base, gs) = (spark_dev(), conv_g(1024, 2048, 4, 1, true));
    let gsh = conv_g(1024, 32, 4, 1, true);
    let (sp, rw) = ("conv_span_cuda", "conv_rows_cuda");
    let st = |g, r, k, nm| step_of(&base, g, r, k, nm);
    let src = |g, r, k, nm| cuda_src(st(g, r, k, nm).unwrap().kernel.source());

    let b = st(&gs, 2048, "", sp).unwrap();
    let (be, bt) = cuda_src(b.kernel.source());
    assert!(be == "cc_span64_f32_d" && !bt.lines().take(5).any(|l| l.starts_with("#define CC_")));

    let k = "conv_span_cuda:warps=4;conv_span_cuda:rtile=32;conv_span_cuda:min_blocks=4";
    let t = st(&gs, 2048, k, sp).unwrap();
    let (te, tt) = cuda_src(t.kernel.source());
    assert!(b.kernel.load_key() != t.kernel.load_key() && te == "cc_span64_f32_d_w4_r32");
    for d in "CUSTOM 1;WARPS 4;RTILE 32;BLK 4".split(';') {
        assert!(tt.contains(&format!("#define CC_SPAN_{d}")));
    }
    let ls = t.kernel.launches(&t);
    assert!(ls.len() == 2 && matches!(ls[0].shape, Shape::Grid { threads: 128, .. }));

    // Custom rtile isolates entry. High warps cap blocks. Impossible declines.
    let (re, _) = src(&gs, 2048, "conv_span_cuda:rtile=32", sp);
    let (we, wt) = src(&gs, 2048, "conv_span_cuda:warps=16", sp);
    assert!(re == "cc_span64_f32_d_w2_r32" && we == "cc_span64_f32_d_w16_r16");
    assert!(wt.contains("#define CC_SPAN_BLK 2"));
    let bad = "conv_span_cuda:warps=16;conv_span_cuda:min_blocks=16";
    assert!(st(&gs, 2048, bad, sp).is_none());

    // Short batches respect span_rows and conv_rows_cuda:min_blocks.
    assert!(st(&gsh, 28, "", sp).is_some() && st(&gsh, 24, "", sp).is_none());
    let blk = "#define CC_ROWS_BLK 4";
    let (_, rwt) = src(&gsh, 24, "conv_rows_cuda:min_blocks=4", rw);
    assert!(rwt.contains(blk) && st(&gsh, 24, "conv_span_cuda:span_rows=16", sp).is_some());

    // Scoped knobs honor plan Rows and chip, ignoring mismatches.
    let s1 = "conv_span_cuda:span_rows=16,rows=24..24,chip=sm_121";
    let s2 = "conv_span_cuda:span_rows=16,rows=24..24,chip=sm_120";
    assert!(st(&gsh, 24, s1, sp).is_some() && st(&gsh, 16, s1, sp).is_none());
    assert!(st(&gsh, 24, s2, sp).is_none());
    let has = |k| src(&gsh, 24, k, rw).1.contains(blk);
    assert!(has("conv_rows_cuda:min_blocks=4,rows=24..24,chip=sm_121"));
    assert!(!has("conv_rows_cuda:min_blocks=4,rows=16..16,chip=sm_121"));
}

fn static_conv_graph(w: u64, taps: u64, dil: u32, mode: u8) -> Graph {
    if mode == 0 {
        return conv_g(w, 512, taps, dil, false);
    }
    let dims = vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 512),
        Dim::fixed(Hidden, w),
    ];
    let (m, r, t, u) = (
        Model::new(dims),
        DimExpr::from(Rows),
        DType::F32,
        DType::U32,
    );
    let (h, hist) = (if mode >= 3 { 2 } else { 4 }, (taps - 1) * u64::from(dil));
    let st = TensorType::new(vec![Seqs.into(), hist.into(), Hidden.into()], t);
    let (r1, r3) = (vec![r.clone()], vec![r.clone(), h.into(), (w / h).into()]);
    let ps = [
        port(Role::Tokens, vec![r, Hidden.into()], t),
        port(Role::Tokens, vec![Hidden.into(), taps.into()], t),
        port(Role::Slots, r1.clone(), u),
        port(Role::Positions, r1.clone(), u),
        port(Role::Tokens, r3.clone(), t),
        port(Role::Tokens, r1, u),
    ];
    let [x, wt, s, p, res, id] = m.entry(EntryKind::Step, ps);
    let y = x
        .scale(1.0)
        .conv_rows_dynamic(&wt, dil, &m.kept(st), [&s, &p])
        .act(Act::Silu);
    let (eps, sc) = (1e-6 / (w / 2) as f32, ((w / 2) as f32).sqrt().recip());
    // Identity gather keeps output BF16 without fusing Row ops.
    let out = match mode {
        2 => res.scale(1.0).add(&y.reshape(r3)).gather(&id),
        3 => y.reshape(r3).rms(eps).gather(&id),
        4 => y.reshape(r3).rms(eps).scale(sc).gather(&id),
        _ => y.gather(&id),
    };
    m.finish([(Role::Logits, &out)])
}

fn feeds(at: &[(u32, u32)], w: usize, taps: usize, mode: u8, d: &mut Noise) -> Vec<Tensor> {
    let (n, (a, b)): (_, (Vec<_>, Vec<_>)) = (at.len(), at.iter().copied().unzip());
    let (x, wt) = (noise(vec![n, w], d), noise(vec![w, taps], d));
    let mut v = vec![x, wt, Tensor::u32(vec![n], a), Tensor::u32(vec![n], b)];
    if mode > 0 {
        let h = if mode >= 3 { 2 } else { 4 };
        v.push(noise(vec![n, h, w / h], d));
        v.push(Tensor::u32(vec![n], (0..n as u32).collect()));
    }
    v
}

fn check_bf16_cases() {
    let Some(set) = gpu_runs(Backend::Cuda).filter(visible) else {
        return;
    };
    let s0 = "conv_span_cuda:warps=1;conv_span_cuda:rtile=64;conv_span_cuda:min_blocks=4";
    let s1 = "conv_span_cuda:warps=4;conv_span_cuda:rtile=32;conv_span_cuda:min_blocks=4";
    let s2 = "conv_span_cuda:span_rows=16;conv_rows_cuda:min_blocks=4";
    let ilv = |n: usize| (0..n).map(|i| ((i % 2) as u32, (i / 2) as u32)).collect();
    let m4 = |a: u32| (0..4u32).flat_map(move |s| run_of(s, a, 32)).collect();
    let dup = (0..80u32)
        .map(|i| (0, if i < 16 { i } else { i - 1 }))
        .collect();
    let wrap = std::iter::once((0, u32::MAX))
        .chain(run_of(0, 0, 79))
        .collect();
    let cases = [
        (s0, 1u32, 0u8, false, ilv(80), run_of(0, 40, 80)),
        (s1, 1, 0, false, ilv(96), run_of(1, 48, 80)),
        (s2, 1, 0, false, run_of(0, 0, 24), run_of(0, 24, 12)),
        ("", 1, 1, false, ilv(80), run_of(0, 40, 80)),
        ("", 1, 1, true, ilv(80), run_of(0, 40, 80)),
        ("", 1, 2, true, ilv(80), run_of(1, 40, 80)),
        ("", 1, 2, true, run_of(0, 0, 16), run_of(0, 16, 16)),
        ("", 1, 1, true, vec![(2, 0)], vec![(2, 1)]),
        ("", 3, 0, true, vec![(2, 0)], vec![(2, 1)]),
        ("", 1, 1, true, m4(0), m4(32)),
        ("", 1, 1, true, dup, wrap),
        ("", 3, 0, true, run_of(0, 0, 80), run_of(0, 80, 80)),
        ("", 1, 3, false, ilv(80), run_of(0, 40, 80)),
        ("", 1, 4, false, ilv(80), run_of(0, 40, 80)),
        ("", 1, 3, true, ilv(80), run_of(0, 40, 80)),
        ("", 1, 4, true, run_of(0, 0, 96), run_of(1, 0, 80)),
    ];
    for (sp, dil, mode, bf, a, b) in &cases {
        let g = static_conv_graph(256, 4, *dil, *mode);
        let mut dev = Device::guess(&set);
        if *bf {
            dev = dev.pinned(Pins::default().activations(BF16_FORM));
        }
        sp.split(';')
            .filter(|s| !s.is_empty())
            .for_each(|s| dev.knobs.parse(s).unwrap());
        let tol = if *bf { 5e-2 } else { 1e-4 };
        let (mut d, mut st) = (Noise(0xC047_A00B ^ u64::from(*mode)), Store::default());
        let (i1, i2) = (
            feeds(a, 256, 4, *mode, &mut d),
            feeds(b, 256, 4, *mode, &mut d),
        );
        let mut r = open(lo(&g, 4, a.len() as u64, false, &dev), &set).unwrap();
        for (i, (s, inp)) in [(a, &i1), (b, &i2)].into_iter().enumerate() {
            if i == 1 {
                if a.len() == 1 {
                    run_t(&mut r, &feeds(&[(9, 0)], 256, 4, *mode, &mut d));
                }
                r.replan(&lo(&g, 4, s.len() as u64, false, &dev)).unwrap();
            }
            let w = run_kept(&g, &[], &mut st, 0, inp).unwrap();
            let got = run_t(&mut r, inp);
            let off = max_abs_diff(got[0].floats().unwrap(), w[0].floats().unwrap());
            assert!(
                off < tol,
                "mode={mode} dil={dil} bf16={bf} step={i} off={off:e}"
            );
        }
    }
}

#[test]
fn conv_knobs_bf16_parity() {
    let f32d = spark_dev();
    let bf16d = f32d.clone().pinned(Pins::default().activations(BF16_FORM));
    let last = |s: &Step| s.kernel.launches(s)[0].args.last().cloned();
    // BF16 IO and post>=3 use _io entries for override isolation.
    for (mode, rows, dev, want) in [
        (1, 80u64, &f32d, "cc_span64_f32_s_io"),
        (2, 80, &bf16d, "cc_span64_f32_s_io"),
        (3, 80, &f32d, "cc_span64_f32_s_rms_io"),
        (4, 80, &bf16d, "cc_span64_f32_s_rms_io"),
        (1, 16, &bf16d, "cc_rows32_f32_s_io"),
        (2, 16, &f32d, "cc_rows32_f32_s_io"),
    ] {
        let p = lo(&static_conv_graph(256, 4, 1, mode), 4, rows, false, dev);
        let st = p
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("conv_"))
            .unwrap();
        let (e, t) = cuda_src(st.kernel.source());
        assert!(e == want && t.contains("#define CC_IO_ABI 1"));
        if mode >= 3 {
            let no_ln = !p.steps.iter().any(|s| s.kernel.name() == "lane_norm");
            assert!(t.contains("#define CC_POST_RMS 1") && no_ln);
        }
    }
    // Commit twin uses cc_commit32_io for BF16 x. Row-1 compacts grid.
    let g = static_conv_graph(256, 4, 1, 1);
    for (dev, rows, want, ac) in [
        (&f32d, 16u64, "cc_commit32", 8usize),
        (&bf16d, 16, "cc_commit32_io", 8),
        (&bf16d, 1, "cc_commit32_io", 2),
    ] {
        let p = lo(&g, 4, rows, true, dev);
        let st = p
            .steps
            .iter()
            .find(|s| s.kernel.name() == "conv_rows_cuda")
            .unwrap();
        let cs = &p.steps[p.commit().start];
        assert!(p.promotes == 0 && st.kernel.no_spare() && cuda_src(cs.kernel.source()).0 == want);
        assert!(st.kernel.load(0).unwrap().threads == ac * 32 && last(st) == Some(Arg::count(1)));
        for s in [st, cs] {
            let sh = s.kernel.launches(s)[0].shape;
            assert!(matches!(sh, Shape::Grid { across, .. } if across == ac));
        }
    }
    // Span PEEK runs output only in place.
    let pk = lo(&g, 4, 80, true, &f32d);
    let st = pk
        .steps
        .iter()
        .find(|s| s.kernel.name() == "conv_span_cuda")
        .unwrap();
    let cs = &pk.steps[pk.commit().start];
    assert!(pk.promotes == 0 && st.kernel.no_spare());
    assert_eq!(
        (st.kernel.launches(st).len(), cs.kernel.launches(cs).len()),
        (1, 1)
    );
    assert!((last(st), last(cs)) == (Some(Arg::count(0)), Some(Arg::count(1))));
    check_bf16_cases();
}

#[test]
fn conv_bf16_intermediate_cancel() {
    let Some(set) = gpu_runs(Backend::Cuda).filter(visible) else {
        return;
    };
    let dev = Device::guess(&set).pinned(Pins::default().activations(BF16_FORM));
    let silu1 = BF16_FORM.roundtrip(&[1.0 / (1.0 + (-1.0f32).exp())])[0];
    let sc = BF16_FORM.roundtrip(&[5f32.sqrt().recip()])[0];
    let zero = |g: &Graph, r: usize, inp: &[Tensor]| {
        let p = lo(g, 4, r as u64, false, &dev);
        assert!(p.steps.iter().any(|s| s.kernel.name().starts_with("conv_")));
        let out = run_t(&mut open(p, &set).unwrap(), inp).remove(0);
        assert_eq!(max_abs_diff(out.floats().unwrap(), &vec![0.0; r * 16]), 0.0);
    };
    let tap = |n, v| {
        (0..n * 4)
            .map(|i| if i % 4 == 3 { v } else { 0.0 })
            .collect()
    };
    let (ft, ut) = (Tensor::f32, Tensor::u32);
    for r in [8usize, 80] {
        let (sl, po) = (
            ut(vec![r], vec![0; r]),
            ut(vec![r], (0..r as u32).collect()),
        );
        let x = ft(vec![r, 16], vec![1.0; r * 16]);
        // post == 3: bf16(silu(1.0))=0.73046875 + (-0.73046875) == 0.0
        let w1 = ft(vec![16, 4], tap(16, 1.0));
        let b1 = ft(vec![r, 4, 4], vec![-silu1; r * 16]);
        let id = ut(vec![r], (0..r as u32).collect());
        zero(
            &static_conv_graph(16, 4, 1, 2),
            r,
            &[x.clone(), w1, sl.clone(), po.clone(), b1, id],
        );
        // post == 2: bf16(x+2^-9)=1.0 -> bf16(*scale)=sc -> +(-sc)==0.0
        let w2 = ft(vec![r, 16, 4], tap(r * 16, 1.0 / 512.0));
        let b2 = ft(vec![r, 16], vec![-sc; r * 16]);
        zero(&conv_g(16, 128, 4, 1, true), r, &[x, w2, sl, po, b2]);
    }
}

fn tri_graph(vf: bool, hs: [u64; 3]) -> Graph {
    let m = Model::new(vec![Dim::bounded(Seqs, 64), Dim::bounded(Rows, 4096)]);
    let (r, t, mut ps) = (DimExpr::from(Rows), DType::F32, Vec::with_capacity(9));
    for w in hs.map(|h| h * 128) {
        ps.push(port(Role::Tokens, vec![r.clone(), w.into()], t));
        ps.push(port(Role::Tokens, vec![w.into(), 4u64.into()], t));
    }
    let u = |k| port(k, vec![r.clone()], DType::U32);
    ps.extend([Role::Slots, Role::Positions, Role::Tokens].map(u));
    let [q, wq, k, wk, v, wv, sl, po, id] = m.entry(EntryKind::Step, ps.try_into().unwrap());
    let arms = [(&q, &wq, hs[0]), (&k, &wk, hs[1]), (&v, &wv, hs[2])];
    let mut ys = [None, None, None];
    for i in if vf { [2, 1, 0] } else { [0, 1, 2] } {
        let (x, w, h) = arms[i];
        let st = TensorType::new(vec![Seqs.into(), 3u64.into(), (h * 128).into()], t);
        let y = x
            .scale(1.0)
            .conv_rows_dynamic(&w.scale(1.0), 1, &m.kept(st), [&sl, &po]);
        let y = y
            .act(Act::Silu)
            .reshape(vec![r.clone(), h.into(), 128u64.into()]);
        let y = if i < 2 { y.rms(1e-6 / 128.0) } else { y };
        ys[i] = Some(if i == 0 { y.scale(0.088_388_35) } else { y });
    }
    let out = ys.map(|y| y.unwrap().gather(&id));
    m.finish(out.each_ref().map(|v| (Role::Logits, v)))
}

fn check_tri_gpu(bf: Pins) {
    let Some(set) = gpu_runs(Backend::Cuda).filter(visible) else {
        return;
    };
    let eq = |a: &Tensor, b: &Tensor, t| {
        let x = a.floats().unwrap();
        max_abs_diff(x, &b.floats().unwrap()[..x.len()]) <= t
    };
    let (g, ws) = (tri_graph(false, [2, 2, 4]), [256, 256, 512]);
    let tri = Device::guess(&set).pinned(bf);
    let (mut nt, mut d) = (tri.clone(), Noise(0x7410_2026));
    nt.knobs.parse("conv_span_cuda:tri=0").unwrap();
    let wt: Vec<_> = ws.iter().map(|&w| noise(vec![w, 4], &mut d)).collect();
    let xs: Vec<_> = ws.iter().map(|&w| noise(vec![300, w], &mut d)).collect();
    let feed = |at: &[(u32, u32)]| {
        let (n, mut v) = (at.len(), Vec::with_capacity(9));
        for (j, &w) in ws.iter().enumerate() {
            let sl = xs[j].floats().unwrap()[..n * w].to_vec();
            v.extend([Tensor::f32(vec![n, w], sl), wt[j].clone()]);
        }
        let (a, b): (Vec<_>, Vec<_>) = at.iter().copied().unzip();
        v.extend([a, b, (0..n as u32).collect()].map(|x| Tensor::u32(vec![n], x)));
        v
    };
    let op = |r, pk, d: &Device| open(lo(&g, 16, r, pk, d), &set).unwrap();
    let c8 = |p| (0..8u32).flat_map(|s| run_of(s, p, 16)).collect::<Vec<_>>();
    let (vat, mut rag) = (c8(0), c8(20));
    (rag[17], rag[33]) = (rag[16], (2, 0));
    let (vin, mut rt, mut rn) = (feed(&vat), op(128, true, &tri), op(128, true, &nt));
    let y8 = run_t(&mut op(128, false, &tri), &vin);
    for (n, tol) in [(64, 0.0), (16, 5e-2)] {
        let ys = run_t(&mut op(n as u64, false, &tri), &feed(&vat[..n]));
        assert!(ys.iter().zip(&y8).all(|(y, b)| eq(y, b, tol)));
    }
    let (vv, mut msk) = (vin.iter().map(Tensor::view).collect::<Vec<_>>(), vec![]);
    for i in 0..128 {
        msk.extend([vat[i].0, !0][usize::from(i % 16 >= (i / 16) % 7 + 3)].to_le_bytes());
    }
    for r in [&mut rt, &mut rn] {
        let (f, c, sb) = (r.plan().forward(), r.plan().commit(), r.plan().inputs[6]);
        r.feed(&vv).and_then(|_| r.submit(f)).unwrap();
        r.held_mut().upload_at(sb, 0, &msk).unwrap();
        r.bind(COMMIT, 128);
        r.submit(c).unwrap();
    }
    for at in [rag, run_of(0, 0, 300)] {
        let (v, n) = (feed(&at), at.len() as u64);
        rt.replan(&lo(&g, 16, n, false, &tri)).unwrap();
        rn.replan(&lo(&g, 16, n, false, &nt)).unwrap();
        let (ya, yb) = (run_t(&mut rt, &v), run_t(&mut rn, &v));
        assert!(ya.iter().zip(&yb).all(|(a, b)| eq(a, b, 0.0)));
    }
    // Multi-slot bucket collision stress: slots 0/32 and 1/33 collide.
    let col: Vec<_> = [32u32, 0, 48, 16, 33, 1, 17, 3]
        .into_iter()
        .flat_map(|s| run_of(s, 0, 8))
        .collect();
    let (cv, mut m2) = (feed(&col), vec![]);
    for (i, &(s, _)) in col.iter().enumerate() {
        m2.extend([s, !0][usize::from(i % 8 >= (i / 8) % 5 + 2)].to_le_bytes());
    }
    let cvv: Vec<_> = cv.iter().map(Tensor::view).collect();
    let (mut ct, mut cn) = (
        open(lo(&g, 64, 64, true, &tri), &set).unwrap(),
        open(lo(&g, 64, 64, true, &nt), &set).unwrap(),
    );
    for r in [&mut ct, &mut cn] {
        let (f, c, sb) = (r.plan().forward(), r.plan().commit(), r.plan().inputs[6]);
        r.feed(&cvv).and_then(|_| r.submit(f)).unwrap();
        r.held_mut().upload_at(sb, 0, &m2).unwrap();
        r.bind(COMMIT, 64);
        r.submit(c).unwrap();
    }
    let col2: Vec<_> = [16u32, 48, 0, 32, 1, 33, 3, 17]
        .into_iter()
        .flat_map(|s| run_of(s, 8, 8))
        .collect();
    let cv2 = feed(&col2);
    ct.replan(&lo(&g, 64, 64, false, &tri)).unwrap();
    cn.replan(&lo(&g, 64, 64, false, &nt)).unwrap();
    let (ya, yb) = (run_t(&mut ct, &cv2), run_t(&mut cn, &cv2));
    assert!(ya.iter().zip(&yb).all(|(a, b)| eq(a, b, 0.0)));
    // Multi-slot small verify and commit parity (seqs=4,16, rows=4..24).
    for (sq, slots_used, per) in [(4u64, &[0u32, 2][..], 4u32), (16, &[0, 3, 7, 12], 6)] {
        let mut at: Vec<_> = slots_used.iter().flat_map(|&s| run_of(s, 0, per)).collect();
        let n = at.len();
        at[2] = at[1];
        let (inp, mut msk) = (feed(&at), vec![]);
        for (i, &(s, _)) in at.iter().enumerate() {
            msk.extend([s, !0][usize::from(i % per as usize >= 3)].to_le_bytes());
        }
        let iv: Vec<_> = inp.iter().map(Tensor::view).collect();
        let (mut st_r, mut sn_r) = (
            open(lo(&g, sq, n as u64, true, &tri), &set).unwrap(),
            open(lo(&g, sq, n as u64, true, &nt), &set).unwrap(),
        );
        for r in [&mut st_r, &mut sn_r] {
            let (f, c, sb) = (r.plan().forward(), r.plan().commit(), r.plan().inputs[6]);
            r.feed(&iv).and_then(|_| r.submit(f)).unwrap();
            r.held_mut().upload_at(sb, 0, &msk).unwrap();
            r.bind(COMMIT, n as u32);
            r.submit(c).unwrap();
        }
        let nxt: Vec<_> = slots_used.iter().flat_map(|&s| run_of(s, 3, 4)).collect();
        let nv = feed(&nxt);
        st_r.replan(&lo(&g, sq, nxt.len() as u64, false, &tri))
            .unwrap();
        sn_r.replan(&lo(&g, sq, nxt.len() as u64, false, &nt))
            .unwrap();
        let (ya, yb) = (run_t(&mut st_r, &nv), run_t(&mut sn_r, &nv));
        assert!(ya.iter().zip(&yb).all(|(a, b)| eq(a, b, 0.0)));
    }
}

#[test]
fn conv_tri_parity() {
    let bf = Pins::all(BF16_FORM).activations(BF16_FORM);
    let dev = spark_dev().pinned(bf.clone());
    let mut hi = dev.clone();
    hi.knobs.parse("conv_span_cuda:tri_min_rows=28").unwrap();
    let has = |p: &Plan, k| p.steps.iter().any(|s| s.kernel.name().contains(k));
    for (vf, hs) in [(false, [2, 2, 4]), (true, [2, 2, 4]), (false, [16, 16, 32])] {
        let g = tri_graph(vf, hs);
        let (p3, p1_16) = (lo(&g, 16, 3, true, &dev), lo(&g, 1, 16, true, &dev));
        let (p16_hi, p1k) = (lo(&g, 16, 16, true, &hi), lo(&g, 16, 1024, false, &dev));
        assert!(!has(&p3, "_tri_") && !has(&p1_16, "_tri_") && !has(&p16_hi, "_tri_"));
        assert!(has(&p1k, "_span_tri"));
        let p4 = lo(&g, 16, 4096, false, &dev);
        assert!(has(&p4, "conv_span") && !has(&p4, "map_") && !has(&p4, "lane_norm"));
        for r in [4, 8, 16, 24, 32, 64, 128, 256] {
            let pk = lo(&g, 16, r, true, &dev);
            let exp = [
                (pk.forward(), "cc_tri_walk_bf16_peek"),
                (pk.commit(), "cc_tri_walk_commit"),
            ];
            for (rg, e) in exp {
                let s = pk.steps[rg]
                    .iter()
                    .find(|s| s.kernel.name() == "conv_walk_tri_cuda_bf16")
                    .unwrap();
                assert_eq!(cuda_src(s.kernel.source()).0, e);
            }
        }
    }
    check_tri_gpu(bf);
}

fn v8_graph(w: u64, max_rows: u64, taps: u64, mode: u8) -> Graph {
    let dims = vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, w),
    ];
    let (m, r, t, u) = (
        Model::new(dims),
        DimExpr::from(Rows),
        DType::F32,
        DType::U32,
    );
    let (r1, hist) = (vec![r.clone()], taps - 1);
    let st = TensorType::new(vec![Seqs.into(), hist.into(), Hidden.into()], t);
    let ps = [
        port(Role::Tokens, vec![r.clone(), Hidden.into()], t),
        port(Role::Tokens, vec![Hidden.into(), taps.into()], t),
        port(Role::Slots, r1.clone(), u),
        port(Role::Positions, r1.clone(), u),
        port(Role::Tokens, r1, u),
    ];
    let [x, wt, s, p, id] = m.entry(EntryKind::Step, ps);
    let y = x
        .scale(1.0)
        .conv_rows_dynamic(&wt.scale(1.0), 1, &m.kept(st), [&s, &p]);
    let out = match mode {
        1 => y.act(Act::Silu).gather(&id),
        2 => y
            .act(Act::Silu)
            .reshape(vec![r, (w / 128).into(), 128u64.into()])
            .rms(1e-6 / 128.0)
            .scale(128f32.sqrt().recip())
            .gather(&id),
        _ => y.gather(&id),
    };
    m.finish([(Role::Logits, &out)])
}

fn v8_feeds(at: &[(u32, u32)], w: usize, taps: usize, d: &mut Noise) -> Vec<Tensor> {
    let (n, (a, b)): (_, (Vec<_>, Vec<_>)) = (at.len(), at.iter().copied().unzip());
    vec![
        noise(vec![n, w], d),
        noise(vec![w, taps], d),
        Tensor::u32(vec![n], a),
        Tensor::u32(vec![n], b),
        Tensor::u32(vec![n], (0..n as u32).collect()),
    ]
}

fn check_v8_gpu(bf: Pins) {
    let Some(set) = gpu_runs(Backend::Cuda).filter(visible) else {
        return;
    };
    let dev = Device::guess(&set).pinned(bf);
    let pack = |lens: &[(u32, u32, u32)]| -> Vec<(u32, u32)> {
        lens.iter()
            .flat_map(|&(s, p0, n)| run_of(s, p0, n))
            .collect()
    };
    let s1 = pack(&[(0, 0, 137), (1, 0, 199), (2, 0, 95), (3, 0, 81)]);
    let s2 = pack(&[(0, 137, 128), (1, 199, 128), (2, 95, 128), (3, 81, 128)]);
    let big = pack(&[(0, 0, 1031), (1, 0, 1017), (2, 0, 1025), (3, 0, 1023)]);
    type SpanSteps<'a> = &'a [&'a [(u32, u32)]];
    let cases: &[(u64, u64, u64, u8, SpanSteps<'_>)] = &[
        (7680, 512, 4, 0, &[&s1, &s2]),
        (7680, 512, 4, 1, &[&s1, &s2]),
        (7680, 512, 4, 2, &[&s1, &s2]),
        (7680, 4096, 4, 1, &[&big]),
        (384, 512, 4, 2, &[&s1, &s2]),
        (256, 512, 3, 1, &[&s1, &s2]),
    ];
    for &(w, mr, taps, mode, steps) in cases {
        let g = v8_graph(w, mr, taps, mode);
        let (mut d, mut st) = (Noise(0xB800_7680 ^ w ^ u64::from(mode)), Store::default());
        let first = steps[0].len() as u64;
        let mut r = open(lo(&g, 4, first, false, &dev), &set).unwrap();
        for (i, at) in steps.iter().enumerate() {
            let inp = v8_feeds(at, w as usize, taps as usize, &mut d);
            if i > 0 {
                r.replan(&lo(&g, 4, at.len() as u64, false, &dev)).unwrap();
            }
            let want = run_kept(&g, &[], &mut st, 0, &inp).unwrap();
            let got = run_t(&mut r, &inp);
            let off = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(
                off < 5e-2,
                "v8 w={w} taps={taps} mode={mode} step={i} off={off:e}"
            );
        }
    }
}

#[test]
fn conv_v8_span() {
    let bf = Pins::all(BF16_FORM).activations(BF16_FORM);
    let dev = spark_dev().pinned(bf.clone());
    fn find(p: &Plan) -> &Step {
        p.steps
            .iter()
            .find(|s| s.kernel.name() == "conv_span_cuda_bf16")
            .unwrap()
    }
    for (mode, want) in [
        (0u8, "cc_span64_bf16_s_v8_io"),
        (1, "cc_span64_bf16_s_v8_io"),
        (2, "cc_span64_bf16_s_v8_rms_io"),
    ] {
        let p = lo(&v8_graph(7680, 4096, 4, mode), 4, 4096, false, &dev);
        let st = find(&p);
        let (e, t) = cuda_src(st.kernel.source());
        assert!(e == want && t.contains("#define CC_VEC8 1"));
        let ls = st.kernel.launches(st);
        assert!(ls.len() == 2);
        assert!(matches!(
            ls[0].shape,
            Shape::Grid {
                across: 960,
                threads: 64,
                ..
            }
        ));
        assert!(matches!(
            ls[1].shape,
            Shape::Grid {
                across: 60,
                threads: 64,
                ..
            }
        ));
    }
    // Larger prefill scales macro-tile rows to 128.
    let p32k = lo(&v8_graph(7680, 32768, 4, 1), 4, 32768, false, &dev);
    let s32k = find(&p32k);
    assert!(matches!(
        s32k.kernel.launches(s32k)[0].shape,
        Shape::Grid {
            across: 3840,
            threads: 64,
            ..
        }
    ));
    // Custom rtile disables adaptive macro-tile scaling.
    let mut cd = dev.clone();
    cd.knobs.parse("conv_span_cuda:rtile=32").unwrap();
    let pc = lo(&v8_graph(7680, 4096, 4, 1), 4, 4096, false, &cd);
    let sc = find(&pc);
    assert_eq!(
        cuda_src(sc.kernel.source()).0,
        "cc_span64_bf16_s_w2_r32_v8_io"
    );
    assert!(matches!(
        sc.kernel.launches(sc)[0].shape,
        Shape::Grid {
            across: 1920,
            threads: 64,
            ..
        }
    ));
    // Non-multiple-of-8 widths fall back cleanly to vec4.
    let p12 = lo(&v8_graph(12, 512, 4, 1), 4, 80, false, &dev);
    let (e12, t12) = cuda_src(find(&p12).kernel.source());
    assert!(e12 == "cc_span64_bf16_s_io" && !t12.contains("#define CC_VEC8 1"));
    // Peek and commit twins preserve vec8 grid geometry.
    let pk = lo(&v8_graph(7680, 4096, 4, 1), 4, 4096, true, &dev);
    let ps = find(&pk);
    let cs = &pk.steps[pk.commit().start];
    assert!(pk.promotes == 0);
    assert!(matches!(
        ps.kernel.launches(ps)[0].shape,
        Shape::Grid {
            across: 960,
            threads: 64,
            ..
        }
    ));
    assert!(matches!(
        cs.kernel.launches(cs)[0].shape,
        Shape::Grid {
            across: 60,
            threads: 64,
            ..
        }
    ));
    check_v8_gpu(bf);
}
