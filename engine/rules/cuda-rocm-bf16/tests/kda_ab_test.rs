//! Lowering and live CUDA parity tests for `cuda_kda_ab` and `cuda_kda_decay`.
use tessera_cuda_rocm_bf16 as _;
use tessera_graph::{DimName::Rows, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Limits, Pins, Plan, Platform, Settings, Shape};
use tessera_lower::{Source, Step, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill, max_abs_diff, weights_with};
use tessera_trace::{Act, DType, Dim, DimExpr, EntryKind, Linear, Model, PathSeg::Field, Port};
use tessera_trace::{Role, TensorType, Vector, Weights};

fn kda_graph(k: u64, n_fa: u64, h_n: u64, hd: u64, var: u8) -> Graph {
    let (n, m) = (h_n * hd, Model::new(vec![Dim::bounded(Rows, 128)]));
    let ty = TensorType::new(vec![Rows.into(), DimExpr::Const(k)], DType::F32);
    let p = Port {
        role: Role::Tokens,
        ty,
    };
    let h = m.entry_many(EntryKind::Forward, &[p])[0].act(Act::Silu);
    let lin = |s: &str, a: u64, b: u64| {
        Linear::declare(&m, &mut vec![Field(s.into())], &[a.into(), b.into()])
    };
    let vc = |s: &str, a: u64| Vector::declare(&m, &mut vec![Field(s.into())], &[a.into()]);
    let (w_fa, w_fb) = (lin("w_fa", k, n_fa), lin("w_fb", n_fa, n));
    let (w_b, dt_b, a_l) = (lin("w_b", k, h_n), vc("dt_bias", n), vc("a_log", h_n));
    let (fa_s, f_b, bias) = (w_fa.stored(), w_fb.stored(), dt_b.stored());
    let (a, b_s) = (a_l.stored(), w_b.stored());
    let p0 = [("x", &h), ("f_a", fa_s), ("f_b", f_b)];
    let ps = [
        p0[0],
        p0[1],
        p0[2],
        ("dt_bias", bias),
        ("a_log", a),
        ("b", b_s),
    ];
    let [decay, rate] = m.named("kda_ab", &ps, ["decay", "rate"], || {
        let fa = h.matmul(&w_fa);
        let dp = [("x", &fa), ("f_b", f_b), ("dt_bias", bias), ("a_log", a)];
        let [sc] = m.tapped("kda_decay", &dp, ["decay"], || {
            let (fb, bad) = (fa.matmul(&w_fb).add_vector(&dt_b), var == 1);
            let e = a.act(Act::Exp);
            let sh = if bad { [1, h_n] } else { [h_n, 1] };
            let ae = e
                .reshape(sh.map(Into::into).to_vec())
                .expand(u32::from(!bad), hd);
            let s = fb
                .mul(&ae.reshape(vec![n.into()]))
                .act(Act::Sigmoid)
                .scale(-5.0);
            ([s.clone()], vec![("scale", s)], vec![("exp", e)])
        });
        let d = sc.reshape(vec![Rows.into(), h_n.into(), hd.into()]);
        ([d, h.matmul(&w_b).act(Act::Sigmoid)], vec![])
    });
    let r3 = rate.reshape(vec![Rows.into(), h_n.into(), 1u64.into()]);
    let out = decay.add(&r3.expand(2, hd));
    let r2 = if var == 2 {
        rate.add(&h.matmul(&lin("w_b2", k, h_n)).act(Act::Sigmoid))
    } else {
        rate
    };
    m.finish([(Role::Logits, &out), (Role::Logits, &r2)])
}

fn eval_plan(plan: Plan, ws: &[Tensor], x: &Tensor, s: &Settings) -> Vec<Tensor> {
    let mut r = open(plan, s).unwrap();
    for (i, w) in ws.iter().enumerate() {
        r.load(i as u32, w.view()).unwrap();
    }
    r.run(&[x.view()]).unwrap()
}

fn check_parity(g: &Graph, pins: &Pins, rows: u64, tol: f32, et: f32, bfa: bool) {
    let mut noise = Noise(0x4B44_0001 ^ rows);
    let ws = weights_with(g, &mut noise, |_| (0.0, 0.08));
    let x = fill(g, &g.entries[0].inputs[0].ty, &[(Rows, rows)], &mut noise).unwrap();
    let want = run(g, &ws, 0, std::slice::from_ref(&x)).unwrap();
    for settings in runs() {
        let dev = Device::guess(&settings).pinned(pins.clone());
        let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        let is_cuda = dev.platform.backend == "cuda";
        if is_cuda {
            let has = |n| plan.steps.iter().any(|s| s.kernel.name() == n);
            let dec = rows <= 32 || dev.platform.arch.starts_with("sm_12");
            assert!((!dec || has("cuda_kda_decay")) && has("cuda_kda_bfa") == bfa);
        }
        let got = eval_plan(plan, &ws, &x, &settings);
        for (w, o) in want.iter().zip(&got) {
            assert!(max_abs_diff(o.floats().unwrap(), w.floats().unwrap()) < tol);
        }
        if is_cuda {
            let nd = dev.without("cuda_kda_ab").without("cuda_kda_decay");
            let bp = lower(g, 0, &[(Rows, rows)], &nd).unwrap();
            for (b, o) in eval_plan(bp, &ws, &x, &settings).iter().zip(&got) {
                assert!(max_abs_diff(o.floats().unwrap(), b.floats().unwrap()) < et);
            }
        }
    }
}

fn dec_src(p: &Plan) -> (&Step, &'static str, [&'static str; 5]) {
    let s = p
        .steps
        .iter()
        .find(|x| x.kernel.name() == "cuda_kda_decay")
        .unwrap();
    let Source::Fixed { entry, text, .. } = s.kernel.source() else {
        panic!()
    };
    (s, entry, text.0)
}

#[test]
fn kda_ab_parity() {
    let mx = |n| {
        Pins::all(named(n).unwrap())
            .pin("*bias*", BF16_FORM)
            .pin("*a_log*", BF16_FORM)
    };
    let (mx_p, bf_a) = (mx("mxfp8"), Pins::all(BF16_FORM));
    let bf_p = bf_a.clone().activations(BF16_FORM).outputs(F32_FORM);
    let (g_mx, cp) = (kda_graph(256, 160, 5, 32, 0), check_parity);
    for r in [1u64, 4, 8, 12, 20, 40, 72] {
        let et = if r <= 4 { 1e-5 } else { 2e-3 };
        if r <= 20 {
            cp(&g_mx, &mx_p, r, 8e-2, et, r <= 12);
        }
        cp(&g_mx, &bf_p, r, 8e-2, 2e-2, r <= 12);
    }
    for n_fa in [1024u64, 1056] {
        let g_k = kda_graph(256, n_fa, 4, 32, 0);
        for r in [1, 4, 8, 9] {
            cp(&g_k, &mx_p, r, 8e-2, if r <= 4 { 1e-4 } else { 2e-3 }, true);
        }
    }
    let mixed = mx_p.clone().pin("*w_fb*", BF16_FORM).activations(BF16_FORM);
    cp(&g_mx, &mixed, 12, 8e-2, 2e-2, true);
    let mx_bf = mx_p.clone().activations(BF16_FORM).outputs(F32_FORM);
    cp(&g_mx, &mx_bf, 4, 8e-2, 2e-2, true);
    let (sm, g_sm) = (
        |v| kda_graph(128, 16, 3, 16, v),
        kda_graph(128, 16, 3, 16, 0),
    );
    for (r, et) in [(1, 1e-5), (8, 2e-3)] {
        cp(&g_sm, &bf_a, r, 5e-2, et, true);
    }
    let mut cuda = Platform::host(Limits::assumed());
    (cuda.backend, cuda.arch) = ("cuda".into(), "sm_121a".into());
    let mk = |p| Device::default().on(cuda.clone()).pinned(p);
    let lo = |g: &Graph, r: u64, d: &Device| lower(g, 0, &[(Rows, r)], d).unwrap();
    let (dev, d_fp8, d_i8) = (mk(bf_a), mk(mx_p.clone()), mk(mx("mxint8")));
    let pair = |g: &Graph, r: u64, d: &Device| {
        let s = lo(g, r, d).steps;
        let c = |k| s.iter().filter(|x| x.kernel.name() == k).count();
        (c("cuda_kda_bfa"), c("cuda_kda_decay"))
    };
    let (mut off, mut bad) = (dev.clone(), dev.clone());
    off.knobs.parse("cuda_kda_ab:max_rows=0").unwrap();
    bad.knobs.parse("cuda_kda_decay:warps=8").unwrap();
    bad.knobs.parse("cuda_kda_decay:min_blocks=16").unwrap();
    assert_eq!(pair(&sm(1), 1, &dev), (0, 0));
    assert_eq!(
        pair(&sm(2), 1, &dev.clone().favoring("cuda_kda_ab")),
        (1, 1)
    );
    assert_eq!(
        (pair(&g_sm, 1, &off), pair(&g_sm, 1, &bad)),
        ((0, 1), (0, 0))
    );
    let has = |t: [&str; 5], s: &str| t.iter().any(|x| x.contains(s));
    let dk = |d: &Device, r: u64| {
        let p = lo(&g_mx, r, d);
        let (s, _, t) = dec_src(&p);
        (has(t, "W_I8 1"), s.kernel.load_key())
    };
    for (r, w) in [(1, (1, 1)), (3, (1, 1)), (20, (0, 1))] {
        let ((ai, ki), (af, kf)) = (dk(&d_i8, r), dk(&d_fp8, r));
        assert!(pair(&g_mx, r, &d_i8) == w && ai && !af && ki != kf);
    }
    let mxf = mk(mx("mxint8").pin("*w_fa*", named("mxfp8").unwrap()));
    assert_eq!(pair(&g_mx, 1, &mxf), (0, 1));
    // Check KDA_DEC_K1024 and decay_grid for m=1/4/8/9.
    for (n_fa, wk) in [(1024, true), (1056, false)] {
        let g_k = kda_graph(256, n_fa, 4, 32, 0);
        for (r, gy, sf) in [(1u64, 1, "m1"), (4, 1, "m4"), (8, 1, "m8"), (9, 2, "m8")] {
            let (p, pb) = (lo(&g_k, r, &d_fp8), lo(&g_k, r, &dev));
            let (s, ent, t) = dec_src(&p);
            assert_eq!(has(t, "KDA_DEC_K1024 1"), wk);
            assert_eq!(ent, format!("cuda_kda_dec_mx8_{sf}"));
            // sm_121a misses exact "sm_121", so warps=2.
            assert_eq!(s.kernel.shape(), Some(Shape::grid((128, gy), 64)));
            let ld = s.kernel.load(0).unwrap();
            assert!((ld.trips - (n_fa as f64 / 2048.0).max(0.25)).abs() < 1e-9);
            assert_eq!(ld.flight, if r == 1 { 512.0 } else { 256.0 });
            if r > 1 {
                let wr = r.min(if r <= 4 { 4 } else { 8 }) as f64;
                assert!((ld.trip.loads - (2.125 + 8.0 * wr)).abs() < 1e-9 && ld.trip.held == 96.0);
            }
            assert_eq!(
                dec_src(&pb).0.kernel.shape(),
                Some(Shape::grid((8, gy), 64))
            );
        }
    }
    // Verify BF16 TC entries and fast_exp on sm_121.
    let mut c121 = Platform::host(Limits::assumed());
    (c121.backend, c121.arch, c121.units, c121.bandwidth) =
        ("cuda".into(), "sm_121".into(), 48, 273e9);
    c121.row.as_mut().unwrap().bf16_tile = Some([16, 8, 16]);
    let mk_bf = |pl: Platform, pn: Pins| {
        Device::default()
            .on(pl)
            .pinned(pn)
            .with_compute(Compute::Bf16)
    };
    let bf121 = mk_bf(c121.clone(), bf_p.clone());
    for (r, sf) in [(40, "tc32"), (72, "tc64")] {
        let p = lo(&g_mx, r, &bf121);
        let (_, e, t) = dec_src(&p);
        assert!(e == format!("cuda_kda_dec_bf16_{sf}") && has(t, "KDA_FAST_EXP 1"));
    }
    // On GB10 mxfp8, m=1 wins and m=4,8 lose.
    c121.name = "NVIDIA GB10".into();
    let d_gb = mk_bf(c121, mx_p.activations(BF16_FORM));
    let d_no = d_gb
        .clone()
        .without("cuda_kda_ab")
        .without("cuda_kda_decay");
    let us = |d: &Device, p: &Plan, f: &dyn Fn(&Step) -> bool| {
        d.step_seconds(p, p.steps.iter().find(|s| f(s)).unwrap())
            .unwrap()
            .0
            * 1e6
    };
    for h in [16u64, 32] {
        let (n, gl) = ((h * 64) as usize, kda_graph(2048, 1024, h, 64, 0));
        for (r, win) in [(1u64, true), (4, false), (8, false)] {
            let (p, pn) = (lo(&gl, r, &d_gb), lo(&gl, r, &d_no));
            let dec = us(&d_gb, &p, &|s| s.kernel.name() == "cuda_kda_decay");
            let fb = us(&d_no, &pn, &|s| {
                let z = s.kernel.sizes();
                s.kernel.name().contains("mxfp8") && z.len() >= 3 && z[1] == n && z[2] == 1024
            });
            let map = us(&d_no, &pn, &|s| {
                s.kernel.name() == "map" && s.write.len == r as usize * n
            });
            assert_eq!(dec < fb + map, win, "h={h} r={r}");
        }
    }
    let (g_c, f) = (kda_graph(128, 16, 1, 16, 0), Tensor::f32);
    let (mut xv, mut w0, mut w1) = (vec![0.0; 128], vec![0.0; 16 * 128], vec![0.0; 16 * 16]);
    (xv[0], w0[0], w0[128]) = (1.278, 1.0, 1.0 / 512.0);
    (0..16).for_each(|c| (w1[c * 16], w1[c * 16 + 1]) = (1.0, 1.0));
    let (x, b0, a0) = (f(vec![1, 128], xv), vec![-1.0; 16], vec![1096.0f32.ln()]);
    let ws = [
        f(vec![16, 128], w0),
        f(vec![16, 16], w1),
        f(vec![1, 128], vec![0.0; 128]),
        f(vec![16], b0),
        f(vec![1], a0),
    ];
    for settings in runs() {
        let d = Device::guess(&settings).pinned(bf_p.clone());
        if d.platform.backend != "cuda" {
            continue;
        }
        let p = lo(&g_c, 1, &d);
        assert!(p.steps.iter().any(|s| s.kernel.name() == "cuda_kda_decay"));
        let got = eval_plan(p, &ws, &x, &settings)[0].floats().unwrap()[0];
        let want = 0.5 - 5.0 / (1.0 + (-1096.0f32 / 512.0).exp());
        assert!((got - want).abs() < 0.05, "{got} vs {want}");
    }
}
