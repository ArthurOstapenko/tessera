//! Lowering selection and CUDA GPU parity tests for fused `norm_gate_cuda`.

use tessera_cuda_kernels as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::{
    Act, Bf16, DType, DType::Bf16 as B, DType::F32 as F, Dim, DimExpr, DimName::Rows, Graph, Op,
    PathSeg, Row, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored, named};
use tessera_lower::{Device, Limits, Pins, Plan, Platform, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Norm, Port, Role};

const RULE: &str = "norm_gate_cuda";
const PROBES: [u32; 8] = [
    0x3f808000, 0x3f818000, 0xbf808000, 0xbf818000, 0x7f7f0000, 0x7f7fc000, 0xff7fc000, 0,
];

// Flags: swap_mul(1), reshape_z(2), expose_norm(4).
fn ng_graph(h: u64, w: u64, act: Act, eps: f32, dt: DType, fl: u8) -> Graph {
    let (m, r) = (
        Model::new(vec![Dim::bounded(Rows, 2048)]),
        DimExpr::from(Rows),
    );
    let x_sh = vec![r.clone(), h.into(), w.into()];
    let z_sh = if fl & 2 != 0 {
        vec![r.clone(), (h * w).into()]
    } else {
        x_sh.clone()
    };
    let w_ty = TensorType::new(vec![w.into()], dt);
    let wt = Norm::of(m.weight(&[PathSeg::Field("norm".into())], w_ty));
    let p = |sh| Port {
        role: Role::Logits,
        ty: TensorType::new(sh, dt),
    };
    let [x, z_in] = m.entry(EntryKind::Forward, [p(x_sh), p(z_sh)]);
    let normed = x.rms_norm(&wt, eps);
    let z = if fl & 2 != 0 {
        z_in.reshape(vec![r, h.into(), w.into()])
    } else {
        z_in
    };
    let gate = z.act(act);
    let out = if fl & 1 != 0 {
        gate.mul(&normed)
    } else {
        normed.mul(&gate)
    };
    let l = Role::Logits;
    if fl & 4 != 0 {
        m.finish([(l, &out), (l, &normed)])
    } else {
        m.finish([(l, &out)])
    }
}

fn f32s(t: &Tensor) -> Vec<f32> {
    t.view().to_f32().unwrap()
}
fn mk(sh: Vec<usize>, dt: DType, vals: Vec<f32>) -> Tensor {
    if dt != B {
        return Tensor::f32(sh, vals);
    }
    let bs = vals.into_iter().flat_map(|v| Bf16::from(v).0.to_le_bytes());
    Tensor::from_bytes(sh, B, &bs.collect::<Vec<_>>())
}
fn run1(p: Plan, s: &Settings, t: &[&Tensor; 3]) -> Option<Tensor> {
    let mut r = open(p, s).ok()?;
    r.load(0, t[0].view()).unwrap();
    Some(r.run(&[t[1].view(), t[2].view()]).unwrap().remove(0))
}

#[test]
fn norm_gate_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let (sg, sl) = (Act::Sigmoid, Act::Silu);
    let cases = [
        (1u64, 48u64, 128u64, sg, F, false, false, 2u8, 101u64),
        (1, 48, 128, sg, F, true, false, 2, 102),
        (1, 48, 128, sl, F, false, false, 1, 103),
        (8, 48, 128, sg, F, true, false, 2, 105),
        (2, 6, 256, sg, F, false, false, 0, 106),
        (1, 48, 128, sg, B, true, true, 2, 201),
        (8, 48, 128, sg, B, true, true, 2, 202),
        (1, 48, 128, sl, B, true, true, 3, 203),
        (2, 6, 64, sl, B, true, true, 1, 204),
        (2, 6, 256, sg, B, true, true, 0, 205),
        (1, 24, 128, sg, F, true, true, 2, 301),
        (8, 48, 128, sl, B, false, false, 1, 302),
    ];
    let fo = |b| -> &'static dyn Stored { if b { BF16_FORM } else { F32_FORM } };
    for (r, h, w, act, dt, wb, ob, fl, seed) in cases {
        let bf = dt == B;
        let bits = u8::from(bf) | (u8::from(wb) << 1) | (u8::from(bf) << 2) | (u8::from(ob) << 3);
        let (wk, sf) = match bits {
            0 => (RULE, "f32"),
            2 => ("norm_gate_cuda_wbf16", "wbf16"),
            15 => ("norm_gate_cuda_bf16", "bf16"),
            _ => ("norm_gate_cuda_mixed", "mixed"),
        };
        let we = format!("ng_w{}_{sf}", if r * h > 256 { 4 } else { 1 });
        let (wf, of, af) = (fo(wb), fo(ob), fo(bf || ob));
        let gr = ng_graph(h, w, act, 1e-6, dt, fl);
        let pins = Pins::default().activations(af).outputs(of).pin("norm", wf);
        let dev = Device::guess(&s).pinned(pins);
        let pl = lower(&gr, 0, &[(Rows, r)], &dev).unwrap();
        let st = &pl.steps[0];
        assert_eq!((pl.steps.len(), st.rule, st.kernel.name()), (1, RULE, wk));
        assert_eq!(st.kernel.entry().as_ref(), we);
        let (mut rng, len) = (Noise(seed), (r * h * w) as usize);
        let xv: Vec<f32> = (0..len).map(|_| rng.draw() * 1.5).collect();
        let zv: Vec<f32> = (0..len).map(|_| rng.draw() * 2.5).collect();
        let wr: Vec<f32> = (0..w as usize).map(|_| rng.draw()).collect();
        let wt = mk(vec![w as usize], dt, wf.roundtrip(&wr));
        let xs = vec![r as usize, h as usize, w as usize];
        let zs = if fl & 2 != 0 {
            vec![r as usize, (h * w) as usize]
        } else {
            xs.clone()
        };
        let (xi, zi) = (mk(xs, dt, xv), mk(zs, dt, zv));
        let Some(gpu) = run1(pl, &s, &[&wt, &xi, &zi]) else {
            return;
        };
        let ft = |t: &Tensor| Tensor::f32(t.shape.to_vec(), f32s(t));
        let grf = ng_graph(h, w, act, 1e-6, F, fl);
        let rv = f32s(&run(&grf, &[ft(&wt)], 0, &[ft(&xi), ft(&zi)]).unwrap()[0]);
        let (gv, bio) = (f32s(&gpu), bf || ob);
        let (ta, tc) = [(1e-5, 0.999999), (2e-2, 0.9999)][usize::from(bio)];
        assert!(max_abs_diff(&rv, &gv) <= ta && cosine_f32(&rv, &gv) >= tc);
        if bio {
            let po = lower(&gr, 0, &[(Rows, r)], &dev.without(wk)).unwrap();
            assert!(po.steps.iter().all(|st| st.rule != RULE));
            let ov = f32s(&run1(po, &s, &[&wt, &xi, &zi]).unwrap());
            assert!(max_abs_diff(&ov, &gv) <= 3e-2 && cosine_f32(&ov, &gv) >= 0.9999);
        }
    }
    // BF16 RNE tie-to-even and saturation probes.
    let pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    let dev = Device::guess(&s).pinned(pins.pin("norm", F32_FORM));
    let pl = lower(&ng_graph(1, 128, sg, 0.0, F, 0), 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(pl.steps[0].kernel.entry().as_ref(), "ng_w1_mixed");
    let wv: Vec<f32> = (0..128).map(|i| f32::from_bits(PROBES[i % 8])).collect();
    let wt = Tensor::f32(vec![128], wv.clone());
    let xi = Tensor::f32(vec![1, 1, 128], vec![1.0; 128]);
    let zi = Tensor::f32(vec![1, 1, 128], vec![100.0; 128]);
    let got = f32s(&run1(pl, &s, &[&wt, &xi, &zi]).unwrap());
    for (&gv, &w) in got.iter().zip(&wv) {
        assert_eq!(gv.to_bits(), u32::from(Bf16::from(w).0) << 16);
    }
    // Extreme magnitude, subnormal, large weight, NaN, and +inf stability.
    let df = Device::guess(&s).pinned(Pins::default().pin("norm", F32_FORM));
    for w in [128u64, 256u64] {
        let wl = w as usize;
        let z0 = Tensor::f32(vec![1, 1, wl], vec![0.0; wl]);
        let go = |eps, xv, wv| -> Vec<f32> {
            let pl = lower(&ng_graph(1, w, sg, eps, F, 0), 0, &[(Rows, 1)], &df).unwrap();
            assert_eq!((pl.steps.len(), pl.steps[0].rule), (1, RULE));
            let (wt, xt) = (Tensor::f32(vec![wl], wv), Tensor::f32(vec![1, 1, wl], xv));
            f32s(&run1(pl, &s, &[&wt, &xt, &z0]).unwrap())
        };
        for &(sc, eps) in &[(1e20, 1e-6), (3e38, 1e-6), (1e-22, 0.0), (1e-20, 0.0)] {
            let g = go(eps, vec![sc; wl], vec![1.0; wl]);
            assert!(g.iter().all(|v| v.is_finite() && (*v - 0.5).abs() < 1e-5));
        }
        let lw = go(1e-6, vec![0.5; wl], vec![3e38; wl]);
        assert!(
            lw.iter()
                .all(|v| v.is_finite() && (*v - 1.5e38).abs() < 1.5e33)
        );
        let (mut xn, mut xi) = (vec![1.0; wl], vec![1.0; wl]);
        (xn[wl - 7], xi[17]) = (f32::NAN, f32::INFINITY);
        assert!(go(1e-6, xn, vec![1.0; wl]).iter().all(|v| v.is_nan()));
        let gi = go(1e-6, xi, vec![1.0; wl]);
        assert!(gi[17].is_nan() && gi.iter().enumerate().all(|(i, &v)| i == 17 || v == 0.0));
    }
}

#[test]
fn norm_gate_reject_guards() {
    let mut plat = Platform::assumed(Limits::assumed());
    (plat.backend, plat.arch) = ("cuda".into(), "sm_120".into());
    let md = |p| {
        Device::stored(plat.clone(), &Settings::default())
            .unwrap()
            .pinned(p)
    };
    let db = md(Pins::default().pin("norm", BF16_FORM));
    let g_ok = ng_graph(48, 128, Act::Sigmoid, 1e-6, F, 0);
    let rej = |g: &Graph, d: &Device| {
        let p = lower(g, 0, &[(Rows, 1)], d).unwrap();
        assert!(p.steps.iter().all(|s| s.rule != RULE));
    };
    // Reject exposed root, fp8/f16 pins, and negative or NaN eps.
    let fp8 = Pins::default().activations(FP8_FORM).pin("norm", BF16_FORM);
    let f16 = Pins::default().pin("norm", named("f16").unwrap());
    rej(&ng_graph(48, 128, Act::Sigmoid, 1e-6, F, 4), &db);
    rej(&g_ok, &md(fp8));
    rej(&g_ok, &md(f16));
    for bad in [-1e-6f32, f32::NAN] {
        let mut ge = g_ok.clone();
        for n in &mut ge.nodes {
            if matches!(n.op, Op::Row(Row(ref s)) if matches!(s[..], [Stage::RmsNorm { .. }])) {
                n.op = Op::Row(Row(vec![Stage::RmsNorm { eps: bad }]));
            }
        }
        rej(&ge, &db);
    }
}
