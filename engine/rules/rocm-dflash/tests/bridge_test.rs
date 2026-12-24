//! ROCm lowering and live parity for fused DFlash bridge.

use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3, Load, named};
use tessera_lower::module::{bare_bounds, faults};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, Source, knob_faults, lower};
use tessera_rocm_dflash::{ENTRIES, RULE};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights_with, x_pair};
use tessera_trace::{EntryKind, Linear, Model, Norm, Port, Role, Tensor, Vector};

fn with_cfg(mut d: Device, base: &'static dyn Load, qn: &str, spec: &str) -> Device {
    let mut pins = Pins::all(base).activations(base).outputs(base);
    if !qn.is_empty() {
        pins = pins.pin("head", named(qn).unwrap());
    }
    if !spec.is_empty() {
        d.knobs.parse(spec).unwrap();
    }
    d.pinned(pins).with_compute(Compute::Bf16)
}

fn rocm_src(plan: &Plan, name: &str) -> (&'static str, &'static str) {
    for step in &plan.steps {
        if step.kernel.name() == name
            && let Source::Fixed { text, entry, .. } = step.kernel.source()
        {
            return (text[Backend::Rocm], entry);
        }
    }
    panic!("missing step {name}");
}

fn run_gpu(plan: Plan, wts: &[IT], ins: &[IT], cfg: &Settings) -> Vec<f32> {
    let mut r = open(plan, cfg).unwrap();
    for (i, w) in wts.iter().enumerate() {
        r.load(i as u32, w.view()).unwrap();
    }
    let vs: Vec<_> = ins.iter().map(IT::view).collect();
    r.run(&vs).unwrap()[0].view().to_f32().unwrap()
}

fn full_bridge([b, k, w, h, v]: [u64; 5], dt: DType) -> Graph {
    let de = |d: &[u64]| d.iter().map(|&x| DimExpr::from(x)).collect::<Vec<_>>();
    let ty = |d: &[u64], t| TensorType::new(de(d), t);
    let pt = |d: &[u64], t| Port {
        role: Role::Tokens,
        ty: ty(d, t),
    };
    let wt = |m: &Model, s: &str, d: &[u64]| m.weight(&[PathSeg::Field(s.into())], ty(d, dt));
    let rs = |t: &Tensor, d: &[u64]| t.reshape(de(d));
    let j1 = |a: &Tensor, c: &Tensor| {
        let p = |x: &Tensor| x.permute(&[0, 2, 1]);
        p(&p(a).concat(&p(c)))
    };
    let sl = |t: &Tensor, [p, n, d]: [u64; 3], s: u64| {
        rs(&rs(t, &[p, n, d]).slice(1, s, n - 1), &[n - 1, d])
    };
    let tk =
        |t: &Tensor, [p, n, c, d]: [u64; 4]| rs(&sl(t, [p, n, d], 1), &[n - 1, 1, d]).expand(1, c);
    let gm = |a: &Tensor, c: &Tensor, bi: &Vector, vv: &Tensor| {
        a.add(c).add_vector(bi).act(Act::Sigmoid).mul(vv)
    };
    let (n, d3, u) = (b - 1, [1, b, w], DType::U32);
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, h)]);
    let p = [pt(&[b, h], dt), pt(&[b], u), pt(&[n * k], u)];
    let [cur, bt, ca] = m.entry(EntryKind::Forward, p);
    let (cb, hd) = (wt(&m, "cb", &[v, w]), wt(&m, "head", &[v, h]));
    let lin = |s: &str, d: &[u64]| Linear::of(wt(&m, s, d));
    let (gw, sw, vw) = (lin("gw", &[w, w]), lin("sw", &[w, w]), lin("vw", &[w, w]));
    let (rw, lw) = (lin("rw", &[w, h]), lin("lw", &[h, w]));
    let (bi, nw) = (Vector::of(wt(&m, "b", &[w])), Norm::of(wt(&m, "nw", &[h])));
    let norm = cur.rms(1e-5);
    let rms = rs(&cur.mul(&norm).mean(1), &[b, 1]);
    let a0 = rs(&cb.gather(&bt), &d3).slice(1, 0u64, 1u64);
    let pr = rs(&norm.matmul(&rw).rms(1e-6), &d3);
    let codes = rs(&j1(&a0.scale(0.5), &pr.slice(1, 1u64, n)), &[b, w]);
    let (q, s, vv) = (codes.matmul(&gw), codes.matmul(&sw), codes.matmul(&vw));
    let dl = gm(&sl(&q, d3, 1), &sl(&s, d3, 0), &bi, &sl(&vv, d3, 0)).matmul(&lw);
    let r3 = rs(&cur, &[1, b, h]);
    let tl = rs(&r3.slice(1, 1u64, n), &[n, h]).add(&sl(&rms, [1, b, 1], 1).expand(1, h).mul(&dl));
    let out0 = rs(&j1(&r3.slice(1, 0u64, 1u64), &rs(&tl, &[1, n, h])), &[b, h]);
    let a0p = rs(&cb.gather(&bt), &d3).slice(1, 0u64, 1u64);
    let rh = rs(&cb.gather(&ca), &[1, n, k * w]).slice(1, 0u64, n - 1);
    let pred = rs(&j1(&rs(&a0p.expand(1, k), &[1, 1, k * w]), &rh), &[n, k, w]).scale(0.5);
    let ps = pred.matmul(&sw);
    let rdl = gm(&tk(&q, [1, b, k, w]), &ps, &bi, &pred.matmul(&vw)).matmul(&lw);
    let tr = tk(&rms, [1, b, k, 1]).expand(2, h).mul(&rdl);
    let rn = tk(&out0, [1, b, k, h]).add(&tr).rms_norm(&nw, 1e-5);
    let sc = rn.matmul_rows(&rs(&hd.gather(&ca), &[n, k, h]));
    m.finish([(Role::Logits, &sc.add(&pred.matmul_rows(&ps)))])
}

#[test]
fn rocm_dflash_bridge_lowering() {
    assert!(faults().is_empty() && knob_faults().is_empty());
    assert_eq!(
        bare_bounds(include_str!("../src/dflash_bridge.cu"), Backend::Rocm),
        0
    );
    let dims = [12, 12, 128, 256, 32];
    let gs = [DType::F32, DType::Bf16].map(|d| full_bridge(dims, d));
    let fs: [&'static dyn Load; 2] = [F3, BF];
    let (dot, gdot) = ("rocm_dflash_dot", "rocm_dflash_gather_dot");
    let (dot_tc, gdot_tc) = ("rocm_dflash_dot_tc", "rocm_dflash_gdot_tc");
    let no_tc = "rocm_dflash_bridge:dot_tc=0";
    let on = |a, f, q, s| {
        let p = Platform::preset("rocm", a).unwrap();
        with_cfg(Device::default().on(p), f, q, s)
    };
    for arch in ["gfx1151", "gfx1201", "gfx942"] {
        for i in 0..2 {
            let dev = on(arch, fs[i], "", "");
            let plan = lower(&gs[i], 0, &[], &dev).unwrap();
            let off = ENTRIES.iter().fold(dev, |d, &e| d.without(e));
            let base = lower(&gs[i], 0, &[], &off).unwrap();
            for name in ENTRIES {
                let hit = plan
                    .steps
                    .iter()
                    .any(|s| s.rule == RULE && s.kernel.name() == name);
                assert!(hit, "{arch}: {name}");
            }
            assert!(plan.steps.len() + 15 < base.steps.len());
        }
    }
    let cases = [
        (0, "", "", dot, gdot),
        (1, "", "", dot_tc, gdot_tc),
        (1, "", no_tc, dot, gdot),
        (1, "int4_g32", "", dot_tc, gdot_tc),
        (1, "int4_g32", no_tc, dot, gdot),
        (1, "fp8_g128", "", dot_tc, gdot),
    ];
    for arch in ["gfx1151", "gfx1201"] {
        for (i, qn, spec, wd, wg) in cases {
            let plan = lower(&gs[i], 0, &[], &on(arch, fs[i], qn, spec)).unwrap();
            let no_g = plan
                .steps
                .iter()
                .all(|s| !s.kernel.name().contains("gather_x4"));
            assert!(no_g && (rocm_src(&plan, dot).1, rocm_src(&plan, gdot).1) == (wd, wg));
        }
    }
    let d64 = on("gfx942", BF, "", "rocm_dflash_bridge:rn_warps=32");
    let (src64, e64) = rocm_src(&lower(&gs[1], 0, &[], &d64).unwrap(), gdot);
    assert!(e64 == gdot && src64.contains("#define TESSERA_LANES 64"));

    let mut rng = Noise(918273);
    let wts = weights_with(&gs[0], &mut rng, |_| (0.0, 0.15));
    let (x_f3, x_bf) = x_pair(12, 256, true, &mut rng);
    let bt_v: Vec<u32> = (0..12).map(|i| if i == 4 { 99 } else { i * 2 }).collect();
    let ca_v: Vec<u32> = (0..132).map(|i| if i == 7 { 88 } else { i % 32 }).collect();
    let (bt, ca) = (IT::u32(vec![12], bt_v), IT::u32(vec![132], ca_v));
    let ins_all = [[x_f3, bt.clone(), ca.clone()], [x_bf, bt, ca]];
    assert_eq!(PathSeg::dotted(&gs[0].weights[1].path), "head");
    for cfg in runs() {
        if cfg.gpu() != Some(Backend::Rocm) {
            continue;
        }
        for (i, qn, spec, wd, wg) in cases {
            let dev = with_cfg(Device::guess(&cfg), fs[i], qn, spec);
            let plan = lower(&gs[i], 0, &[], &dev).unwrap();
            if dev.platform.limits.lanes == 32 {
                assert_eq!((rocm_src(&plan, dot).1, rocm_src(&plan, gdot).1), (wd, wg));
            }
            let got = run_gpu(plan, &wts, &ins_all[i], &cfg);
            let mut wr = wts.clone();
            if !qn.is_empty() {
                let raw = named(qn).unwrap().roundtrip(wr[1].floats().unwrap());
                wr[1] = IT::f32(wr[1].shape.to_vec(), raw);
            }
            let ref_out = run(&gs[0], &wr, 0, &ins_all[0]).unwrap();
            let want = ref_out[0].floats().unwrap();
            let (tol, cos0) = [(1e-3, 0.9999), (0.15, 0.995)][i];
            let (diff, cos) = (max_abs_diff(&got, want), cosine_f32(&got, want));
            assert!(got.iter().all(|v| v.is_finite()) && diff <= tol && cos >= cos0);
        }
    }
}
