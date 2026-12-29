//! Knob, plan-`Rows` and SiTU fusion checks.
mod common;
use common::{assert_close, bad, bf16_io, cuda, exec, freeze, gb10_host, scope, smlp};
use common::{to_f32, tuned, typed};
use tessera_cuda_kernels as _;
use tessera_cuda_mhc as _;
use tessera_cuda_smlp::{PLAIN_BODIES, SITU_BODIES};
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::Rows, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load, named};
use tessera_lower::module::{MODULES, Target};
use tessera_lower::{Device, Pins, Settings, explain, lower};
use tessera_rocm_kernels as _;
use tessera_rule_cases::testing::cuda::{step_entry, step_text};
use tessera_rule_cases::testing::names;
use tessera_testkit::{Noise, graphs::MlpPart, weights_with};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};
#[test]
fn smlp_groups_knobs() {
    let s1 = "min_groups=0,min_groups=17,down_min_groups=0,down_min_groups=17";
    bad("shared_mlp", s1);
    let st = Settings::default();
    let base = Device::stored(gb10_host(), &st).unwrap();
    let dev = base.pinned(Pins::all(BF16_FORM));
    let smlp = |part, wp| freeze(smlp(part, 32, 64, false), 1, wp);
    for i in 0..2 {
        let part = [MlpPart::Swiglu, MlpPart::Down][i];
        let rule = ["shared_swiglu_cuda", "shared_down_scaled_cuda"][i];
        let kn = ["min_groups", "down_min_groups"][i];
        let m = ["SMLP_MIN_GROUPS", "SMLP_DOWN_MIN_GROUPS"][i];
        let kb = format!("shared_mlp:{kn}=16");
        let (ds, os) = (format!("#define {m} 8\n"), format!("#define {m} 16\n"));
        let w = [Some(ds.as_str()), Some(os.as_str())];
        let (gd, ga) = (smlp(part, true), smlp(part, false));
        scope(&dev, rule, &kb, w, [9, 1], [&gd, &ga]);
    }
    let kbs = ["shared_mlp:min_groups=14", "shared_mlp:down_min_groups=15"];
    let db = tuned(&dev, &kbs);
    let rd = explain(&smlp(MlpPart::Down, true), 0, &[(Rows, 1)], &db).unwrap();
    let ok = |k: &tessera_lower::KnobRead| k.name == "down_min_groups" && k.value == Some(15);
    assert!(rd.knobs.iter().any(|k| ok(k) && k.chosen));
    let rs = explain(&smlp(MlpPart::Swiglu, true), 0, &[(Rows, 1)], &db).unwrap();
    assert!(rs.knobs.iter().all(|k| k.name != "down_min_groups"));
    let m = MODULES.iter().find(|m| m.rule == "shared_swiglu_cuda");
    let m = m.unwrap();
    let d_mg = m.defines.iter().find(|d| d.name == "min_groups").unwrap();
    let (rows, chip) = (1, "sm_121");
    let tgt = Target { rows, chip };
    assert_eq!(m.value(d_mg, &db.knobs, &tgt), Some((14, true)));
}
fn port(shape: Vec<DimExpr>, dt: DType) -> Port {
    let (role, ty) = (Role::Logits, TensorType::new(shape, dt));
    Port { role, ty }
}
fn situ_inner(
    m: &Model,
    x: &tessera_trace::Tensor,
    dims: [u64; 2],
    beta: f32,
    lb: f32,
    [split, named]: [bool; 2],
    dt: DType,
) -> (tessera_trace::Tensor, tessera_trace::Tensor) {
    let [k, n] = dims;
    let w_ty = TensorType::new(vec![n.into(), k.into()], dt);
    let wg = Linear::of(m.weight(&[PathSeg::Field("wg".into())], w_ty.clone()));
    let wu = Linear::of(m.weight(&[PathSeg::Field("wu".into())], w_ty));
    let name = if lb > 0.0 { "situ" } else { "situ_plain" };
    let ports = [("x", x), ("gate", wg.stored()), ("up", wu.stored())];
    let mut gate_out = None;
    let mut body = || {
        let (gate, up) = (x.matmul(&wg), x.matmul(&wu));
        let g_inv = gate.scale(1.0 / beta);
        let (g_half, half) = if split {
            let full = g_inv.act(Act::Tanh).scale(beta);
            (full.clone(), full.scale(0.5))
        } else {
            let half = g_inv.act(Act::Tanh).scale(0.5 * beta);
            (half.clone(), half)
        };
        let g = half.add(&half.mul(&gate.scale(0.5).act(Act::Tanh)));
        let mut values = vec![("g_inv", g_inv), ("g_half", g_half)];
        let mut taps = vec![("gate", gate.clone()), ("up", up.clone()), ("half", half)];
        let u = if lb > 0.0 {
            let u_inv = up.scale(1.0 / lb);
            let u = u_inv.act(Act::Tanh).scale(lb);
            values.extend([("u_inv", u_inv), ("u_cap", u.clone())]);
            taps.push(("cap", u.clone()));
            u
        } else {
            up
        };
        gate_out = Some(gate);
        ([g.mul(&u)], values, taps)
    };
    // An exposed gate leaves the site unnamed.
    let [y] = if named {
        m.tapped(name, &ports, ["y"], body)
    } else {
        body().0
    };
    (y, gate_out.unwrap())
}
fn situ_graph(k: u64, n: u64, beta: f32, lb: f32, split: bool, expose: bool, dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let [x] = m.entry(EntryKind::Forward, [port(vec![Rows.into(), k.into()], dt)]);
    let (out, gate) = situ_inner(&m, &x, [k, n], beta, lb, [split, !expose], dt);
    if expose {
        m.finish([(Role::Logits, &out), (Role::Logits, &gate)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}
fn down_add_graph(k: u64, n: u64, dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let ph = port(vec![Rows.into(), 32u64.into()], dt);
    let pr = port(vec![Rows.into(), n.into()], dt);
    let [h, res] = m.entry(EntryKind::Forward, [ph, pr]);
    let (inner, _) = situ_inner(&m, &h, [32, k], 1.0, 0.0, [false, true], dt);
    let w_ty = TensorType::new(vec![n.into(), k.into()], dt);
    let w = Linear::of(m.weight(&[PathSeg::Field("wd".into())], w_ty));
    m.finish([(Role::Logits, &res.add(&inner.matmul(&w)))])
}
fn pins_for(form: &'static dyn Load, act_bf16: bool) -> (DType, Pins) {
    let p = Pins::all(form);
    match act_bf16 {
        true => (DType::Bf16, bf16_io(p)),
        false => (DType::F32, p),
    }
}
fn rt_weights(g: &Graph, rng: &mut Noise, form: &dyn Load, dt: DType) -> Vec<Tensor> {
    let ws = weights_with(g, rng, |_| (0.0, 0.15));
    ws.iter()
        .map(|t| typed(t.shape.to_vec(), dt, form.roundtrip(&to_f32(t))))
        .collect()
}
#[test]
fn situ_selection() {
    let gb10 = Platform::preset("cuda", "sm_121").unwrap();
    let wide = [1, 2, 4, 8].map(|rows| (7168, 1024, 4.0, 25.0, false, rows));
    let cases = [
        (512, 33, 1.0, 25.0, false, 3),
        (512, 33, 1.0, 0.0, true, 5),
        (576, 33, 4.0, 0.0, true, 3),
        (96, 17, 4.0, 25.0, false, 5),
    ];
    let mut keys = Vec::new();
    for name in ["mxfp8", "mxint8", "bf16", "int4_g32"] {
        let (form, want) = (named(name).unwrap(), format!("shared_situ_cuda_{name}"));
        for bf16 in [false, true] {
            let (dt, pins) = pins_for(form, bf16);
            let dev = Device::default().on(gb10.clone()).pinned(pins);
            let mut ks = None;
            for (k, n, beta, lb, split, rows) in wide.into_iter().chain(cases) {
                let g = situ_graph(k, n, beta, lb, split, false, dt);
                let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
                assert_eq!(names(&p), [want.as_str()]);
                let txt = step_text(&p.steps[0]);
                if matches!(name, "mxfp8" | "mxint8") && k % 512 == 0 {
                    assert_eq!(step_entry(&p.steps[0]).contains("_b_m"), bf16);
                    assert!(txt.starts_with("#define SMLP_EVICT 1\n"));
                }
                assert_eq!(txt.contains("#define W_I8 1\n"), name == "mxint8");
                ks = p.steps[0].kernel.load_key();
            }
            let g_exp = situ_graph(512, 64, 4.0, 25.0, false, true, dt);
            let p_exp = lower(&g_exp, 0, &[(Rows, 1)], &dev).unwrap();
            assert!(p_exp.steps.iter().all(|s| s.kernel.name() != want));
            if matches!(name, "mxfp8" | "mxint8") {
                let wn = format!("shared_down_add_cuda_{name}");
                let g_dn = down_add_graph(512, 128, dt);
                for rows in [1, 2, 4, 8] {
                    let p_dn = lower(&g_dn, 0, &[(Rows, rows)], &dev).unwrap();
                    let s1 = &p_dn.steps[1];
                    assert_eq!(names(&p_dn)[1..], [wn.as_str()]);
                    assert_eq!(step_entry(s1).ends_with("_b"), bf16);
                    assert_eq!(step_text(s1).contains("#define W_I8 1\n"), name == "mxint8");
                    (bf16 && rows == 8).then(|| keys.push((ks, s1.kernel.load_key())));
                }
            }
        }
    }
    assert!(keys[0].0 != keys[1].0 && keys[0].1 != keys[1].1);
    let g = situ_graph(7168, 1024, 4.0, 25.0, false, false, DType::F32);
    let mx = Pins::all(named("mxfp8").unwrap());
    for (cap, rows) in [(0, 1u64), (4, 8)] {
        let mut dev = Device::default().on(gb10.clone()).pinned(mx.clone());
        dev.knobs.set("shared_situ_cuda:max_rows", cap).unwrap();
        let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert!(names(&p).iter().all(|s| !s.starts_with("shared_situ")));
    }
}
#[test]
fn situ_parity() {
    let Some(s) = cuda() else { return };
    let mut rng = Noise(0x0051_7031_u64);
    let cases = [
        (1u64, 1u64, 32u64, 4.0f32, 25.0f32, false),
        (1, 33, 576, 4.0, 25.0, true),
        (2, 64, 512, 1.0, 0.0, false),
        (3, 33, 512, 1.0, 25.0, true),
        (5, 33, 512, 4.0, 0.0, false),
        (3, 33, 576, 4.0, 0.0, true),
        (8, 33, 512, 4.0, 25.0, false),
    ];
    let mk_i8 = |n, k, dt, o| {
        let v: Vec<_> = (0..n * k)
            .map(|i| [127.0, -128.0, -1.0, 1.0][(i + o) % 4])
            .collect();
        typed(vec![n, k], dt, named("mxint8").unwrap().roundtrip(&v))
    };
    for name in ["mxfp8", "mxint8", "bf16", "int4_g32"] {
        let form = named(name).unwrap();
        for bf16 in [false, true] {
            let (dt, pins) = pins_for(form, bf16);
            let dev = Device::guess(&s).pinned(pins);
            let off = tuned(&dev, &["shared_situ_cuda:max_rows=0"]);
            for (m, n, k, beta, lb, split) in cases {
                let g = situ_graph(k, n, beta, lb, split, false, dt);
                let mut ws = rt_weights(&g, &mut rng, form, dt);
                if name == "mxint8" && (m == 8 || k == 576) {
                    let (nu, ku) = (n as usize, k as usize);
                    ws = vec![mk_i8(nu, ku, dt, 0), mk_i8(nu, ku, dt, 1)];
                }
                let mut xv: Vec<_> = (0..(m * k) as usize)
                    .map(|i| ((i % 29) as f32 - 14.0) * 0.25)
                    .collect();
                if m == 1 && k == 32 {
                    (xv[0], xv[1]) = (30.0, -30.0);
                }
                let x = typed(vec![m as usize, k as usize], dt, xv);
                let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                assert!(matches!(names(&plan)[..], [k] if k.starts_with("shared_situ_cuda_")));
                let got = to_f32(&exec(plan, &ws, std::slice::from_ref(&x), &s)[0]);
                let want =
                    to_f32(&exec(lower(&g, 0, &[(Rows, m)], &off).unwrap(), &ws, &[x], &s)[0]);
                assert!(got.iter().all(|v| v.is_finite()));
                assert_close(&got, &want, if bf16 { 2e-2 } else { 2e-4 }, name);
            }
        }
    }
    let mx = named("mxfp8").unwrap();
    let dev = Device::guess(&s).pinned(Pins::all(mx));
    let off = tuned(&dev, &["shared_situ_cuda:max_rows=0"]);
    // Saturation, Inf, NaN, and aligned large-x/small-scale finite range.
    let g_e = situ_graph(512, 4, 4.0, 0.0, false, false, DType::F32);
    let (mut wg, mut wu, mut xv) = (vec![0.0; 2048], vec![0.0; 2048], vec![0.0; 2048]);
    (0..3).for_each(|r| (wg[r * 512], wu[r * 512]) = (1.0, 1.0));
    (wg[1536], wu[1536]) = (1.75, 2f32.powi(-8));
    (xv[0], xv[512], xv[1024], xv[1536]) =
        (-40.0, f32::INFINITY, f32::NAN, f32::from_bits(0x7f00_0000));
    let ws = vec![
        Tensor::f32(vec![4, 512], mx.roundtrip(&wg)),
        Tensor::f32(vec![4, 512], mx.roundtrip(&wu)),
    ];
    let xe = Tensor::f32(vec![4, 512], xv);
    let p_on = lower(&g_e, 0, &[(Rows, 4)], &dev).unwrap();
    let p_off = lower(&g_e, 0, &[(Rows, 4)], &off).unwrap();
    let got = to_f32(&exec(p_on, &ws, std::slice::from_ref(&xe), &s)[0]);
    let want = to_f32(&exec(p_off, &ws, &[xe], &s)[0]);
    assert_close(&got, &want, 2e-4, "situ edge");
    assert!(got[15].is_finite(), "aligned finite range");
}
#[test]
fn down_add_parity() {
    let Some(s) = cuda() else { return };
    let mut rng = Noise(0x00D0_A031_u64);
    let w1 = |t: &Tensor| Tensor::f32(t.shape.to_vec(), to_f32(t));
    let widen = |xs: &[Tensor]| xs.iter().map(w1).collect::<Vec<_>>();
    for name in ["mxfp8", "mxint8"] {
        let (form, wn) = (named(name).unwrap(), format!("shared_down_add_cuda_{name}"));
        for bf16 in [false, true] {
            let (dt, pins) = pins_for(form, bf16);
            let dev = Device::guess(&s).pinned(pins);
            for (m, n, k) in [(1, 17, 96), (2, 64, 512), (4, 33, 576), (8, 128, 1024)] {
                let g = down_add_graph(k, n, dt);
                let ws = rt_weights(&g, &mut rng, form, dt);
                let (mu, nu) = (m as usize, n as usize);
                let hv = (0..mu * 32).map(|i| (i as f32 * 0.29).cos()).collect();
                let rv = (0..mu * nu).map(|i| (i as f32 * 0.53).sin()).collect();
                let ins = [typed(vec![mu, 32], dt, hv), typed(vec![mu, nu], dt, rv)];
                let g_ref = down_add_graph(k, n, DType::F32);
                let want = run(&g_ref, &widen(&ws), 0, &widen(&ins)).unwrap();
                let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                assert_eq!(names(&plan)[1..], [wn.as_str()]);
                assert!(k % 512 != 0 || step_entry(&plan.steps[1]).ends_with("_b") == bf16);
                let (got, tol) = (exec(plan, &ws, &ins, &s), if bf16 { 5e-2 } else { 2e-4 });
                assert_close(&to_f32(&got[0]), &to_f32(&want[0]), tol, "down_add");
            }
        }
    }
    // Check BF16 matmul-boundary rounding: round_bf16(1 + 2^-8) + (-1) == 0.
    let (form, dt) = (named("mxfp8").unwrap(), DType::Bf16);
    let dev = Device::guess(&s).pinned(pins_for(form, true).1);
    let (g, mut wg, mut wu) = (down_add_graph(32, 1, dt), vec![0.0; 1024], vec![0.0; 1024]);
    let (mut wd, mut hv) = (vec![0.0; 32], vec![0.0; 32]);
    (wg[0], wg[32], wu[1], wu[33]) = (1.0, 1.0, 1.0, 2f32.powi(-8));
    (wd[0], wd[1], hv[0], hv[1]) = (1.0, 1.0, 20.0, 1.0);
    let t = |sh, v: &[f32]| typed(sh, dt, form.roundtrip(v));
    let ws = [
        t(vec![32, 32], &wg),
        t(vec![32, 32], &wu),
        t(vec![1, 32], &wd),
    ];
    let ins = [
        typed(vec![1, 32], dt, hv),
        typed(vec![1, 1], dt, vec![-1.0]),
    ];
    let got = exec(lower(&g, 0, &[(Rows, 1)], &dev).unwrap(), &ws, &ins, &s);
    assert_eq!(to_f32(&got[0])[0], 0.0, "down_add bf16 mid round");
}
/// Each listed body has a graph in this file.
#[test]
fn situ_bodies() {
    for (lb, bodies) in [(25.0, SITU_BODIES), (0.0, PLAIN_BODIES)] {
        for (split, want) in [false, true].into_iter().zip(bodies) {
            let g = situ_graph(512, 33, 4.0, lb, split, false, DType::F32);
            let named = g.regions.iter().find_map(|r| r.named.as_ref()).unwrap();
            assert_eq!(named.body, want, "linear beta {lb}, split {split}");
        }
    }
}
