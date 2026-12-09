//! Lowering and CUDA parity tests for SiTU fusion.

mod common;

use common::{exec, live_runs, step_entry, step_text, to_f32, typed};
use tessera_cuda_kernels::{PLAIN_BODIES, SITU_BODIES};
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load, named};
use tessera_lower::{Device, Pins, Platform, lower};
use tessera_registry::Knobs;
use tessera_testkit::{Noise, weights_with};
use tessera_trace::{Linear, Model, Port, Role};

fn port(shape: Vec<DimExpr>, dt: DType) -> Port {
    let ty = TensorType::new(shape, dt);
    Port {
        role: Role::Logits,
        ty,
    }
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
    if act_bf16 {
        (DType::Bf16, p.activations(BF16_FORM).outputs(BF16_FORM))
    } else {
        (DType::F32, p)
    }
}

fn rt_weights(g: &Graph, rng: &mut Noise, form: &dyn Load, dt: DType) -> Vec<Tensor> {
    let ws = weights_with(g, rng, |_| (0.0, 0.15));
    ws.iter()
        .map(|t| typed(t.shape.to_vec(), dt, form.roundtrip(&to_f32(t))))
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{tag}[{i}]: {a}");
        } else if b.is_infinite() {
            assert_eq!(a, b, "{tag}[{i}]");
        } else {
            let err = (a - b).abs() / b.abs().max(1.0);
            assert!(a.is_finite() && err <= tol, "{tag}[{i}]: {a} vs {b}");
        }
    }
}

#[test]
fn situ_selection() {
    let gb10 = Platform::preset("cuda", "sm_121").unwrap();
    let cases = [
        (7168, 1024, 4.0, 25.0, false, 1),
        (7168, 1024, 4.0, 25.0, false, 2),
        (7168, 1024, 4.0, 25.0, false, 4),
        (7168, 1024, 4.0, 25.0, false, 8),
        (512, 33, 1.0, 25.0, false, 3),
        (512, 33, 1.0, 0.0, true, 5),
        (576, 33, 4.0, 0.0, true, 3),
        (96, 17, 4.0, 25.0, false, 5),
    ];
    for name in ["mxfp8", "bf16", "int4_g32"] {
        let form = named(name).unwrap();
        let want = format!("shared_situ_cuda_{name}");
        for bf16 in [false, true] {
            let (dt, pins) = pins_for(form, bf16);
            let dev = Device::default().on(gb10.clone()).pinned(pins);
            for (k, n, beta, lb, split, rows) in cases {
                let g = situ_graph(k, n, beta, lb, split, false, dt);
                let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
                assert_eq!(
                    (p.steps.len(), p.steps[0].kernel.name()),
                    (1, want.as_str())
                );
                if name == "mxfp8" && k % 512 == 0 {
                    assert_eq!(step_entry(&p.steps[0]).contains("_b_m"), bf16);
                    assert!(step_text(&p.steps[0]).starts_with("#define SMLP_EVICT 1\n"));
                }
            }
            let g_exp = situ_graph(512, 64, 4.0, 25.0, false, true, dt);
            let p_exp = lower(&g_exp, 0, &[(Rows, 1)], &dev).unwrap();
            assert!(p_exp.steps.iter().all(|s| s.kernel.name() != want));
            if name == "mxfp8" {
                let g_dn = down_add_graph(512, 128, dt);
                let p_dn = lower(&g_dn, 0, &[(Rows, 1)], &dev).unwrap();
                let s = &p_dn.steps[1];
                assert_eq!(
                    (p_dn.steps.len(), s.kernel.name()),
                    (2, "shared_down_add_cuda_mxfp8")
                );
                assert_eq!(step_entry(s).ends_with("_b"), bf16);
            }
        }
    }
    let g = situ_graph(7168, 1024, 4.0, 25.0, false, false, DType::F32);
    for (cap, rows) in [(0, 1u64), (4, 8)] {
        let mut dev = Device::default()
            .on(gb10.clone())
            .pinned(Pins::all(named("mxfp8").unwrap()));
        dev.knobs = Knobs::default();
        dev.knobs.set("shared_situ_cuda:max_rows", cap).unwrap();
        let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert!(
            p.steps
                .iter()
                .all(|s| !s.kernel.name().starts_with("shared_situ"))
        );
    }
}

#[test]
fn situ_parity() {
    let Some(s) = live_runs(Backend::Cuda) else {
        return;
    };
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
    for name in ["mxfp8", "bf16", "int4_g32"] {
        let form = named(name).unwrap();
        for bf16 in [false, true] {
            let (dt, pins) = pins_for(form, bf16);
            let dev = Device::guess(&s).pinned(pins);
            let mut off = dev.clone();
            off.knobs.set("shared_situ_cuda:max_rows", 0).unwrap();
            for (m, n, k, beta, lb, split) in cases {
                let g = situ_graph(k, n, beta, lb, split, false, dt);
                let ws = rt_weights(&g, &mut rng, form, dt);
                let mut xv: Vec<f32> = (0..(m * k) as usize)
                    .map(|i| ((i % 29) as f32 - 14.0) * 0.25)
                    .collect();
                if m == 1 && k == 32 {
                    (xv[0], xv[1]) = (30.0, -30.0);
                }
                let x = typed(vec![m as usize, k as usize], dt, xv);
                let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                assert_eq!(plan.steps.len(), 1);
                assert!(plan.steps[0].kernel.name().starts_with("shared_situ_cuda_"));
                let got = exec(plan, &ws, std::slice::from_ref(&x), &s);
                let ref_p = lower(&g, 0, &[(Rows, m)], &off).unwrap();
                let want = exec(ref_p, &ws, &[x], &s);
                let tol = if bf16 { 2e-2 } else { 2e-4 };
                assert_close(&to_f32(&got[0]), &to_f32(&want[0]), tol, name);
            }
        }
    }
    let mx = named("mxfp8").unwrap();
    let dev = Device::guess(&s).pinned(Pins::all(mx));
    let mut off = dev.clone();
    off.knobs.set("shared_situ_cuda:max_rows", 0).unwrap();
    // Saturation, Inf, NaN, and aligned large-x/small-scale finite range.
    let g_e = situ_graph(512, 4, 4.0, 0.0, false, false, DType::F32);
    let (mut wg, mut wu, mut xv) = (vec![0.0; 2048], vec![0.0; 2048], vec![0.0; 2048]);
    for r in 0..3 {
        (wg[r * 512], wu[r * 512]) = (1.0, 1.0);
    }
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
    let Some(s) = live_runs(Backend::Cuda) else {
        return;
    };
    let mut rng = Noise(0x00D0_A031_u64);
    let form = named("mxfp8").unwrap();
    let widen = |xs: &[Tensor]| -> Vec<Tensor> {
        xs.iter()
            .map(|t| Tensor::f32(t.shape.to_vec(), to_f32(t)))
            .collect()
    };
    for bf16 in [false, true] {
        let (dt, pins) = pins_for(form, bf16);
        let dev = Device::guess(&s).pinned(pins);
        for (n, k) in [(1, 32), (17, 96), (33, 512), (128, 1024), (7168, 1024)] {
            let g = down_add_graph(k, n, dt);
            let ws = rt_weights(&g, &mut rng, form, dt);
            let hv = (0..32).map(|i| (i as f32 * 0.29).cos()).collect();
            let rv = (0..n as usize).map(|i| (i as f32 * 0.53).sin()).collect();
            let ins = [
                typed(vec![1, 32], dt, hv),
                typed(vec![1, n as usize], dt, rv),
            ];
            let g_ref = down_add_graph(k, n, DType::F32);
            let want = run(&g_ref, &widen(&ws), 0, &widen(&ins)).unwrap();
            let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
            let step = &plan.steps[1];
            assert_eq!(
                (plan.steps.len(), step.kernel.name()),
                (2, "shared_down_add_cuda_mxfp8")
            );
            if k % 512 == 0 {
                assert_eq!(step_entry(step).ends_with("_b"), bf16);
            }
            let got = exec(plan, &ws, &ins, &s);
            let tol = if bf16 { 5e-2 } else { 2e-4 };
            assert_close(&to_f32(&got[0]), &to_f32(&want[0]), tol, "down_add");
        }
    }
    // Check BF16 matmul-boundary rounding: round_bf16(1 + 2^-8) + (-1) == 0.
    let (dt, pins) = pins_for(form, true);
    let dev = Device::guess(&s).pinned(pins);
    let g = down_add_graph(32, 1, dt);
    let (mut wg, mut wu) = (vec![0.0; 1024], vec![0.0; 1024]);
    let (mut wd, mut hv) = (vec![0.0; 32], vec![0.0; 32]);
    (wg[0], wg[32], wu[1], wu[33]) = (1.0, 1.0, 1.0, 2f32.powi(-8));
    (wd[0], wd[1], hv[0], hv[1]) = (1.0, 1.0, 20.0, 1.0);
    let ws = [
        typed(vec![32, 32], dt, form.roundtrip(&wg)),
        typed(vec![32, 32], dt, form.roundtrip(&wu)),
        typed(vec![1, 32], dt, form.roundtrip(&wd)),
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
