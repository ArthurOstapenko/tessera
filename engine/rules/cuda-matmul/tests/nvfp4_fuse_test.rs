//! Lowering and live CUDA parity for fused NVFP4/BF16 tiled packs.

mod common;

use common::{live_cuda, logits_port, make_dev, run_plan, set_bf16_inputs};
use tessera_cuda_matmul as _;
use tessera_device_linear as _;
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::Rows, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Pins, lower};
use tessera_rule_cases::testing::cuda::{assert_close, ref_out};
use tessera_rule_cases::testing::linear::rand_tensor;
use tessera_rule_cases::testing::picked::act_in;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Norm, Role};

fn weighted_rms(
    x: &tessera_trace::Tensor,
    w: &tessera_trace::Tensor,
    eps: f32,
    p1: bool,
) -> tessera_trace::Tensor {
    if !p1 {
        return x.rms_norm(&Norm::of(w.clone()), eps);
    }
    let normed = x.rms(eps);
    normed.add(&normed.mul(w))
}

fn glu_mm_graph(max_m: u64, k: u64, n: u64, sigmoid: bool, reshape_val: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_m)]);
    let g_port = logits_port(TensorType::new(
        vec![DimExpr::from(Rows), k.into()],
        DType::F32,
    ));
    let v_port = if reshape_val {
        logits_port(TensorType::new(
            vec![DimExpr::from(Rows), (k / 64).into(), 64u64.into()],
            DType::F32,
        ))
    } else {
        logits_port(TensorType::new(
            vec![DimExpr::from(Rows), k.into()],
            DType::F32,
        ))
    };
    let [gate, val] = m.entry(EntryKind::Forward, [g_port, v_port]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![DimExpr::from(n), k.into()], DType::F32),
    ));
    let act = gate.act(if sigmoid { Act::Sigmoid } else { Act::Silu });
    let val_flat = if reshape_val {
        val.reshape(vec![DimExpr::from(Rows), k.into()])
    } else {
        val
    };
    let y = val_flat.mul(&act).matmul(&w);
    m.finish([(Role::Logits, &y)])
}

fn pna_mm_graph(
    max_m: u64,
    k: u64,
    ns: &[u64],
    has_post: bool,
    post_p1: bool,
    next_p1: bool,
    keep_resid: bool,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_m)]);
    let w_ty = TensorType::new(vec![DimExpr::from(k)], DType::F32);
    let (h, resid_out) = if has_post {
        let [branch, resid] = m.entry(
            EntryKind::Forward,
            [
                logits_port(TensorType::new(
                    vec![DimExpr::from(Rows), k.into()],
                    DType::F32,
                )),
                logits_port(TensorType::new(
                    vec![DimExpr::from(Rows), k.into()],
                    DType::F32,
                )),
            ],
        );
        let pw = m.weight(&[PathSeg::Field("pw".into())], w_ty.clone());
        let sum = resid.add(&weighted_rms(&branch, &pw, 1e-6, post_p1));
        let nw = m.weight(&[PathSeg::Field("nw".into())], w_ty);
        (weighted_rms(&sum, &nw, 1e-5, next_p1), Some(sum))
    } else {
        let [x] = m.entry(
            EntryKind::Forward,
            [logits_port(TensorType::new(
                vec![DimExpr::from(Rows), k.into()],
                DType::F32,
            ))],
        );
        let nw = m.weight(&[PathSeg::Field("nw".into())], w_ty);
        (weighted_rms(&x, &nw, 1e-5, next_p1), None)
    };
    let projs: Vec<_> = ns
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let name = if ns.len() == 1 {
                "w".to_string()
            } else {
                format!("proj_{i}")
            };
            let w = Linear::of(m.weight(
                &[PathSeg::Field(name)],
                TensorType::new(vec![DimExpr::from(n), k.into()], DType::F32),
            ));
            h.matmul(&w)
        })
        .collect();
    let y = projs.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
    if keep_resid && let Some(sum) = resid_out {
        m.finish([(Role::Logits, &y), (Role::Taps, &sum)])
    } else {
        m.finish([(Role::Logits, &y)])
    }
}

fn pins_for(
    weight_names: &[&str],
    scale: Option<f32>,
    act_form: &'static dyn Stored,
    norm_w_form: Option<&'static dyn Stored>,
) -> Pins {
    let nv = named("nvfp4").unwrap();
    let mut pins = Pins::default().activations(act_form).outputs(act_form);
    if let Some(nf) = norm_w_form {
        pins = pins.pin("pw", nf).pin("nw", nf);
    }
    for &wn in weight_names {
        pins = pins.pin(wn, nv);
        if let Some(s) = scale {
            std::sync::Arc::make_mut(&mut pins.input_scales).insert(wn.into(), s);
        }
    }
    pins
}

struct GluCase {
    m: usize,
    k: usize,
    n: usize,
    sigmoid: bool,
    reshape: bool,
    a4: &'static str,
    scale: Option<f32>,
    g_bf: bool,
    v_bf: bool,
    want_k: &'static str,
}

#[allow(clippy::too_many_arguments)]
fn glu(
    m: usize,
    k: usize,
    n: usize,
    bits: &str,
    a4: &'static str,
    scale: Option<f32>,
    want_k: &'static str,
) -> GluCase {
    let b = bits.as_bytes();
    GluCase {
        m,
        k,
        n,
        sigmoid: b[0] == b'1',
        reshape: b[1] == b'1',
        g_bf: b[2] == b'1',
        v_bf: b[3] == b'1',
        a4,
        scale,
        want_k,
    }
}

#[test]
fn glu_pack_parity() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(12101);
    let cases = [
        glu(257, 192, 256, "0011", "1", Some(0.002), "tiled"),
        glu(257, 192, 256, "0000", "1", Some(0.002), "tiled"),
        glu(257, 192, 256, "1111", "2", None, "dyn"),
        glu(257, 192, 256, "1010", "2", None, "dyn"),
        glu(257, 192, 256, "1111", "1", None, "bf16"),
        glu(257, 192, 256, "0000", "1", None, "bf16"),
        glu(256, 4096, 256, "1111", "2", None, "dyn"),
        glu(256, 4096, 256, "1111", "1", None, "bf16"),
        glu(256, 19968, 256, "0011", "1", Some(0.002), "tiled"),
        glu(256, 19968, 256, "0011", "1", None, "bf16"),
    ];

    for c in &cases {
        let want_k = format!("cuda_nvfp4_pack_glu_{}", c.want_k);
        let want_k = want_k.as_str();
        let g_ref = glu_mm_graph(c.m as u64, c.k as u64, c.n as u64, c.sigmoid, c.reshape);
        let mut bf_ports = Vec::new();
        if c.g_bf {
            bf_ports.push(0);
        }
        if c.v_bf {
            bf_ports.push(1);
        }
        let g = set_bf16_inputs(g_ref.clone(), &bf_ports);
        let form = if c.g_bf && c.v_bf {
            BF16_FORM
        } else {
            F32_FORM
        };
        let pins = pins_for(&["w"], c.scale, form, None);
        let d = make_dev("sm_121", pins.clone(), c.a4, false);
        let plan = lower(&g, 0, &[(Rows, c.m as u64)], &d).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want_k);
        assert_eq!(plan.steps.len(), 2, "expected fused pack + nvfp4_mm only");

        if c.a4 == "1" {
            let d120 = make_dev("sm_120", pins.clone(), c.a4, false);
            let p120 = lower(&g, 0, &[(Rows, c.m as u64)], &d120).unwrap();
            assert!(
                p120.steps
                    .iter()
                    .any(|s| s.kernel.name() == "cuda_nvfp4_mm")
            );
        }
        for small_m in [1u64, 16] {
            let ps = lower(&g, 0, &[(Rows, small_m)], &d).unwrap();
            assert!(ps.steps.iter().all(|s| s.kernel.name() != want_k));
        }

        let Some(set) = &live else { continue };
        let unfused_plan = lower(&g, 0, &[(Rows, c.m as u64)], &d.clone().without(want_k)).unwrap();
        assert!(
            unfused_plan
                .steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_nvfp4_pack")
        );

        let w = rand_tensor(&mut rng, vec![c.n, c.k], 0.125, nv);
        let mut gv: Vec<f32> = (0..c.m * c.k).map(|_| rng.draw()).collect();
        let mut vv: Vec<f32> = (0..c.m * c.k).map(|_| rng.draw()).collect();
        gv[0..c.k].fill(0.0);
        vv[0..c.k].fill(0.0);
        gv[c.k..2 * c.k].fill(0.0);
        vv[c.k..2 * c.k].fill(0.0);
        gv[c.k] = 1e-37;
        vv[c.k] = 1e-37;
        for x in &mut vv[2 * c.k..3 * c.k] {
            *x *= 20.0;
        }
        gv[3 * c.k..4 * c.k].fill(-100.0);

        let g_in = act_in(vec![c.m, c.k], &gv, c.g_bf);
        let v_shape = if c.reshape {
            vec![c.m, c.k / 64, 64]
        } else {
            vec![c.m, c.k]
        };
        let v_in = act_in(v_shape.clone(), &vv, c.v_bf);
        let got = run_plan(plan, set, &[&w], &[g_in.clone(), v_in.clone()]);
        let base = run_plan(unfused_plan, set, &[&w], &[g_in, v_in]);
        assert_eq!(got.len(), 1);
        let (y, yb) = (&got[0], &base[0]);
        assert!(y.iter().all(|v| v.is_finite()), "{want_k} non-finite");
        assert!(y[0..c.n].iter().all(|&v| v == 0.0), "{want_k} zero row");
        assert!(y[3 * c.n..4 * c.n].iter().all(|&v| v == 0.0));
        if c.scale.is_some() || c.a4 == "2" {
            assert!(y[c.n..2 * c.n].iter().all(|&v| v == 0.0));
        }
        let cos_min = if (c.g_bf || c.v_bf) && (c.scale.is_some() || c.a4 == "2") {
            0.998
        } else {
            0.9999
        };
        let tol = if c.k >= 4096 {
            15.0
        } else if c.scale.is_some() || c.a4 == "2" {
            2.0
        } else {
            0.25
        };
        assert_close(yb, y, cos_min, tol, want_k);
        if c.k == 192 {
            let exact = ref_out(
                &g_ref,
                std::slice::from_ref(&w),
                &[Tensor::f32(vec![c.m, c.k], gv), Tensor::f32(v_shape, vv)],
            );
            let off = if c.scale.is_some() { 4 * c.n } else { 0 };
            assert_close(
                &exact[off..],
                &y[off..],
                0.99,
                20.0,
                &format!("{want_k}_exact"),
            );
        }
    }

    let g_big = set_bf16_inputs(glu_mm_graph(256, 19968, 256, false, false), &[0, 1]);
    let d_big = make_dev(
        "sm_121",
        pins_for(&["w"], None, BF16_FORM, None),
        "2",
        false,
    );
    let p_big = lower(&g_big, 0, &[(Rows, 256)], &d_big).unwrap();
    assert!(
        p_big
            .steps
            .iter()
            .any(|s| s.kernel.source().entry() == "tessera_nvfp4_pack_dyn")
    );
}

struct PnaCase {
    m: usize,
    k: usize,
    has_post: bool,
    p1: bool,
    n1: bool,
    keep: bool,
    a4: &'static str,
    scale: Option<f32>,
    act_bf: bool,
    want_k: &'static str,
}

fn pna(
    m: usize,
    k: usize,
    bits: &str,
    a4: &'static str,
    scale: Option<f32>,
    want_k: &'static str,
) -> PnaCase {
    let b = bits.as_bytes();
    PnaCase {
        m,
        k,
        has_post: b[0] == b'1',
        p1: b[1] == b'1',
        n1: b[2] == b'1',
        keep: b[3] == b'1',
        act_bf: b[4] == b'1',
        a4,
        scale,
        want_k,
    }
}

#[test]
fn pna_rms_parity() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(12102);
    let cases = [
        pna(257, 192, "11111", "1", Some(0.002), "pna_tiled"),
        pna(257, 192, "10010", "1", Some(0.002), "pna_tiled"),
        pna(257, 192, "11101", "2", None, "pna_dyn"),
        pna(257, 192, "10011", "2", None, "pna_dyn"),
        pna(257, 192, "11111", "1", None, "pna_bf16"),
        pna(257, 192, "10000", "1", None, "pna_bf16"),
        pna(257, 192, "00101", "1", Some(0.002), "rms_tiled"),
        pna(257, 192, "00001", "2", None, "rms_dyn"),
        pna(257, 192, "00101", "1", None, "rms_bf16"),
        pna(2048, 6656, "11111", "1", Some(0.002), "pna_tiled"),
        pna(256, 6656, "11110", "2", None, "pna_dyn"),
        pna(256, 6656, "11111", "1", None, "pna_bf16"),
    ];

    for c in &cases {
        let want_k = format!("cuda_nvfp4_pack_{}", c.want_k);
        let want_k = want_k.as_str();
        let n = 256usize;
        let g_base = pna_mm_graph(
            c.m as u64,
            c.k as u64,
            &[n as u64],
            c.has_post,
            c.p1,
            c.n1,
            c.keep,
        );
        let ports: &[u32] = match (c.act_bf, c.has_post) {
            (true, true) => &[0, 1],
            (true, false) => &[0],
            (false, _) => &[],
        };
        let g = set_bf16_inputs(g_base, ports);
        let act_form = if c.act_bf { BF16_FORM } else { F32_FORM };
        let pins = pins_for(&["w"], c.scale, act_form, Some(act_form));
        let d = make_dev("sm_121", pins.clone(), c.a4, false);
        let plan = lower(&g, 0, &[(Rows, c.m as u64)], &d).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want_k);
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[0].also.len(), usize::from(c.has_post && c.keep));

        if c.a4 == "1" {
            let d120 = make_dev("sm_120", pins, c.a4, false);
            let p120 = lower(&g, 0, &[(Rows, c.m as u64)], &d120).unwrap();
            assert!(
                p120.steps
                    .iter()
                    .any(|s| s.kernel.name() == "cuda_nvfp4_mm")
            );
        }

        let Some(set) = &live else { continue };
        let unfused_plan = lower(&g, 0, &[(Rows, c.m as u64)], &d.clone().without(want_k)).unwrap();
        assert!(
            unfused_plan
                .steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_nvfp4_pack")
        );

        let nw = act_in(
            vec![c.k],
            &(0..c.k).map(|_| 0.1 + 0.3 * rng.draw()).collect::<Vec<_>>(),
            c.act_bf,
        );
        let w = rand_tensor(&mut rng, vec![n, c.k], 0.125, nv);
        let (ws, ins): (Vec<Tensor>, Vec<Tensor>) = if c.has_post {
            let pw = act_in(
                vec![c.k],
                &(0..c.k)
                    .map(|_| -0.1 + 0.3 * rng.draw())
                    .collect::<Vec<_>>(),
                c.act_bf,
            );
            let mut bv: Vec<f32> = (0..c.m * c.k).map(|_| rng.draw()).collect();
            let mut rv: Vec<f32> = (0..c.m * c.k).map(|_| rng.draw()).collect();
            bv[0..c.k].fill(0.0);
            rv[0..c.k].fill(0.0);
            bv[c.k..2 * c.k].fill(0.0);
            rv[c.k..2 * c.k].fill(0.0);
            bv[c.k] = 1e-37;
            for x in &mut bv[2 * c.k..3 * c.k] {
                *x *= 20.0;
            }
            (
                vec![pw, nw, w],
                vec![
                    act_in(vec![c.m, c.k], &bv, c.act_bf),
                    act_in(vec![c.m, c.k], &rv, c.act_bf),
                ],
            )
        } else {
            let mut xv: Vec<f32> = (0..c.m * c.k).map(|_| rng.draw()).collect();
            xv[0..c.k].fill(0.0);
            xv[c.k..2 * c.k].fill(0.0);
            xv[c.k] = 1e-37;
            for x in &mut xv[2 * c.k..3 * c.k] {
                *x *= 20.0;
            }
            (vec![nw, w], vec![act_in(vec![c.m, c.k], &xv, c.act_bf)])
        };
        let wrefs: Vec<&Tensor> = ws.iter().collect();
        let got = run_plan(plan, set, &wrefs, &ins);
        let base = run_plan(unfused_plan, set, &wrefs, &ins);
        assert_eq!(got.len(), base.len());
        for (idx, (g_out, b_out)) in got.iter().zip(base.iter()).enumerate() {
            assert!(
                g_out.iter().all(|v| v.is_finite()),
                "{want_k} out[{idx}] non-finite"
            );
            if idx == 0 {
                assert!(g_out[0..n].iter().all(|&v| v == 0.0));
                let cos_min = if c.act_bf && (c.scale.is_some() || c.a4 == "2") {
                    0.998
                } else {
                    0.9999
                };
                let tol = if c.k >= 4096 { 15.0 } else { 2.0 };
                assert_close(b_out, g_out, cos_min, tol, want_k);
            } else {
                let diff = max_abs_diff(g_out, b_out);
                let lim = if c.act_bf { 2e-2 } else { 1e-4 };
                assert!(diff < lim, "{want_k} resid diff={diff} >= {lim}");
            }
        }
    }

    // Grouped multi=1 PNA with mixed BF16 branch and F32 residual.
    for (ns, a4, scale, want_k) in [
        (
            &[256u64, 256][..],
            "1",
            Some(0.002),
            "cuda_nvfp4_pack_pna_tiled",
        ),
        (
            &[256u64, 128, 128, 256][..],
            "2",
            None,
            "cuda_nvfp4_pack_pna_dyn",
        ),
        (
            &[256u64, 128, 128, 256][..],
            "1",
            None,
            "cuda_nvfp4_pack_pna_bf16",
        ),
    ] {
        let (m, k) = (256usize, 6656usize);
        let g = set_bf16_inputs(
            pna_mm_graph(m as u64, k as u64, ns, true, true, true, true),
            &[0],
        );
        let wnames: Vec<String> = (0..ns.len()).map(|i| format!("proj_{i}")).collect();
        let wname_refs: Vec<&str> = wnames.iter().map(String::as_str).collect();
        let pins = pins_for(&wname_refs, scale, F32_FORM, Some(BF16_FORM));
        let d = make_dev("sm_121", pins, a4, true);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want_k);
        assert_eq!(plan.steps[0].also.len(), 1);
        assert_eq!(plan.steps[1].kernel.name(), "cuda_nvfp4_mm");
        assert_eq!(plan.steps[1].also.len(), ns.len() - 1);

        let Some(set) = &live else { continue };
        let unfused = lower(&g, 0, &[(Rows, m as u64)], &d.clone().without(want_k)).unwrap();
        let pw = act_in(
            vec![k],
            &(0..k).map(|_| 0.1 * rng.draw()).collect::<Vec<_>>(),
            true,
        );
        let nw = act_in(
            vec![k],
            &(0..k).map(|_| 0.1 * rng.draw()).collect::<Vec<_>>(),
            true,
        );
        let mut ws = vec![pw, nw];
        for &n in ns {
            ws.push(rand_tensor(&mut rng, vec![n as usize, k], 0.125, nv));
        }
        let b = act_in(
            vec![m, k],
            &(0..m * k).map(|_| rng.draw()).collect::<Vec<_>>(),
            true,
        );
        let r = act_in(
            vec![m, k],
            &(0..m * k).map(|_| rng.draw()).collect::<Vec<_>>(),
            false,
        );
        let wrefs: Vec<&Tensor> = ws.iter().collect();
        let got = run_plan(plan, set, &wrefs, &[b.clone(), r.clone()]);
        let base = run_plan(unfused, set, &wrefs, &[b, r]);
        assert_eq!(got.len(), 2);
        assert_close(&base[0], &got[0], 0.998, 15.0, &format!("{want_k}_grp"));
        assert!(max_abs_diff(&got[1], &base[1]) < 1e-4);
    }
}
