//! Reusable graph and fixture builders for trellis CUDA/ROCm tests.

use super::trellis::{
    MoeFix, MoeSpec, assert_parity, entries, fill_f32, first_out, gb10, live_cuda, live_fp16_cuda,
    low, moe_dev, moe_graph, moe_spec, push_weight,
};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, Graph, NodeId, Op, PathSeg, Port, Role, Row, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{ActDtype, BF16_FORM, named};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, Site, Source, Weight, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_testkit::graphs::{linear, picked_trellis, push_node, with_bf16_x};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, x_pair};

/// Prep-fuse case tuple: kind, dims, rows, expected prep, and flags.
pub type FuseCase = (u8, usize, usize, u64, &'static str, bool, bool, bool);

fn push_mm(g: &mut Graph, x: NodeId, w: NodeId, out_ty: TensorType) -> NodeId {
    push_node(g, Op::Matmul, vec![x, w], out_ty)
}

fn push_row(g: &mut Graph, stage: Stage, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![stage])), args, ty)
}

/// Packs a random rotated `trellis_k4_rot` weight and reference tensor.
fn make_tr_weight(k: usize, n: usize, side: u32, rng: &mut Noise) -> (Vec<u8>, Tensor) {
    let tr_form = named("trellis_k4_rot").unwrap();
    let mut bytes = trellis::drawn(16, [1, n, k], side, &mut || rng.word());
    bytes.extend(trellis::turn_scales(k, n));
    let w = Tensor::f32(vec![n, k], tr_form.unpack_all(&bytes));
    (bytes, w)
}

/// Builds a norm + multi-projection graph for trellis prep-fusion tests.
pub fn fuse_test_graph(kind: u8, k: u64, h: u64) -> Graph {
    let rows = [Dim::bounded(Rows, 2048)];
    let mut g = linear(&rows, k, h);
    let x = g.nodes[g.entries[0].outputs[0].node.0 as usize].args[0];
    let x_ty = g.nodes[x.0 as usize].ty.clone();
    let k_dim = x_ty.shape.0[1].clone();
    let h_ty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
    let h_dim = h_ty.shape.0[1].clone();
    let w_kh = TensorType::new(vec![h_dim.clone(), k_dim.clone()], DType::F32);
    let w_hk = TensorType::new(vec![k_dim.clone(), h_dim.clone()], DType::F32);
    let vec_k = TensorType::new(vec![k_dim.clone()], DType::F32);
    let vec_h = TensorType::new(vec![h_dim.clone()], DType::F32);
    g.weights.clear();
    g.nodes.clear();
    let x = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        Vec::new(),
        x_ty.clone(),
    );
    let nw = push_weight(&mut g, "nw", vec_k.clone());
    let rms =
        |g: &mut Graph, src| push_row(g, Stage::RmsNorm { eps: 1e-6 }, vec![src, nw], x_ty.clone());
    let ln = |g: &mut Graph, nb| {
        let c = push_row(g, Stage::Center, vec![x], x_ty.clone());
        let n = rms(g, c);
        push_row(g, Stage::Add, vec![n, nb], x_ty.clone())
    };
    let out = match kind {
        0 => {
            let norm = rms(&mut g, x);
            let w_up = push_weight(&mut g, "up", w_kh.clone());
            let w_gt = push_weight(&mut g, "gate", w_kh);
            let w_dn = push_weight(&mut g, "down", w_hk);
            let up = push_mm(&mut g, norm, w_up, h_ty.clone());
            let gt = push_mm(&mut g, norm, w_gt, h_ty.clone());
            let act = push_row(&mut g, Stage::Act(Act::Silu), vec![gt], h_ty.clone());
            let inner = push_row(&mut g, Stage::Mul, vec![act, up], h_ty);
            let dn = push_mm(&mut g, inner, w_dn, x_ty.clone());
            push_row(&mut g, Stage::Add, vec![x, dn], x_ty.clone())
        }
        1 => {
            let nb = push_weight(&mut g, "nb", vec_k.clone());
            let ln = ln(&mut g, nb);
            let w1 = push_weight(&mut g, "fc1", w_kh);
            let b1 = push_weight(&mut g, "b1", vec_h);
            let w2 = push_weight(&mut g, "fc2", w_hk);
            let b2 = push_weight(&mut g, "b2", vec_k);
            let y1 = push_mm(&mut g, ln, w1, h_ty.clone());
            let y1b = push_row(&mut g, Stage::Add, vec![y1, b1], h_ty.clone());
            let act = push_row(&mut g, Stage::Act(Act::GeluTanh), vec![y1b], h_ty);
            let y2 = push_mm(&mut g, act, w2, x_ty.clone());
            let y2b = push_row(&mut g, Stage::Add, vec![y2, b2], x_ty.clone());
            push_row(&mut g, Stage::Add, vec![x, y2b], x_ty.clone())
        }
        2 => {
            let norm = rms(&mut g, x);
            let wq = push_weight(&mut g, "q", w_kh.clone());
            let wk = push_weight(&mut g, "k", w_kh.clone());
            let wv = push_weight(&mut g, "v", w_kh);
            let q = push_mm(&mut g, norm, wq, h_ty.clone());
            let k_out = push_mm(&mut g, norm, wk, h_ty.clone());
            let v = push_mm(&mut g, norm, wv, h_ty.clone());
            let qk = push_row(&mut g, Stage::Add, vec![q, k_out], h_ty.clone());
            push_row(&mut g, Stage::Add, vec![qk, v], h_ty)
        }
        4 => {
            let norm = rms(&mut g, x);
            let w_rt = push_weight(&mut g, "rt", w_kh.clone());
            let w_up = push_weight(&mut g, "up", w_kh.clone());
            let w_gt = push_weight(&mut g, "gate", w_kh);
            let rt = push_mm(&mut g, norm, w_rt, h_ty.clone());
            let up = push_mm(&mut g, norm, w_up, h_ty.clone());
            let gt = push_mm(&mut g, norm, w_gt, h_ty.clone());
            let ug = push_row(&mut g, Stage::Add, vec![up, gt], h_ty.clone());
            push_row(&mut g, Stage::Add, vec![ug, rt], h_ty)
        }
        5 => {
            let norm = rms(&mut g, x);
            let wq = push_weight(&mut g, "q", w_kh.clone());
            let wk = push_weight(&mut g, "k", w_kh.clone());
            let wv = push_weight(&mut g, "v", w_kh.clone());
            let wf = push_weight(&mut g, "ff", w_kh);
            let q = push_mm(&mut g, norm, wq, h_ty.clone());
            let k_out = push_mm(&mut g, norm, wk, h_ty.clone());
            let v = push_mm(&mut g, norm, wv, h_ty.clone());
            let f = push_mm(&mut g, norm, wf, h_ty.clone());
            let qk = push_row(&mut g, Stage::Add, vec![q, k_out], h_ty.clone());
            let vf = push_row(&mut g, Stage::Add, vec![v, f], h_ty.clone());
            push_row(&mut g, Stage::Add, vec![qk, vf], h_ty)
        }
        6 => {
            let slice = |g: &mut Graph, start: u64| {
                push_node(
                    g,
                    Op::View(View::Slice {
                        axis: 1,
                        start: start.into(),
                        len: h.into(),
                    }),
                    vec![x],
                    h_ty.clone(),
                )
            };
            let gs = slice(&mut g, 0);
            let vs = slice(&mut g, h);
            let act = push_row(&mut g, Stage::Act(Act::Silu), vec![gs], h_ty.clone());
            let glu = push_row(&mut g, Stage::Mul, vec![act, vs], h_ty);
            let w_dn = push_weight(&mut g, "down", w_hk);
            push_mm(&mut g, glu, w_dn, x_ty)
        }
        _ => {
            let nb = push_weight(&mut g, "nb", vec_k);
            let ln = ln(&mut g, nb);
            let w1 = push_weight(&mut g, "qkv", w_kh);
            let b1 = push_weight(&mut g, "b1", vec_h);
            let y = push_mm(&mut g, ln, w1, h_ty.clone());
            push_row(&mut g, Stage::Add, vec![y, b1], h_ty)
        }
    };
    g.entries[0].outputs[0].node = out;
    g
}

/// Lowers and runs live CUDA parity checks for `cases`.
pub fn check_prep_fuse(cases: &[FuseCase], min_cos: f32) {
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let tr_form = named("trellis_k4_rot").unwrap();
    let mut rng = Noise(0xF05E_2B8B);
    for &(kind, k, h, m, expect_prep, absorbs_norm, x_bf16, y_bf16) in cases {
        let base_g = fuse_test_graph(kind, k as u64, h as u64);
        let g = if x_bf16 {
            with_bf16_x(base_g.clone())
        } else {
            base_g.clone()
        };
        let mut pins = Pins::all(tr_form)
            .pin("nw", BF16_FORM)
            .pin("nb", BF16_FORM)
            .pin("b1", BF16_FORM)
            .pin("b2", BF16_FORM)
            .pin("rt", BF16_FORM);
        if y_bf16 {
            pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
        }
        let mut dev = Device::default().on(platform.clone()).pinned(pins);
        if absorbs_norm {
            dev.knobs
                .parse("trellis_turned:prep_norm_min_rows=384")
                .unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let prep_count = names.iter().filter(|&&n| n == expect_prep).count();
        assert_eq!(
            prep_count, 1,
            "kind={kind} m={m}: expected 1 {expect_prep} in {names:?}"
        );
        let preps = ["trellis_prep_f16", "trellis_prep", "rocm_trellis_prep"];
        let unfused =
            |n: &&str| n.contains("block_norm") || n.contains("block_layer") || preps.contains(n);
        assert!(
            !(absorbs_norm && names.iter().any(unfused)),
            "kind={kind} m={m}: unfused norm or prep in {names:?}"
        );
        assert!(
            !(kind == 6 && names.contains(&"split_silu")),
            "kind=6 m={m}: unfused split_silu in {names:?}"
        );
        let (mut ws, mut packed) = (Vec::new(), Vec::new());
        for (i, w) in g.weights.iter().enumerate() {
            let name = match &w.path[0] {
                PathSeg::Field(s) => s.as_str(),
                _ => "",
            };
            if matches!(name, "nw" | "nb" | "b1" | "b2") {
                let len = if name == "b1" { h } else { k };
                let raw: Vec<f32> = (0..len).map(|_| rng.draw() * 0.4 + 0.5).collect();
                let rt = BF16_FORM.roundtrip(&raw);
                ws.push(Tensor::f32(vec![len], rt.clone()));
                packed.push((i, Weight::Packed(BF16_FORM, BF16_FORM.pack(&rt))));
            } else if name == "rt" {
                let raw: Vec<f32> = (0..h * k).map(|_| rng.draw() * 0.05).collect();
                let rt = BF16_FORM.roundtrip(&raw);
                ws.push(Tensor::f32(vec![h, k], rt.clone()));
                packed.push((i, Weight::Packed(BF16_FORM, BF16_FORM.pack(&rt))));
            } else {
                let (in_d, out_d) = if matches!(name, "down" | "fc2") {
                    (h, k)
                } else {
                    (k, h)
                };
                let (bytes, tw) = make_tr_weight(in_d, out_d, (i as u32 & 1) * 2, &mut rng);
                ws.push(tw);
                packed.push((i, Weight::Packed(tr_form, bytes)));
            }
        }
        let (x_ref, x_gpu) = x_pair(m as usize, k, x_bf16, &mut rng);
        let want = run(&base_g, &ws, 0, std::slice::from_ref(&x_ref)).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        for (i, pw) in &packed {
            runner.load_weight(*i as u32, pw).unwrap();
        }
        let got = runner.run(&[x_gpu.view()]).unwrap().remove(0);
        let want_v = if y_bf16 {
            BF16_FORM.roundtrip(want[0].floats().unwrap())
        } else {
            want[0].floats().unwrap().to_vec()
        };
        let cos = cosine_f32(got.floats().unwrap(), &want_v);
        assert!(
            cos >= min_cos,
            "kind={kind} m={m} x_bf16={x_bf16} y_bf16={y_bf16}: cos={cos} < {min_cos}"
        );
    }
}

/// Builds a picked trellis graph with softcap or squared-ReLU post-op.
pub fn picked_softcap_graph(dims: [u64; 4], repeat: bool, post: u32, cap: f32) -> Graph {
    let mut g = picked_trellis(dims, true, repeat, 0);
    let cur = g.entries[0].outputs[0].node;
    let ty = g.nodes[cur.0 as usize].ty.clone();
    let row = |g: &mut Graph, st: Stage, args: Vec<NodeId>| push_row(g, st, args, ty.clone());
    let out = if post == 5 {
        let r = row(&mut g, Stage::Act(Act::Relu), vec![cur]);
        row(&mut g, Stage::Mul, vec![r, r])
    } else {
        let s1 = row(&mut g, Stage::Scale(cap.recip()), vec![cur]);
        let th = row(&mut g, Stage::Act(Act::Tanh), vec![s1]);
        let capped = row(&mut g, Stage::Scale(cap), vec![th]);
        if post == 3 {
            capped
        } else {
            g.entries[0].inputs.push(Port {
                role: Role::Logits,
                ty: ty.clone(),
            });
            let extra = push_node(
                &mut g,
                Op::Input { entry: 0, port: 2 },
                Vec::new(),
                ty.clone(),
            );
            let half = row(&mut g, Stage::Scale(0.5), vec![capped]);
            let g_half = row(&mut g, Stage::Scale(0.5), vec![cur]);
            let g_th = row(&mut g, Stage::Act(Act::Tanh), vec![g_half]);
            let swung = row(&mut g, Stage::Mul, vec![half, g_th]);
            let lhs = row(&mut g, Stage::Add, vec![half, swung]);
            row(&mut g, Stage::Mul, vec![lhs, extra])
        }
    };
    g.entries[0].outputs[0].node = out;
    g
}

/// Builds post=7 (`min` before `silu`) and post=9 MoE graphs.
fn clamp_order_pair(spec: MoeSpec, cap: f32) -> (Graph, Graph) {
    let (g7, mut g9) = (moe_graph(spec, None), moe_graph(spec, None));
    let is_row = |op: &Op, st: Stage| matches!(op, Op::Row(r) if r.0 == [st]);
    let silu = g9
        .nodes
        .iter()
        .position(|n| is_row(&n.op, Stage::Act(Act::Silu)))
        .expect("silu stage");
    let min = g9.nodes[silu].args[0].0 as usize;
    assert!(is_row(&g9.nodes[min].op, Stage::Min(cap)));
    let op = g9.nodes[silu].op.clone();
    g9.nodes[silu].op = g9.nodes[min].op.clone();
    g9.nodes[min].op = op;
    (g7, g9)
}

/// Runs post=7 and post=9 plans and checks post=9 parity.
fn check_moe_pair(
    (g7, g9): (&Graph, &Graph),
    (p7, p9): (Plan, Plan),
    w: &MoeFix,
    x: &[Tensor],
    settings: &Settings,
    min_cos: f32,
) {
    let (mut r7, mut r9) = (open(p7, settings).unwrap(), open(p9, settings).unwrap());
    w.load_into(&mut *r7);
    w.load_into(&mut *r9);
    let (got7, got9) = (first_out(&mut *r7, x), first_out(&mut *r9, x));
    assert_eq!(got9, first_out(&mut *r9, x), "non-deterministic post=9");
    let o7 = run(g7, &w.ref_w, 0, x).unwrap();
    let o9 = run(g9, &w.ref_w, 0, x).unwrap();
    let (w7, w9) = (o7[0].floats().unwrap(), o9[0].floats().unwrap());
    assert!(max_abs_diff(w9, w7) > 1e-3, "post=7/9 refs did not diverge");
    assert!(
        max_abs_diff(&got9, &got7) > 1e-3,
        "post=7/9 GPU did not diverge"
    );
    assert!(cosine_f32(&got9, w9) >= min_cos);
    assert_parity("post9", &got9, w9, min_cos.min(0.998));
}

/// Builds deterministic MoE activation, route-id, and weight inputs.
fn moe_inputs(rows: usize, spec: MoeSpec, rng: &mut Noise, prefill: bool) -> [Tensor; 3] {
    let (e, tk, h) = (spec.experts, spec.top_k, spec.hidden);
    let sh = vec![rows, tk];
    let a = fill_f32(vec![rows, h], 1.5, rng);
    let (ix, wt): (Vec<u32>, Vec<f32>) = if prefill {
        (
            (0..rows * tk)
                .map(|i| (usize::from((i / tk) % 5 == 0) + i % tk) as u32)
                .collect(),
            (0..rows * tk).map(|i| 0.5 / (i % tk + 1) as f32).collect(),
        )
    } else {
        (
            (0..rows * tk)
                .map(|i| (((i / tk) * 2 + (i % tk) * 3) % e) as u32)
                .collect(),
            (0..rows * tk)
                .map(|i| 0.1 + 0.2 * ((i % tk) as f32 + 1.0) / tk as f32)
                .collect(),
        )
    };
    [a, Tensor::u32(sh.clone(), ix), Tensor::f32(sh, wt)]
}

/// Checks post=9 MX8/FP16 selection, INT8 lock, and live CUDA parity.
pub fn check_clamp_post9() {
    let (k4, k2) = ("trellis_k4_pmcgx", "trellis_k2p5_pmul1x_f16");
    let mut ps = MoeSpec::default();
    (ps.experts, ps.top_k, ps.hidden, ps.ffn) = (6, 3, 256, 256);
    (ps.out_dim, ps.clamp) = (384, Some(1.0));
    let (pg7, pg9) = clamp_order_pair(ps, 1.0);
    let fd = moe_dev(&gb10(), Compute::Bf16, k2, false).favoring("picked_trellis_prefill");
    let has_prep2 = |g: &Graph| {
        low(g, 256, &fd)
            .steps
            .iter()
            .any(|s| s.kernel.name() == "picked_trellis_prep2_f16")
    };
    assert!(has_prep2(&pg7) && !has_prep2(&pg9));
    let pf_entries =
        |d: &Device| entries(&low(&pg9, 256, d), |r| r == "picked_trellis_moe_prefill");
    let has_s8 = |es: &[&str]| es.iter().any(|e| e.ends_with("_s8"));
    let has_f16 = |es: &[&str]| es.iter().any(|e| e.ends_with("_f16"));
    let k4d = moe_dev(&gb10(), Compute::Bf16, k4, false);
    let k4_es = pf_entries(&k4d);
    assert!(
        k4_es.contains(&"pf_prep2")
            && k4_es.iter().any(|e| e.starts_with("pf_fc1_k4"))
            && !has_f16(&k4_es)
            && !has_s8(&k4_es),
        "k4 default post==9 should use mx8: {k4_es:?}"
    );
    let mut k4_f16 = k4d.clone();
    k4_f16.pins.act_dtypes.moe = ActDtype::Fp16;
    let k4_f16_es = pf_entries(&k4_f16);
    assert!(
        k4_f16_es.contains(&"pf_prep2_f16") && !has_s8(&k4_f16_es),
        "k4 with ActDtype::Fp16 post==9 should stay fp16: {k4_f16_es:?}"
    );
    let k2d = moe_dev(&gb10(), Compute::Bf16, k2, false);
    let k2_def = pf_entries(&k2d);
    assert!(
        k2_def.contains(&"pf_prep2_f16") && !has_s8(&k2_def),
        "k2p5 default post==9 should stay fp16: {k2_def:?}"
    );
    let mut k2_mx8 = k2d.clone();
    k2_mx8
        .knobs
        .set("picked_trellis_moe_prefill:mx8_f16", 1)
        .unwrap();
    let k2_mx8_es = pf_entries(&k2_mx8);
    assert!(
        k2_mx8_es.contains(&"pf_prep2")
            && k2_mx8_es.contains(&"pf_fc1_k2p5_pmul1xf")
            && !has_f16(&k2_mx8_es)
            && !has_s8(&k2_mx8_es),
        "k2p5 mx8_f16=1 post==9 should use mx8: {k2_mx8_es:?}"
    );
    let mut k2_i8 = k2d.clone();
    k2_i8
        .knobs
        .set("picked_trellis_moe_prefill:int8_f16", 1)
        .unwrap();
    let k2_i8_es = pf_entries(&k2_i8);
    assert!(
        has_s8(&k2_i8_es) && !has_f16(&k2_i8_es),
        "k2p5 int8_f16=1 post==9 should use int8: {k2_i8_es:?}"
    );
    let mut k2_both = k2_mx8;
    k2_both
        .knobs
        .set("picked_trellis_moe_prefill:int8_f16", 1)
        .unwrap();
    k2_both.pins.act_dtypes.moe = ActDtype::Int8;
    let k2_both_es = pf_entries(&k2_both);
    assert!(
        has_s8(&k2_both_es) && !has_f16(&k2_both_es),
        "k2p5 mx8_f16=1 + int8_f16=1 + ActDtype::Int8 post==9 should use int8: {k2_both_es:?}"
    );
    if let Some((set, plat)) = live_cuda() {
        let mut rng = Noise(0xC1A9_0009);
        let mut c = moe_spec([16, 4, 256, 256], [true, true], None, false);
        c.clamp = Some(0.25);
        let (g7, g9) = clamp_order_pair(c, 0.25);
        let gu_knobs = [
            ("fc1_split_k", 1),
            ("fused_gu_books", 1),
            ("fused_gu_min_rows", 1),
            ("fused_gu_min_ctas", 0),
        ];
        for f in [k4, k2] {
            let w = MoeFix::make(c, f, 1, false, [0.5; 3], &mut rng);
            let mut dev = moe_dev(&plat, Compute::Bf16, f, false);
            dev.knobs.set("picked_trellis_decode:max_rows", 32).unwrap();
            for (m, gu) in [(1usize, false), (4, false), (8, true)] {
                let mut d = dev.clone();
                if gu {
                    for &(k, v) in &gu_knobs {
                        d.knobs
                            .set(&format!("picked_trellis_decode:{k}"), v)
                            .unwrap();
                    }
                }
                let (p7, p9) = (low(&g7, m as u64, &d), low(&g9, m as u64, &d));
                let tag = if gu { "dec_fc1_gu_" } else { "dec_fc1_" };
                let dec = entries(&p9, |rule| rule == "picked_trellis_decode");
                assert!(dec.iter().any(|en| en.contains(tag)));
                let x = moe_inputs(m, c, &mut rng, false);
                check_moe_pair((&g7, &g9), (p7, p9), &w, &x, &set, 0.9999);
            }
        }
    }
    if let Some((set, plat)) = live_fp16_cuda() {
        let (mut rng, r) = (Noise(0xC1A9_0019), 73usize);
        let mut dev = moe_dev(&plat, Compute::Bf16, k4, ps.bf16_io);
        dev.pins.act_dtypes.moe = ActDtype::Fp16;
        let (p7, p9) = (low(&pg7, r as u64, &dev), low(&pg9, r as u64, &dev));
        let f16_es = entries(&p9, |rule| rule == "picked_trellis_moe_prefill");
        assert!(
            f16_es.contains(&"pf_prep2_f16") && !f16_es.iter().any(|e| e.ends_with("_s8")),
            "expected fp16 post=9 prefill entries, got {f16_es:?}"
        );
        let w4 = MoeFix::make(ps, k4, 1, false, [1.0, 0.25, 1.0], &mut rng);
        let x = moe_inputs(r, ps, &mut rng, true);
        check_moe_pair((&pg7, &pg9), (p7, p9), &w4, &x, &set, 0.998);
        if plat
            .row
            .as_ref()
            .is_some_and(|row| row.mxfp8_tile.is_some())
        {
            let k4_mx = moe_dev(&plat, Compute::Bf16, k4, ps.bf16_io);
            let mut k4_wg2 = k4_mx.clone();
            k4_wg2
                .knobs
                .set("picked_trellis_moe_prefill:bm", 128)
                .unwrap();
            let mut k2_mx = moe_dev(&plat, Compute::Bf16, k2, ps.bf16_io);
            k2_mx
                .knobs
                .set("picked_trellis_moe_prefill:mx8_f16", 1)
                .unwrap();
            let w2 = MoeFix::make(ps, k2, 1, false, [1.0, 0.25, 1.0], &mut rng);
            let is_wg2 = |p: &Plan| {
                p.steps.iter().any(|s| {
                    s.kernel.name() == "picked_trellis_pf_fc1"
                        && matches!(
                            s.kernel.source(),
                            Source::Fixed { text, .. }
                                if text.0.iter().any(|t| t.contains("PF_BM 128"))
                                    && text.0.iter().any(|t| t.contains("PF_THREADS 512"))
                        )
                })
            };
            for (tag, d, w, need_wg2) in [
                ("k4_mx8", &k4_mx, &w4, false),
                ("k2p5_mx8", &k2_mx, &w2, false),
                ("k4_wg2", &k4_wg2, &w4, true),
            ] {
                let (p7m, p9m) = (low(&pg7, r as u64, d), low(&pg9, r as u64, d));
                let es = entries(&p9m, |rule| rule == "picked_trellis_moe_prefill");
                assert!(
                    es.contains(&"pf_prep2")
                        && !es.iter().any(|e| e.ends_with("_f16") || e.ends_with("_s8")),
                    "{tag} post=9 should use mx8 without f16/s8: {es:?}"
                );
                assert!(!need_wg2 || is_wg2(&p9m), "{tag} did not select WG2 bm=128");
                check_moe_pair((&pg7, &pg9), (p7m, p9m), w, &x, &set, 0.99);
            }
            let mut k2_s8 = moe_dev(&plat, Compute::Bf16, k2, ps.bf16_io);
            k2_s8
                .knobs
                .set("picked_trellis_moe_prefill:int8_f16", 1)
                .unwrap();
            let mut k2_s8_wg2 = k2_s8.clone();
            k2_s8_wg2
                .knobs
                .set("picked_trellis_moe_prefill:bm", 128)
                .unwrap();
            for (tag, d, w, need_wg2) in [
                ("k2p5_s8", &k2_s8, &w2, false),
                ("k2p5_s8_wg2", &k2_s8_wg2, &w2, true),
            ] {
                let (p7m, p9m) = (low(&pg7, r as u64, d), low(&pg9, r as u64, d));
                let es = entries(&p9m, |rule| rule == "picked_trellis_moe_prefill");
                assert!(
                    es.iter().any(|e| e.ends_with("_s8"))
                        && !es.iter().any(|e| e.ends_with("_f16")),
                    "{tag} post=9 should use int8 without f16: {es:?}"
                );
                assert!(!need_wg2 || is_wg2(&p9m), "{tag} did not select WG2 bm=128");
                check_moe_pair((&pg7, &pg9), (p7m, p9m), w, &x, &set, 0.99);
            }
        }
    }
}
