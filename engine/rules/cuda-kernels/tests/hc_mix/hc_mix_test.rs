//! Selection and live CUDA parity tests for `cuda_hc_down_inject` and `cuda_hc_up_mix`.

use tessera_cuda_kernels as _;
use tessera_gpukit::{
    backend::{Backend, picked},
    platform::{Asked, Platform},
};
use tessera_graph::{
    Act, Bf16, Composite, DType, Dim, DimExpr, DimName::Rows, Entry, EntryKind, Graph, Node,
    NodeId, Op, Output, Port, Region, Role, Row, Shape, Stage, TensorType, View, Weight,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{
    Compute, Device, Limits, Pins, Plan, Recipe, Scoped, Settings, form::BF16_FORM, lower,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn push(g: &mut Graph, op: Op, args: Vec<NodeId>, dims: Vec<DimExpr>, dt: DType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty: TensorType::new(dims, dt),
        numerics: None,
    });
    id
}

fn push_weight(g: &mut Graph, dims: Vec<DimExpr>, dt: DType) -> NodeId {
    let wi = g.weights.len() as u32;
    g.weights.push(Weight {
        path: vec![],
        ty: TensorType::new(dims.clone(), dt),
    });
    push(g, Op::Weight(wi), vec![], dims, dt)
}

fn push_input(g: &mut Graph, port: u32, dims: &[DimExpr], dt: DType) -> NodeId {
    push(g, Op::Input { entry: 0, port }, vec![], dims.to_vec(), dt)
}

fn finish(mut g: Graph, ins: Vec<(Vec<DimExpr>, DType)>, outs: &[NodeId]) -> Graph {
    let inputs = ins
        .into_iter()
        .map(|(d, dt)| Port {
            role: Role::Tokens,
            ty: TensorType::new(d, dt),
        })
        .collect();
    let outputs = outs
        .iter()
        .map(|&node| Output {
            role: Role::Logits,
            node,
        })
        .collect();
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

fn batch_dims(factor: Option<u64>) -> Vec<DimExpr> {
    factor
        .into_iter()
        .map(Into::into)
        .chain([Rows.into()])
        .collect()
}

fn with_last(batch: &[DimExpr], last: impl Into<DimExpr>) -> Vec<DimExpr> {
    batch.iter().cloned().chain([last.into()]).collect()
}

fn push_up_mix(
    g: &mut Graph,
    down: NodeId,
    hn: NodeId,
    w_up: NodeId,
    batch: &[DimExpr],
    hidden: u64,
) -> NodeId {
    let hd = with_last(batch, 4 * hidden);
    let mat = push(g, Op::Matmul, vec![down, w_up], hd.clone(), DType::F32);
    let sig = push(
        g,
        Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
        vec![mat],
        hd.clone(),
        DType::F32,
    );
    let mul = push(
        g,
        Op::Row(Row(vec![Stage::Mul])),
        vec![hn, sig],
        hd,
        DType::F32,
    );
    let rsh_dims = with_last(&with_last(batch, 4u64), hidden);
    let rsh = push(
        g,
        Op::View(View::Reshape(Shape(rsh_dims.clone()))),
        vec![mul],
        rsh_dims,
        DType::F32,
    );
    push(
        g,
        Op::Mean(batch.len() as u32),
        vec![rsh],
        with_last(batch, hidden),
        DType::F32,
    )
}

fn hc_up_mix_graph(
    hidden: u64,
    rank: u64,
    dt_down: DType,
    dt_hn: DType,
    dt_w: DType,
    factor: Option<u64>,
) -> Graph {
    let batch = batch_dims(factor);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let (dd, hd) = (with_last(&batch, rank), with_last(&batch, 4 * hidden));
    let down = push_input(&mut g, 0, &dd, dt_down);
    let hn = push_input(&mut g, 1, &hd, dt_hn);
    let w_up = push_weight(&mut g, vec![(4 * hidden).into(), rank.into()], dt_w);
    let out = push_up_mix(&mut g, down, hn, w_up, &batch, hidden);
    finish(g, vec![(dd, dt_down), (hd, dt_hn)], &[out])
}

fn push_down_inj(
    g: &mut Graph,
    hn: NodeId,
    w_dn: NodeId,
    w_inj: NodeId,
    dd: Vec<DimExpr>,
    id: Vec<DimExpr>,
) -> (NodeId, NodeId) {
    let row = |g: &mut Graph, st: Stage, arg: NodeId, d: &Vec<DimExpr>| {
        push(g, Op::Row(Row(vec![st])), vec![arg], d.clone(), DType::F32)
    };
    let dn_mm = push(g, Op::Matmul, vec![hn, w_dn], dd.clone(), DType::F32);
    let dn_sc = row(g, Stage::Scale(0.25), dn_mm, &dd);
    let down = row(g, Stage::Act(Act::Silu), dn_sc, &dd);
    let inj_mm = push(g, Op::Matmul, vec![hn, w_inj], id.clone(), DType::F32);
    let inj_sc = row(g, Stage::Scale(0.25), inj_mm, &id);
    let inj_sig = row(g, Stage::Act(Act::Sigmoid), inj_sc, &id);
    let inj = row(g, Stage::Scale(2.0), inj_sig, &id);
    (down, inj)
}

fn hc_pre_graph(hidden: u64, rank: u64, dt_hn: DType, dt_w: DType, factor: Option<u64>) -> Graph {
    let w_cols: DimExpr = (4 * hidden).into();
    let batch = batch_dims(factor);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let hd = with_last(&batch, w_cols.clone());
    let hn = push_input(&mut g, 0, &hd, dt_hn);
    let w_dn = push_weight(&mut g, vec![rank.into(), w_cols.clone()], dt_w);
    let w_inj = push_weight(&mut g, vec![4u64.into(), w_cols.clone()], dt_w);
    let w_up = push_weight(&mut g, vec![w_cols, rank.into()], dt_w);
    let (down, inj) = push_down_inj(
        &mut g,
        hn,
        w_dn,
        w_inj,
        with_last(&batch, rank),
        with_last(&batch, 4u64),
    );
    let mixed = push_up_mix(&mut g, down, hn, w_up, &batch, hidden);
    finish(g, vec![(hd, dt_hn)], &[mixed, inj])
}

fn make_tensor(shape: Vec<usize>, dt: DType, rng: &mut Noise, scale: f32) -> Tensor {
    let vals: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.draw() * scale)
        .collect();
    if dt != DType::Bf16 {
        return Tensor::f32(shape, vals);
    }
    let bytes: Vec<u8> = vals
        .into_iter()
        .flat_map(|v| Bf16::from(v).0.to_le_bytes())
        .collect();
    Tensor::from_bytes(shape, DType::Bf16, &bytes)
}

fn gb10_platform() -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        ..Platform::host(Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        })
    }
}

fn with_matmul_exact(mut g: Graph, which: usize) -> Graph {
    let mm_idx = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.op == Op::Matmul)
        .nth(which)
        .expect("missing Matmul")
        .0;
    let id = NodeId(mm_idx as u32);
    g.regions.push(Region {
        kind: Composite::Layer,
        start: id,
        end: NodeId(id.0 + 1),
        inputs: g.nodes[mm_idx].args.clone(),
        outputs: vec![id],
    });
    g
}

fn export_matmuls(mut g: Graph) -> Graph {
    let mats = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.op == Op::Matmul)
        .map(|(i, _)| Output {
            role: Role::Logits,
            node: NodeId(i as u32),
        });
    g.entries[0].outputs.extend(mats);
    g
}

fn hc_down_inject_graph(k: u64, n_dn: u64, n_inj: u64, dt_hn: DType, dt_w: DType) -> Graph {
    let r = DimExpr::from(Rows);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let (hd, dd, id) = (
        vec![r.clone(), k.into()],
        vec![r.clone(), n_dn.into()],
        vec![r.clone(), n_inj.into()],
    );
    let hn = push_input(&mut g, 0, &hd, dt_hn);
    let w_dn = push_weight(&mut g, vec![n_dn.into(), k.into()], dt_w);
    let w_inj = push_weight(&mut g, vec![n_inj.into(), k.into()], dt_w);
    let (down, inj) = push_down_inj(&mut g, hn, w_dn, w_inj, dd.clone(), id);
    let down_out = push(
        &mut g,
        Op::Row(Row(vec![Stage::Scale(1.0)])),
        vec![down],
        dd,
        DType::F32,
    );
    finish(g, vec![(hd, dt_hn)], &[down_out, inj])
}

#[test]
fn hc_mix_select() {
    let src = tessera_lower::module::MODULES
        .iter()
        .find(|m| m.file == "hc_mix.cu")
        .expect("hc_mix.cu registered")
        .text();
    for sym in [
        "cuda_hc_down_inject_f32",
        "cuda_hc_down_inject_bf16",
        "cuda_hc_up_mix_f32",
        "cuda_hc_up_mix_bf16",
        "cuda_hc_up_mix_dec_f32_m1",
        "cuda_hc_up_mix_dec_f32_m8",
        "cuda_hc_up_mix_dec_bf16_m1",
        "cuda_hc_up_mix_dec_bf16_m8",
        "cuda_hc_up_mix_dec_bf16_m16",
    ] {
        assert!(src.contains(sym), "missing {sym}");
    }
    let s = Settings::default();
    let dev_exact = Device::guess(&s)
        .on(gb10_platform())
        .pinned(Pins::all(BF16_FORM));
    let dev_bf16 = dev_exact.clone().with_compute(Compute::Bf16);
    let rules = |g: &Graph, r: u64, d: &Device| -> Vec<&'static str> {
        lower(g, 0, &[(Rows, r)], d)
            .unwrap()
            .steps
            .iter()
            .map(|st| st.rule)
            .collect()
    };

    let g_up_f32 = hc_up_mix_graph(2560, 320, DType::F32, DType::F32, DType::Bf16, None);
    let g_pre_f32 = hc_pre_graph(2560, 320, DType::F32, DType::Bf16, None);

    // Compute::Exact rejects F32 activations with BF16 weights.
    assert!(!rules(&g_up_f32, 2048, &dev_exact).contains(&"cuda_hc_up_mix"));
    assert!(
        !rules(&g_pre_f32, 2048, &dev_exact)
            .iter()
            .any(|&r| r == "cuda_hc_down_inject" || r == "cuda_hc_up_mix")
    );

    // Compute::Exact allows BF16 activations with BF16 weights.
    let g_up_bf = hc_up_mix_graph(2560, 320, DType::Bf16, DType::Bf16, DType::Bf16, None);
    assert_eq!(rules(&g_up_bf, 2048, &dev_exact), vec!["cuda_hc_up_mix"]);
    let dev_exact_bf = Device::guess(&s)
        .on(gb10_platform())
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM));
    let g_pre_bf = hc_pre_graph(2560, 320, DType::Bf16, DType::Bf16, None);
    assert_eq!(
        rules(&g_pre_bf, 2048, &dev_exact_bf),
        vec!["cuda_hc_down_inject", "cuda_hc_up_mix"]
    );

    // Compute::Bf16 selects both rules on F32 activations.
    assert_eq!(rules(&g_up_f32, 2048, &dev_bf16), vec!["cuda_hc_up_mix"]);
    assert_eq!(
        rules(&g_pre_f32, 2048, &dev_bf16),
        vec!["cuda_hc_down_inject", "cuda_hc_up_mix"]
    );

    // Decode rows 1..=31 select exact or TC path.
    for rows in [1u64, 2, 4, 6, 8, 12, 16, 24, 31] {
        for (tag, graph, dev) in [
            ("f32/bf16", &g_up_f32, &dev_bf16),
            ("bf16/exact", &g_up_bf, &dev_exact_bf),
            ("bf16/bf16", &g_up_bf, &dev_bf16),
        ] {
            assert_eq!(
                rules(graph, rows, dev),
                vec!["cuda_hc_up_mix"],
                "rows={rows} {tag}"
            );
        }
        assert_eq!(
            rules(&g_up_f32, rows, &dev_exact).contains(&"cuda_hc_up_mix"),
            rows <= 8,
            "rows={rows} f32/exact"
        );
    }

    // Pre-Ampere sm_75 declines cuda_hc_up_mix across decode and prefill.
    let sm75 = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_75".into(),
        name: "NVIDIA T4".into(),
        driver: String::new(),
        limits: Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 320e9,
        integrated: false,
        memory: 16 << 30,
    });
    assert!(sm75.bf16_tile().is_none());
    let dev_sm75 = Device::guess(&s)
        .on(sm75)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    for rows in [1u64, 2, 4, 8, 12, 16, 24, 31, 32] {
        for (tag, graph) in [("f32", &g_up_f32), ("bf16", &g_up_bf)] {
            assert!(
                !rules(graph, rows, &dev_sm75).contains(&"cuda_hc_up_mix"),
                "sm_75 must decline cuda_hc_up_mix for rows={rows} {tag}"
            );
        }
    }

    // Per-node Compute::Exact override rejects each matmul.
    let scoped_recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    };
    let dev_scoped = Device::guess(&s).on(gb10_platform()).with(&scoped_recipe);
    for (which, banned) in [
        (0usize, "cuda_hc_down_inject"),
        (1, "cuda_hc_down_inject"),
        (2, "cuda_hc_up_mix"),
    ] {
        let gs = with_matmul_exact(g_pre_f32.clone(), which);
        assert!(
            !rules(&gs, 2048, &dev_scoped).contains(&banned),
            "per-node Exact on matmul[{which}] must reject {banned}"
        );
    }
}

fn cuda_dev(
    settings: &Settings,
    platform: &Platform,
    bf16_act: bool,
    bf16_out: bool,
    compute: Compute,
) -> Device {
    let mut pins = Pins::all(BF16_FORM);
    if bf16_act {
        pins.activations = BF16_FORM;
    }
    if bf16_out {
        pins.outputs = BF16_FORM;
    }
    Device::guess(settings)
        .with_compute(compute)
        .pinned(pins)
        .on(platform.clone())
}

fn run_plan(plan: Plan, weights: &[Tensor], inputs: &[Tensor], settings: &Settings) -> Vec<Tensor> {
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    runner
        .run(&inputs.iter().map(Tensor::view).collect::<Vec<_>>())
        .unwrap()
}

fn check_parity(
    plans: [Plan; 2],
    g_ref: &Graph,
    weights: &[Tensor],
    inputs: &[Tensor],
    settings: &Settings,
    outs: &[(&str, f32, f32)],
) {
    let wide = |ts: &[Tensor]| -> Vec<Tensor> {
        ts.iter()
            .map(|t| Tensor::f32(t.shape.to_vec(), t.view().to_f32().unwrap()))
            .collect()
    };
    let want = run(g_ref, &wide(weights), 0, &wide(inputs)).unwrap();
    let [got, got_par] = plans.map(|p| run_plan(p, weights, inputs, settings));
    for (oi, &(label, tol, min_cos)) in outs.iter().enumerate() {
        let gv = got[oi].view().to_f32().unwrap();
        let pv = got_par[oi].view().to_f32().unwrap();
        let wv = want[oi].floats().unwrap();
        let (d_fp, c_fp) = (max_abs_diff(&gv, wv), cosine_f32(&gv, wv));
        let (d_par, c_par) = (max_abs_diff(&gv, &pv), cosine_f32(&gv, &pv));
        eprintln!(
            "{label}: vs_parent(max_abs={d_par:.6e}, cos={c_par:.7}) vs_fp32(max_abs={d_fp:.6e}, cos={c_fp:.7})"
        );
        assert!(d_fp <= tol && c_fp >= min_cos && d_par <= tol && c_par >= min_cos);
    }
}

#[test]
fn hc_mix_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = lower(
        &hc_up_mix_graph(64, 64, DType::F32, DType::F32, DType::Bf16, None),
        0,
        &[(Rows, 64)],
        &Device::guess(&settings)
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(BF16_FORM)),
    )
    .unwrap();
    let no_dev = |s: String| s.contains("NO_DEVICE") || s.contains("unavailable");
    let platform = match open(probe, &settings) {
        Ok(exe) if exe.platform().bf16_tile().is_some() => exe.platform(),
        Ok(_) => return,
        Err(e) if no_dev(e.to_string()) => return,
        Err(e) => panic!("cuda probe failed: {e}"),
    };
    let mut rng = Noise(9191);

    use Compute::{Bf16 as CBf16, Exact};
    use DType::{Bf16, F32};
    let lower_pair = |g: &Graph, rows: usize, dev: &Device, want: &[&str], exact: bool| {
        let plan = lower(g, 0, &[(Rows, rows as u64)], dev).unwrap();
        let rules: Vec<_> = plan.steps.iter().map(|st| st.rule).collect();
        if exact {
            assert_eq!(rules, want);
        } else {
            assert!(want.iter().all(|r| rules.contains(r)));
        }
        let par = lower(&export_matmuls(g.clone()), 0, &[(Rows, rows as u64)], dev).unwrap();
        assert!(!par.steps.iter().any(|st| want.contains(&st.rule)));
        [plan, par]
    };

    let up_cases: &[(usize, usize, usize, DType, DType, bool, Compute)] = &[
        (1, 96, 48, F32, F32, false, Exact),
        (1, 2560, 320, Bf16, Bf16, true, Exact),
        (1, 128, 640, Bf16, Bf16, true, Exact),
        (1, 128, 640, F32, F32, false, Exact),
        (6, 2560, 320, Bf16, Bf16, true, Exact),
        (8, 2560, 320, F32, F32, false, Exact),
        (8, 2560, 320, Bf16, F32, false, Exact),
        (16, 128, 320, F32, F32, true, CBf16),
        (16, 2560, 320, Bf16, Bf16, true, Exact),
        (31, 96, 48, F32, Bf16, false, CBf16),
        (31, 128, 320, Bf16, Bf16, true, Exact),
        (33, 96, 48, F32, F32, false, CBf16),
        (130, 128, 320, F32, F32, false, CBf16),
        (130, 128, 320, Bf16, F32, false, Exact),
        (130, 128, 320, Bf16, Bf16, true, Exact),
    ];
    for &(rows, h, r, dt_down, dt_hn, bf16_out, compute) in up_cases {
        let g = hc_up_mix_graph(h as u64, r as u64, dt_down, dt_hn, Bf16, None);
        let g_ref = hc_up_mix_graph(h as u64, r as u64, F32, F32, F32, None);
        let dev = cuda_dev(&settings, &platform, false, bf16_out, compute);
        let plans = lower_pair(&g, rows, &dev, &["cuda_hc_up_mix"], true);
        let down_in = make_tensor(vec![rows, r], dt_down, &mut rng, 0.25);
        let hn_in = make_tensor(vec![rows, 4 * h], dt_hn, &mut rng, 0.5);
        let w_up = make_tensor(vec![4 * h, r], Bf16, &mut rng, 0.2);
        let tag = format!(
            "hc_up_mix_parity rows={rows} hidden={h} rank={r} dt_down={dt_down:?} dt_hn={dt_hn:?} bf16_out={bf16_out}"
        );
        check_parity(
            plans,
            &g_ref,
            &[w_up],
            &[down_in, hn_in],
            &settings,
            &[(&tag, 2e-2, 0.9999)],
        );
    }

    let pre_cases: &[(usize, usize, usize, DType, bool, Compute)] = &[
        (33, 96, 48, F32, false, CBf16),
        (130, 128, 320, F32, false, CBf16),
        (130, 128, 320, Bf16, false, CBf16),
        (130, 128, 320, Bf16, true, Exact),
    ];
    for &(rows, h, r, dt_hn, bf16_store, compute) in pre_cases {
        let g = hc_pre_graph(h as u64, r as u64, dt_hn, Bf16, None);
        let g_ref = hc_pre_graph(h as u64, r as u64, F32, F32, None);
        let dev = cuda_dev(&settings, &platform, bf16_store, bf16_store, compute);
        let plans = lower_pair(
            &g,
            rows,
            &dev,
            &["cuda_hc_down_inject", "cuda_hc_up_mix"],
            true,
        );
        let k = 4 * h;
        let hn_in = make_tensor(vec![rows, k], dt_hn, &mut rng, 0.4);
        let w_dn = make_tensor(vec![r, k], Bf16, &mut rng, 0.15);
        let w_inj = make_tensor(vec![4, k], Bf16, &mut rng, 0.15);
        let w_up = make_tensor(vec![k, r], Bf16, &mut rng, 0.15);
        let sfx =
            format!("rows={rows} hidden={h} rank={r} dt_hn={dt_hn:?} bf16_store={bf16_store}");
        let (t0, t1) = (
            format!("hc_pre_parity mixed {sfx}"),
            format!("hc_pre_parity inj {sfx}"),
        );
        check_parity(
            plans,
            &g_ref,
            &[w_dn, w_inj, w_up],
            &[hn_in],
            &settings,
            &[(&t0, 2.5e-2, 0.9995), (&t1, 2.5e-2, 0.9995)],
        );
    }

    // Odd/tail column dimensions for cuda_hc_down_inject (rows=33, k=384, n_dn=37, n_inj=3).
    for &(dt_hn, bf16_store, compute) in &[(F32, false, CBf16), (Bf16, true, Exact)] {
        let (rows, k, n_dn, n_inj) = (33usize, 384usize, 37usize, 3usize);
        let g = hc_down_inject_graph(k as u64, n_dn as u64, n_inj as u64, dt_hn, Bf16);
        let g_ref = hc_down_inject_graph(k as u64, n_dn as u64, n_inj as u64, F32, F32);
        let dev = cuda_dev(&settings, &platform, bf16_store, bf16_store, compute);
        let plans = lower_pair(&g, rows, &dev, &["cuda_hc_down_inject"], false);
        let hn_in = make_tensor(vec![rows, k], dt_hn, &mut rng, 0.4);
        let w_dn = make_tensor(vec![n_dn, k], Bf16, &mut rng, 0.15);
        let w_inj = make_tensor(vec![n_inj, k], Bf16, &mut rng, 0.15);
        let sfx = format!(
            "rows={rows} k={k} n_dn={n_dn} n_inj={n_inj} dt_hn={dt_hn:?} bf16_store={bf16_store}"
        );
        let (t0, t1) = (
            format!("hc_di_tail_parity down {sfx}"),
            format!("hc_di_tail_parity inj {sfx}"),
        );
        check_parity(
            plans,
            &g_ref,
            &[w_dn, w_inj],
            &[hn_in],
            &settings,
            &[(&t0, 2.5e-2, 0.9995), (&t1, 2.5e-2, 0.9995)],
        );
    }
}

#[test]
fn hc_mix_knobs_scope() {
    assert_eq!(
        tessera_lower::module::bare_bounds(include_str!("../../src/hc_mix.cu"), Backend::Cuda),
        0
    );
    assert!(tessera_lower::knob_faults().is_empty());

    let dev = Device::guess(&Settings::default())
        .on(gb10_platform())
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM))
        .with_compute(Compute::Bf16);
    let with_k = |spec: &str| {
        let mut d = dev.clone();
        d.knobs.parse(spec).unwrap();
        d
    };
    let src_of = |g: &Graph, rows: u64, d: &Device, rule: &str| -> (&'static str, u64) {
        let plan = lower(g, 0, &[(Rows, rows)], d).unwrap();
        let step = plan.steps.iter().find(|s| s.rule == rule).expect("rule");
        let tessera_lower::Source::Fixed { text, .. } = step.kernel.source() else {
            return ("", step.kernel.load_key().unwrap());
        };
        (text[Backend::Cuda], step.kernel.load_key().unwrap())
    };

    // Default defines, overrides, and plan-Rows scoping (not 2*Rows operator extent).
    let bf = DType::Bf16;
    let g_pre = hc_pre_graph(2560, 320, bf, bf, None);
    let g_pre2 = hc_pre_graph(2560, 320, bf, bf, Some(2));
    let g_up = hc_up_mix_graph(2560, 320, bf, bf, bf, None);
    let g_up2 = hc_up_mix_graph(2560, 320, bf, bf, bf, Some(2));
    let cases = [
        (
            &g_pre,
            &g_pre2,
            64u64,
            32u64,
            "cuda_hc_down_inject",
            "hcm_groups",
            "HCM_GROUPS",
            1,
        ),
        (
            &g_up,
            &g_up2,
            1,
            4,
            "cuda_hc_up_mix",
            "hcm_dec_groups",
            "HCM_DEC_GROUPS",
            5,
        ),
    ];
    for (g, g2, r, r2, rule, k, m, v) in cases {
        let (def_d, ovr_d) = (format!("#define {m} 2\n"), format!("#define {m} {v}\n"));
        let (s_def, k_def) = src_of(g, r, &dev, rule);
        assert!(s_def.contains(&def_d) && s_def.contains("#define HCM_DEC_GROUPS 2\n"));
        let (s_ovr, k_ovr) = src_of(g, r, &with_k(&format!("hc_mix:{k}={v}")), rule);
        assert!(s_ovr.contains(&ovr_d) && k_ovr != k_def);
        for (sc, hit) in [(r2, true), (2 * r2, false)] {
            let d = with_k(&format!("hc_mix:{k}={v},rows={sc}..{sc}"));
            assert_eq!(src_of(g2, r2, &d, rule).0.contains(&ovr_d), hit);
        }
    }
}
