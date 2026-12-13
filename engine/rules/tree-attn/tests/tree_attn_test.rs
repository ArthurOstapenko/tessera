//! Parity tests for tree MLA, GQA, indexer, and compaction.

use tessera_device::Backend;
use tessera_graph::{
    Act,
    DType::{self, F32, U32},
    Dim, DimExpr,
    DimName::{Context, Rows, Seqs},
    EntryKind::Step,
    Graph, Mask,
    Placement::Replicated,
    Port, Role, Shape, TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, Load as Stored};
use tessera_lower::{Device, Pins, Plan, Settings, kept, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_trace::Model;
use tessera_tree_attn::tree_meta;

fn ty(dims: Vec<DimExpr>, dtype: DType) -> TensorType {
    TensorType {
        shape: Shape(dims),
        dtype,
        placement: Replicated,
    }
}

fn pt(role: Role, dims: Vec<DimExpr>, dtype: DType) -> Port {
    Port {
        role,
        ty: ty(dims, dtype),
    }
}

fn r1() -> Vec<DimExpr> {
    vec![Rows.into()]
}

fn r2(b: u64) -> Vec<DimExpr> {
    vec![Rows.into(), b.into()]
}

fn r3(a: u64, b: u64) -> Vec<DimExpr> {
    vec![Rows.into(), a.into(), b.into()]
}

fn kv4(h: u64, d: u64) -> Vec<DimExpr> {
    vec![Seqs.into(), Context.into(), h.into(), d.into()]
}

fn det(len: usize, mut s: u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as i32 - (1 << 23)) as f32) * (0.5 / (1u32 << 23) as f32)
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0f32, |acc, (&x, &y)| {
        assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
        acc.max((x - y).abs())
    })
}

fn lin_meta(n: usize) -> Vec<u32> {
    (0..n as u32)
        .flat_map(|i| [0, ((1u64 << (i + 1)) - 1) as u32, 0])
        .collect()
}

fn run_seq(
    settings: &Settings,
    plans: &[&Plan],
    ins: &[&[Tensor]],
    paged: bool,
) -> Vec<Vec<Tensor>> {
    let mut runner = open(plans[0].clone(), settings).unwrap();
    let mut outs = Vec::with_capacity(plans.len());
    for (i, (&plan, &x)) in plans.iter().zip(ins).enumerate() {
        if i > 0 {
            runner.replan(plan).unwrap();
        }
        if paged {
            for t in plan.table.into_iter().chain(plan.index_table) {
                let p = Tensor::u32(vec![t.len], (0..t.len as u32).collect());
                runner.write(t, p.view()).unwrap();
            }
        }
        let vs: Vec<_> = x.iter().map(Tensor::view).collect();
        outs.push(runner.run(&vs).unwrap());
    }
    outs
}

fn model_dims(ctx_max: u64) -> Model {
    Model::new(vec![
        Dim::fixed(Seqs, 1),
        Dim::bounded(Context, ctx_max),
        Dim::bounded(Rows, ctx_max),
    ])
}

fn build_mla_graph(ctx_max: u64, heads: u64, k_dim: u64, picks: Option<u64>) -> Graph {
    let m = model_dims(ctx_max);
    let kv = m.kept(ty(kv4(1, k_dim), F32));
    let mut ports = vec![
        pt(Role::Tokens, r3(heads, k_dim), F32),
        pt(Role::Tokens, r3(1, k_dim), F32),
        pt(Role::Slots, r1(), U32),
        pt(Role::Positions, r1(), U32),
        pt(Role::Allowed, r2(3), U32),
    ];
    if let Some(pk) = picks {
        ports.push(pt(Role::Keys, r2(pk), U32));
    }
    let ins = m.entry_many(Step, &ports);
    let ka = ins[1].append(&kv, [&ins[2], &ins[3]]);
    let ids = picks.map(|_| &ins[5]);
    let att = m.attend_tree_rows(
        Mask::Causal,
        0.125,
        [&ins[0], &ka, &ka],
        [&ins[2], &ins[3]],
        [ids, None],
        &ins[4],
    );
    let out = if k_dim > 512 {
        att.slice(2, 0u64, 512u64)
    } else {
        att
    };
    let _ = m.finish([(Role::Logits, &out)]);
    let [cs, csrc, cdst] = m.entry(
        Step,
        [
            pt(Role::Slots, r1(), U32),
            pt(Role::Positions, r1(), U32),
            pt(Role::Positions, r1(), U32),
        ],
    );
    let comp = m.compact_kept(&kv, &cs, &csrc, &cdst);
    m.finish([(Role::Logits, &comp)])
}

fn check_mla_compact(
    settings: &Settings,
    kv_form: &'static dyn Stored,
    k_dim: usize,
    paged: bool,
    picked: bool,
) {
    let (prefix, heads) = (16usize, 8usize);
    let parents: &[i32] = &[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7];
    let m = parents.len();
    let g = build_mla_graph(64, heads as u64, k_dim as u64, picked.then_some(16));
    let mut pins = Pins::all(F32_FORM);
    pins.kept = kv_form;
    let mut dev = Device::guess(settings).pinned(pins);
    if paged {
        dev.kept = &kept::PAGED16;
    }
    let p_pre = lower(
        &g,
        0,
        &[(Rows, prefix as u64), (Context, prefix as u64)],
        &dev,
    )
    .unwrap();
    let p_tree = lower(
        &g,
        0,
        &[(Rows, m as u64), (Context, (prefix + m) as u64)],
        &dev,
    )
    .unwrap();
    let p_comp = lower(&g, 1, &[(Rows, 4)], &dev).unwrap();
    let p_dec = lower(&g, 0, &[(Rows, 1), (Context, (prefix + 5) as u64)], &dev).unwrap();
    if settings.gpu() == Some(Backend::Cuda) {
        assert!(
            p_tree
                .steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_tree_mla_attend")
        );
        assert!(
            p_comp
                .steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_kv_compact")
        );
    }
    let mk_step = |r: usize, pos: Vec<u32>, meta: Vec<u32>, hi: usize, seed: u64| {
        let mut xs = vec![
            Tensor::f32(vec![r, heads, k_dim], det(r * heads * k_dim, seed)),
            Tensor::f32(vec![r, 1, k_dim], det(r * k_dim, seed + 1)),
            Tensor::u32(vec![r], vec![0; r]),
            Tensor::u32(vec![r], pos),
            Tensor::u32(vec![r, 3], meta),
        ];
        if picked {
            let ids = (0..r)
                .flat_map(|_| (0..16usize).map(move |j| ((j * 2) % hi) as u32))
                .collect();
            xs.push(Tensor::u32(vec![r, 16], ids));
        }
        xs
    };
    let pre = mk_step(
        prefix,
        (0..prefix as u32).collect(),
        lin_meta(prefix),
        prefix,
        1,
    );
    let tpos = (0..m as u32).map(|i| prefix as u32 + i).collect();
    let tr = mk_step(m, tpos, tree_meta(prefix as u32, parents), prefix + m, 3);
    let dec = mk_step(
        1,
        vec![(prefix + 4) as u32],
        vec![(prefix + 4) as u32, 1, 0],
        prefix + 5,
        5,
    );
    let comp = vec![
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], [0, 2, 5, 9].map(|d| prefix as u32 + d).to_vec()),
        Tensor::u32(vec![4], [0, 1, 2, 3].map(|d| prefix as u32 + d).to_vec()),
    ];
    let mut store = Store::default();
    let _ = run_kept(&g, &[], &mut store, 0, &pre).unwrap();
    let exp_tree = run_kept(&g, &[], &mut store, 0, &tr).unwrap();
    let _ = run_kept(&g, &[], &mut store, 1, &comp).unwrap();
    let exp_dec = run_kept(&g, &[], &mut store, 0, &dec).unwrap();

    let got = run_seq(
        settings,
        &[&p_pre, &p_tree, &p_comp, &p_dec],
        &[&pre, &tr, &comp, &dec],
        paged,
    );
    let tol = match kv_form.name() {
        "f32" => 1e-5,
        "bf16" => 5e-3,
        "fp8" => 5e-2,
        _ => 1.5e-1,
    };
    let d1 = max_diff(got[1][0].floats().unwrap(), exp_tree[0].floats().unwrap());
    let d2 = max_diff(got[3][0].floats().unwrap(), exp_dec[0].floats().unwrap());
    assert!(d1 <= tol && d2 <= tol, "diff {d1}, {d2} > {tol}");
}

fn check_mla_tc(
    settings: &Settings,
    (heads, k_dim): (usize, usize),
    kv_form: &'static dyn Stored,
    io_form: &'static dyn Stored,
    prefix: usize,
    paged: bool,
    picked: Option<usize>,
) {
    let want_kernel = match heads {
        16 => "cuda_tree_mla16_attend",
        32 => "cuda_tree_mla32_attend",
        _ => "cuda_tree_mla64_attend",
    };
    let parents: &[i32] = &[-1, 0, 0, 1, 1, 2, 3, 4];
    let m = parents.len();
    let ctx_max = (prefix + m + 16) as u64;
    let g = build_mla_graph(
        ctx_max,
        heads as u64,
        k_dim as u64,
        picked.map(|p| p as u64),
    );
    let mut pins = Pins::all(io_form);
    pins.kept = kv_form;
    let mut dev = Device::guess(settings).pinned(pins);
    if paged {
        dev.kept = &kept::PAGED16;
    }
    let p_pre = lower(
        &g,
        0,
        &[(Rows, prefix as u64), (Context, prefix as u64)],
        &dev,
    )
    .unwrap();
    let p_tree = lower(
        &g,
        0,
        &[(Rows, m as u64), (Context, (prefix + m) as u64)],
        &dev,
    )
    .unwrap();
    if settings.gpu() == Some(Backend::Cuda) {
        let names: Vec<_> = p_tree.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&want_kernel),
            "expected {want_kernel} for {} (io={}), got {names:?}",
            kv_form.name(),
            io_form.name()
        );
        if picked.unwrap_or(prefix + m) > 256 {
            assert!(
                names.contains(&"cuda_tree_attn_reduce"),
                "expected split-K reduce, got {names:?}"
            );
        }
    }
    let mk_step = |r: usize, pos: Vec<u32>, meta: Vec<u32>, hi: usize, seed: u64| {
        let mut xs = vec![
            Tensor::f32(vec![r, heads, k_dim], det(r * heads * k_dim, seed)),
            Tensor::f32(vec![r, 1, k_dim], det(r * k_dim, seed + 1)),
            Tensor::u32(vec![r], vec![0; r]),
            Tensor::u32(vec![r], pos),
            Tensor::u32(vec![r, 3], meta),
        ];
        if let Some(pk) = picked {
            let ids = (0..r)
                .flat_map(|_| (0..pk).map(move |j| ((j * 3) % hi) as u32))
                .collect();
            xs.push(Tensor::u32(vec![r, pk], ids));
        }
        xs
    };
    let pre_meta: Vec<u32> = (0..prefix as u32).flat_map(|i| [i + 1, 0, 0]).collect();
    let pre = mk_step(prefix, (0..prefix as u32).collect(), pre_meta, prefix, 31);
    let tpos = (0..m as u32).map(|i| prefix as u32 + i).collect();
    let tr = mk_step(m, tpos, tree_meta(prefix as u32, parents), prefix + m, 37);
    let mut store = Store::default();
    let _ = run_kept(&g, &[], &mut store, 0, &pre).unwrap();
    let exp = run_kept(&g, &[], &mut store, 0, &tr).unwrap();
    let got = run_seq(settings, &[&p_pre, &p_tree], &[&pre, &tr], paged);
    let tol = match kv_form.name() {
        "bf16" => 1e-2,
        "fp8" => 5e-2,
        _ => 1.5e-1,
    };
    let diff = max_diff(got[1][0].floats().unwrap(), exp[0].floats().unwrap());
    assert!(
        diff <= tol,
        "mla64 {} k_dim={k_dim} prefix={prefix} diff {diff} > {tol}",
        kv_form.name()
    );
}

fn check_gqa_indexer(settings: &Settings) {
    let parents: &[i32] = &[-1, 0, 0, 1, 2, 3, 4, 5];
    let (prefix, m) = (8usize, parents.len());
    let dev = Device::guess(settings).pinned(Pins::all(F32_FORM));
    let tree_pos: Vec<u32> = (0..m as u32).map(|i| prefix as u32 + i).collect();
    let tmeta = tree_meta(prefix as u32, parents);

    // GQA with per-head sinks.
    let gm = model_dims(32);
    let (kk, vk) = (gm.kept(ty(kv4(2, 64), F32)), gm.kept(ty(kv4(2, 64), F32)));
    let [q, k, v, s, p, sk, mt] = gm.entry(
        Step,
        [
            pt(Role::Tokens, r3(8, 64), F32),
            pt(Role::Tokens, r3(2, 64), F32),
            pt(Role::Tokens, r3(2, 64), F32),
            pt(Role::Slots, r1(), U32),
            pt(Role::Positions, r1(), U32),
            pt(Role::Tokens, vec![8u64.into()], F32),
            pt(Role::Allowed, r2(3), U32),
        ],
    );
    let (ka, va) = (k.append(&kk, [&s, &p]), v.append(&vk, [&s, &p]));
    let att = gm.attend_tree_rows(
        Mask::Causal,
        0.125,
        [&q, &ka, &va],
        [&s, &p],
        [None, Some(&sk)],
        &mt,
    );
    let g_gqa = gm.finish([(Role::Logits, &att)]);
    let p0 = lower(
        &g_gqa,
        0,
        &[(Rows, prefix as u64), (Context, prefix as u64)],
        &dev,
    )
    .unwrap();
    let p1 = lower(
        &g_gqa,
        0,
        &[(Rows, m as u64), (Context, (prefix + m) as u64)],
        &dev,
    )
    .unwrap();
    if settings.gpu() == Some(Backend::Cuda) {
        assert!(
            p1.steps
                .iter()
                .any(|st| st.kernel.name() == "cuda_tree_gqa_attend")
        );
    }
    let mk_g = |r: usize, pos: Vec<u32>, meta: Vec<u32>, seed: u64| {
        [
            Tensor::f32(vec![r, 8, 64], det(r * 8 * 64, seed)),
            Tensor::f32(vec![r, 2, 64], det(r * 2 * 64, seed + 1)),
            Tensor::f32(vec![r, 2, 64], det(r * 2 * 64, seed + 2)),
            Tensor::u32(vec![r], vec![0; r]),
            Tensor::u32(vec![r], pos),
            Tensor::f32(vec![8], det(8, 13)),
            Tensor::u32(vec![r, 3], meta),
        ]
    };
    let gp = mk_g(prefix, (0..prefix as u32).collect(), lin_meta(prefix), 10);
    let gt = mk_g(m, tree_pos.clone(), tmeta.clone(), 14);
    let mut st = Store::default();
    let _ = run_kept(&g_gqa, &[], &mut st, 0, &gp).unwrap();
    let exp = run_kept(&g_gqa, &[], &mut st, 0, &gt).unwrap();
    let got = run_seq(settings, &[&p0, &p1], &[&gp, &gt], false);
    assert!(max_diff(got[1][0].floats().unwrap(), exp[0].floats().unwrap()) <= 1e-5);

    // Fused DSA Lightning Indexer with exact tree causal mask.
    let g_idx = indexer_graph(32, 32, 128);
    let ip0 = lower(
        &g_idx,
        0,
        &[(Rows, prefix as u64), (Context, prefix as u64)],
        &dev,
    )
    .unwrap();
    let ip1 = lower(
        &g_idx,
        0,
        &[(Rows, m as u64), (Context, (prefix + m) as u64)],
        &dev,
    )
    .unwrap();
    if settings.gpu() == Some(Backend::Cuda) {
        assert!(
            ip1.steps
                .iter()
                .any(|st| st.kernel.name() == "cuda_tree_indexer")
        );
    }
    let x0 = indexer_inputs(
        prefix,
        32,
        128,
        (0..prefix as u32).collect(),
        lin_meta(prefix),
        20,
    );
    let x1 = indexer_inputs(m, 32, 128, tree_pos, tmeta, 23);
    let mut ist = Store::default();
    let _ = run_kept(&g_idx, &[], &mut ist, 0, &x0).unwrap();
    let iexp = run_kept(&g_idx, &[], &mut ist, 0, &x1).unwrap();
    let igot = run_seq(settings, &[&ip0, &ip1], &[&x0, &x1], false);
    assert_scores(
        igot[1][0].floats().unwrap(),
        iexp[0].floats().unwrap(),
        |_| 1e-4,
    );
}

fn indexer_graph(max_ctx: u64, heads: u64, dim: u64) -> Graph {
    let im = model_dims(max_ctx);
    let ik = im.kept(ty(vec![Seqs.into(), Context.into(), dim.into()], F32));
    let [iq, ikin, iw, is, ip, imt] = im.entry(
        Step,
        [
            pt(Role::Tokens, r3(heads, dim), F32),
            pt(Role::Tokens, r2(dim), F32),
            pt(Role::Tokens, r3(1, heads), F32),
            pt(Role::Slots, r1(), U32),
            pt(Role::Positions, r1(), U32),
            pt(Role::Allowed, r2(3), U32),
        ],
    );
    let ik_all = ikin.append(&ik, [&is, &ip]).gather(&is);
    let sc = iq
        .matmul_rows(&ik_all)
        .act(Act::Relu)
        .permute(&[0, 2, 1])
        .matmul_rows(&iw)
        .reshape([Rows, Context])
        .tree_causal(&imt);
    im.finish([(Role::Logits, &sc)])
}

fn indexer_inputs(
    r: usize,
    heads: usize,
    dim: usize,
    pos: Vec<u32>,
    meta: Vec<u32>,
    seed: u64,
) -> [Tensor; 6] {
    [
        Tensor::f32(vec![r, heads, dim], det(r * heads * dim, seed)),
        Tensor::f32(vec![r, dim], det(r * dim, seed + 1)),
        Tensor::f32(vec![r, 1, heads], det(r * heads, seed + 2)),
        Tensor::u32(vec![r], vec![0; r]),
        Tensor::u32(vec![r], pos),
        Tensor::u32(vec![r, 3], meta),
    ]
}

fn assert_scores(got: &[f32], exp: &[f32], tol: impl Fn(f32) -> f32) {
    for (&a, &b) in got.iter().zip(exp) {
        if b.is_infinite() {
            assert!(a.is_infinite() && a.is_sign_negative());
        } else {
            assert!((a - b).abs() <= tol(b), "{a} vs {b}");
        }
    }
}

#[test]
fn tree_indexer_tc_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let (prefix, m, heads, dim) = (16usize, 8usize, 64u64, 128u64);
    let parents: &[i32] = &[-1, 0, 0, 1, 1, 2, 3, 5];
    let g = indexer_graph(2048, heads, dim);
    let plan = |r, c, d: &Device| lower(&g, 0, &[(Rows, r), (Context, c)], d).unwrap();
    let plat = open(plan(1, 1, &Device::guess(&settings)), &settings)
        .unwrap()
        .platform();
    if plat.bf16_tile().is_none() {
        return;
    }
    let tpos: Vec<u32> = (0..m as u32).map(|i| prefix as u32 + i).collect();
    let tmeta = tree_meta(prefix as u32, parents);
    let (h, d) = (heads as usize, dim as usize);
    let x0 = indexer_inputs(
        prefix,
        h,
        d,
        (0..prefix as u32).collect(),
        lin_meta(prefix),
        31,
    );
    let x1 = indexer_inputs(m, h, d, tpos, tmeta, 37);
    fn find_idx(p: &Plan) -> &tessera_lower::Step {
        p.steps
            .iter()
            .find(|s| s.kernel.name() == "cuda_tree_indexer")
            .unwrap()
    }
    let has_mx8 = plat.mxfp8_tile().is_some();
    let mut cases: Vec<(&'static dyn Stored, Option<&str>, &str, f32)> = vec![
        (
            FP8_FORM,
            Some("cuda_tree_indexer:mx8=0"),
            "tree_indexer_tc_fp8",
            0.02,
        ),
        (BF16_FORM, None, "tree_indexer_tc_bf16", 0.02),
    ];
    if has_mx8 {
        cases.push((FP8_FORM, None, "tree_indexer_mx8_fp8", 0.15));
        cases.push((
            FP8_FORM,
            Some("cuda_tree_indexer:qt64_min_rows=8"),
            "tree_indexer_qt64_mx8_fp8",
            0.15,
        ));
    }
    for (form, extra_knob, want, rtol) in cases {
        let mut pins = Pins::all(F32_FORM);
        pins.kept = form;
        let mut dev_tc = Device::default()
            .on(plat.clone())
            .pinned(pins)
            .favoring("cuda_tree_indexer");
        let mut dev_sc = dev_tc.clone();
        if let Some(k) = extra_knob {
            dev_tc.knobs.parse(k).unwrap();
        }
        dev_sc.knobs.parse("cuda_tree_indexer:tc=0").unwrap();
        let (pt0, pt1) = (
            plan(prefix as u64, prefix as u64, &dev_tc),
            plan(m as u64, (prefix + m) as u64, &dev_tc),
        );
        let (ps0, ps1) = (
            plan(prefix as u64, prefix as u64, &dev_sc),
            plan(m as u64, (prefix + m) as u64, &dev_sc),
        );
        let tessera_lower::Source::Fixed { entry, .. } = find_idx(&pt1).kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want);
        let got = run_seq(&settings, &[&pt0, &pt1], &[&x0, &x1], false);
        let exp = run_seq(&settings, &[&ps0, &ps1], &[&x0, &x1], false);
        assert_scores(
            got[1][0].floats().unwrap(),
            exp[1][0].floats().unwrap(),
            |b| b.abs().max(1.0) * rtol,
        );
    }
    if has_mx8 {
        for (qh, want, paged, io) in [
            (32u64, "tree_indexer_qt32_mx8_fp8", true, BF16_FORM),
            (16u64, "tree_indexer_qt16_mx8_fp8", false, F32_FORM),
        ] {
            let (qp, qm) = (132usize, 11usize);
            let qparents: &[i32] = &[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6];
            let qg = indexer_graph(256, qh, 128);
            let mut pins = Pins::all(io);
            pins.kept = FP8_FORM;
            let mut d_qt = Device::default()
                .on(plat.clone())
                .pinned(pins)
                .favoring("cuda_tree_indexer");
            if paged {
                d_qt.kept = &kept::PAGED16;
            }
            let mut d_sc = d_qt.clone();
            d_sc.knobs.parse("cuda_tree_indexer:tc=0").unwrap();
            let qplan = |r, c, d: &Device| lower(&qg, 0, &[(Rows, r), (Context, c)], d).unwrap();
            let (pt0, pt1) = (
                qplan(qp as u64, qp as u64, &d_qt),
                qplan(qm as u64, (qp + qm) as u64, &d_qt),
            );
            let (ps0, ps1) = (
                qplan(qp as u64, qp as u64, &d_sc),
                qplan(qm as u64, (qp + qm) as u64, &d_sc),
            );
            let tessera_lower::Source::Fixed { entry, .. } = find_idx(&pt1).kernel.source() else {
                panic!("expected fixed source");
            };
            assert_eq!(entry, want);
            let qx0 = indexer_inputs(
                qp,
                qh as usize,
                128,
                (0..qp as u32).collect(),
                lin_meta(qp),
                41,
            );
            let qx1 = indexer_inputs(
                qm,
                qh as usize,
                128,
                (0..qm as u32).map(|i| qp as u32 + i).collect(),
                tree_meta(qp as u32, qparents),
                47,
            );
            let got = run_seq(&settings, &[&pt0, &pt1], &[&qx0, &qx1], paged);
            let exp = run_seq(&settings, &[&ps0, &ps1], &[&qx0, &qx1], paged);
            assert_scores(
                got[1][0].floats().unwrap(),
                exp[1][0].floats().unwrap(),
                |b| b.abs().max(1.0) * 0.15,
            );
        }
    }
    let mut pins = Pins::all(F32_FORM);
    pins.kept = FP8_FORM;
    let mut d_mb = Device::default()
        .on(plat)
        .pinned(pins)
        .favoring("cuda_tree_indexer");
    d_mb.knobs.parse("cuda_tree_indexer:min_blocks=3").unwrap();
    d_mb.knobs.parse("cuda_tree_indexer:qt_mx8=0").unwrap();
    d_mb.knobs.parse("cuda_tree_indexer:tile_keys=256").unwrap();
    let entry_of = |p: &Plan| match find_idx(p).kernel.source() {
        tessera_lower::Source::Fixed { text, entry } => (text, entry),
        _ => panic!("expected fixed source"),
    };
    let (text, entry) = entry_of(&plan(64, 2048, &d_mb));
    if has_mx8 {
        assert_eq!(entry, "tree_indexer_mx8_fp8");
    }
    let has = |t: &tessera_lower::ByBackend<&str>, s| t.0.iter().any(|x| x.contains(s));
    assert!(has(&text, "#define TREE_IDX_MIN_BLOCKS 3"));
    if has_mx8 {
        for k in ["qt_mx8=1", "qt_min_blocks=3"] {
            d_mb.knobs.parse(&format!("cuda_tree_indexer:{k}")).unwrap();
        }
        let (text, entry) = entry_of(&plan(64, 2048, &d_mb));
        assert_eq!(entry, "tree_indexer_qt64_mx8_fp8");
        assert!(has(&text, "#define TREE_IDX_QT_MIN_BLOCKS 3"));
    }
    let gl = indexer_graph(32_768, 64, 128);
    let fp8_pins = Pins::all(F32_FORM).kept(FP8_FORM);
    for (chip, ctx, want) in [
        ("sm_121", 16_384u64, "tree_indexer_mx8_fp8"),
        ("sm_121", 24_576, "tree_indexer_qt64_mx8_fp8"),
        ("sm_120", 24_576, "tree_indexer_mx8_fp8"),
    ] {
        let plat = tessera_lower::Platform::preset("cuda", chip).unwrap();
        let dv = Device::default().on(plat).pinned(fp8_pins.clone());
        let pl = lower(&gl, 0, &[(Rows, 8), (Context, ctx)], &dv).unwrap();
        assert_eq!(entry_of(&pl).1, want, "{chip}/{ctx}");
    }
}

fn build_gqa_tc_graph(
    seqs: u64,
    ctx: u64,
    [h, kvh, d]: [u64; 3],
    picks: Option<u64>,
    smode: usize,
) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, ctx),
    ]);
    let (kk, vk) = (m.kept(ty(kv4(kvh, d), F32)), m.kept(ty(kv4(kvh, d), F32)));
    let mut ports = vec![
        pt(Role::Tokens, r3(h, d), F32),
        pt(Role::Tokens, r3(kvh, d), F32),
        pt(Role::Tokens, r3(kvh, d), F32),
        pt(Role::Slots, r1(), U32),
        pt(Role::Positions, r1(), U32),
        pt(Role::Allowed, r2(3), U32),
    ];
    let sk = (smode > 0).then(|| {
        let dims = if smode == 2 { r2(h) } else { vec![h.into()] };
        ports.push(pt(Role::Tokens, dims, F32));
        ports.len() - 1
    });
    let pk_i = picks.map(|pk| {
        ports.push(pt(Role::Keys, r2(pk), U32));
        ports.len() - 1
    });
    let ins = m.entry_many(Step, &ports);
    let (ka, va) = (
        ins[1].append(&kk, [&ins[3], &ins[4]]),
        ins[2].append(&vk, [&ins[3], &ins[4]]),
    );
    let att = m.attend_tree_rows(
        Mask::Causal,
        1.0 / (d as f32).sqrt(),
        [&ins[0], &ka, &va],
        [&ins[3], &ins[4]],
        [pk_i.map(|i| &ins[i]), sk.map(|i| &ins[i])],
        &ins[5],
    );
    m.finish([(Role::Logits, &att)])
}

#[test]
fn tree_gqa_tc_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let gp = build_gqa_tc_graph(1, 32, [8, 2, 64], None, 0);
    let p0 = lower(
        &gp,
        0,
        &[(Rows, 1), (Context, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let plat = open(p0, &settings).unwrap().platform();
    if plat.bf16_tile().is_none() {
        return;
    }
    let parents: &[i32] = &[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7];
    let mut cases: Vec<([usize; 7], &'static dyn Stored, &str, &str)> = vec![
        (
            [16, 2, 64, 64, 11, 1, 0],
            BF16_FORM,
            "",
            "tree_gqa_tc_bf16_d64",
        ),
        (
            [32, 4, 128, 288, 10, 2, 1],
            BF16_FORM,
            "",
            "tree_gqa_tc_bf16_d128",
        ),
        (
            [32, 4, 128, 288, 8, 1, 1],
            FP8_FORM,
            "cuda_tree_attn:gqa_mx8=0",
            "tree_gqa_tc_fp8_d128",
        ),
        (
            [16, 2, 256, 288, 8, 1, 1],
            BF16_FORM,
            "",
            "tree_gqa_tc_bf16_d256",
        ),
        (
            [16, 2, 256, 288, 8, 0, 0],
            FP8_FORM,
            "cuda_tree_attn:gqa_mx8=0",
            "tree_gqa_tc_fp8_d256",
        ),
    ];
    if plat.mxfp8_tile().is_some() {
        cases.extend([
            (
                [8, 8, 64, 288, 12, 0, 1],
                FP8_FORM,
                "",
                "tree_gqa_tc_fp8_d64",
            ),
            (
                [32, 4, 128, 288, 8, 1, 1],
                FP8_FORM,
                "",
                "tree_gqa_tc_fp8_d128",
            ),
            (
                [16, 2, 128, 96, 8, 0, 65],
                FP8_FORM,
                "",
                "tree_gqa_tc_fp8_d128",
            ),
            (
                [16, 2, 256, 288, 8, 0, 0],
                FP8_FORM,
                "",
                "tree_gqa_tc_fp8_d256",
            ),
        ]);
    }
    for ([h, kvh, d, pre_n, m, sm, fl], kv_f, knob, want) in cases {
        let (paged, picks) = (fl & 1 != 0, (fl > 1).then_some(fl & !1));
        let g = build_gqa_tc_graph(
            1,
            (pre_n + m + 16) as u64,
            [h as u64, kvh as u64, d as u64],
            picks.map(|p| p as u64),
            sm,
        );
        let mut pins = Pins::all(if sm == 0 { F32_FORM } else { BF16_FORM });
        pins.kept = kv_f;
        let mut dtc = Device::default().on(plat.clone()).pinned(pins);
        if paged {
            dtc.kept = &kept::PAGED16;
        }
        let mut dsc = dtc.clone();
        if !knob.is_empty() {
            dtc.knobs.parse(knob).unwrap();
        }
        dsc.knobs.parse("cuda_tree_attn:gqa_tc=0").unwrap();
        let (rn, cn) = (pre_n as u64, (pre_n + m) as u64);
        let p0 = lower(&g, 0, &[(Rows, rn), (Context, rn)], &dtc).unwrap();
        let p1 = lower(&g, 0, &[(Rows, m as u64), (Context, cn)], &dtc).unwrap();
        let ps = lower(&g, 0, &[(Rows, m as u64), (Context, cn)], &dsc).unwrap();
        let st = p1
            .steps
            .iter()
            .find(|s| s.kernel.name() == "cuda_tree_gqa_attend")
            .unwrap();
        let tessera_lower::Source::Fixed { entry, .. } = st.kernel.source() else {
            panic!()
        };
        assert_eq!(entry, want);
        let mk = |r: usize, pos: Vec<u32>, meta: Vec<u32>, hi: usize, sd: u64| {
            let mut xs = vec![
                Tensor::f32(vec![r, h, d], det(r * h * d, sd)),
                Tensor::f32(vec![r, kvh, d], det(r * kvh * d, sd + 1)),
                Tensor::f32(vec![r, kvh, d], det(r * kvh * d, sd + 2)),
                Tensor::u32(vec![r], vec![0; r]),
                Tensor::u32(vec![r], pos),
                Tensor::u32(vec![r, 3], meta),
            ];
            if sm > 0 {
                let sdim = if sm == 2 { vec![r, h] } else { vec![h] };
                xs.push(Tensor::f32(
                    sdim,
                    det(if sm == 2 { r * h } else { h }, sd + 3),
                ));
            }
            if let Some(pk) = picks {
                let ids = (0..r).flat_map(|_| (0..pk).map(move |j| ((j * 3) % hi) as u32));
                xs.push(Tensor::u32(vec![r, pk], ids.collect()));
            }
            xs
        };
        let pm = (0..pre_n as u32).flat_map(|i| [i + 1, 0, 0]).collect();
        let x0 = mk(pre_n, (0..pre_n as u32).collect(), pm, pre_n, 41);
        let x1 = mk(
            m,
            (0..m as u32).map(|i| pre_n as u32 + i).collect(),
            tree_meta(pre_n as u32, &parents[..m]),
            pre_n + m,
            47,
        );
        let got = run_seq(&settings, &[&p0, &p1], &[&x0, &x1], paged);
        let exp = run_seq(&settings, &[&p0, &ps], &[&x0, &x1], paged);
        assert!(
            max_diff(got[1][0].floats().unwrap(), exp[1][0].floats().unwrap())
                <= if kv_f.name() == "bf16" { 1e-2 } else { 5e-2 }
        );
    }
    let gms = build_gqa_tc_graph(2, 64, [16, 4, 128], None, 1);
    let pos0: Vec<u32> = (0..8).chain(0..8).collect();
    let mk_ms = |r: usize, sl: Vec<u32>, pos: Vec<u32>, mt: Vec<u32>, sd: u64| {
        [
            Tensor::f32(vec![r, 16, 128], det(r * 2048, sd)),
            Tensor::f32(vec![r, 4, 128], det(r * 512, sd + 1)),
            Tensor::f32(vec![r, 4, 128], det(r * 512, sd + 2)),
            Tensor::u32(vec![r], sl),
            Tensor::u32(vec![r], pos),
            Tensor::u32(vec![r, 3], mt),
            Tensor::f32(vec![16], det(16, sd + 3)),
        ]
    };
    let s0 = [0; 8].into_iter().chain([1; 8]).collect();
    let m0 = pos0.iter().flat_map(|&p| [p + 1, 0, 0]).collect();
    let pre = mk_ms(16, s0, pos0, m0, 71);
    let m1 = vec![8, 1, 0, 8, 1, 0, 8, 3, 0, 8, 3, 0, 8, 7, 0, 8, 5, 0];
    let dec = mk_ms(6, vec![0, 1, 0, 1, 1, 0], vec![8, 8, 9, 9, 10, 10], m1, 75);
    for kv_f in [BF16_FORM, FP8_FORM] {
        let mut pins = Pins::all(BF16_FORM);
        pins.kept = kv_f;
        let dtc = Device::default().on(plat.clone()).pinned(pins);
        let mut dsc = dtc.clone();
        dsc.knobs.parse("cuda_tree_attn:gqa_tc=0").unwrap();
        let p0 = lower(&gms, 0, &[(Rows, 16), (Context, 8)], &dtc).unwrap();
        let p1 = lower(&gms, 0, &[(Rows, 6), (Context, 12)], &dtc).unwrap();
        let ps = lower(&gms, 0, &[(Rows, 6), (Context, 12)], &dsc).unwrap();
        let got = run_seq(&settings, &[&p0, &p1], &[&pre, &dec], false);
        let exp = run_seq(&settings, &[&p0, &ps], &[&pre, &dec], false);
        let tol = if kv_f.name() == "bf16" { 1e-2 } else { 5e-2 };
        assert!(max_diff(got[1][0].floats().unwrap(), exp[1][0].floats().unwrap()) <= tol);
    }
    let mut pins = Pins::all(BF16_FORM);
    pins.kept = BF16_FORM;
    let mut dmb = Device::default().on(plat).pinned(pins);
    dmb.knobs
        .parse("cuda_tree_attn:gqa_tc_min_blocks=3")
        .unwrap();
    let pmb = lower(&gp, 0, &[(Rows, 8), (Context, 32)], &dmb).unwrap();
    let st = pmb
        .steps
        .iter()
        .find(|s| s.kernel.name() == "cuda_tree_gqa_attend")
        .unwrap();
    let tessera_lower::Source::Fixed { text, entry } = st.kernel.source() else {
        panic!()
    };
    assert_eq!(entry, "tree_gqa_tc_bf16_d64");
    assert!(
        text.0
            .iter()
            .any(|s| s.contains("#define TREE_GQA_TC_MIN_BLOCKS 3"))
    );
}

#[test]
fn tree_attn_parity() {
    for settings in runs() {
        check_mla_compact(&settings, F32_FORM, 576, false, false);
        check_mla_compact(&settings, F32_FORM, 576, false, true);
        check_mla_compact(&settings, BF16_FORM, 576, false, false);
        check_mla_compact(&settings, FP8_FORM, 576, false, true);
        check_mla_compact(&settings, INT4_FORM, 576, false, false);
        check_mla_compact(&settings, INT4_FORM, 512, false, true);
        if settings.gpu() == Some(Backend::Cuda) {
            check_mla_compact(&settings, F32_FORM, 576, true, false);
            check_mla_compact(&settings, FP8_FORM, 576, true, true);
            check_mla_compact(&settings, INT4_FORM, 576, true, true);
            check_mla_tc(&settings, (16, 576), FP8_FORM, BF16_FORM, 288, true, None);
            check_mla_tc(&settings, (16, 576), BF16_FORM, F32_FORM, 64, false, None);
            check_mla_tc(
                &settings,
                (16, 576),
                INT4_FORM,
                BF16_FORM,
                288,
                true,
                Some(64),
            );
            check_mla_tc(&settings, (32, 576), FP8_FORM, BF16_FORM, 288, true, None);
            check_mla_tc(&settings, (32, 576), INT4_FORM, F32_FORM, 64, false, None);
            check_mla_tc(&settings, (64, 576), BF16_FORM, F32_FORM, 64, false, None);
            check_mla_tc(&settings, (64, 576), BF16_FORM, BF16_FORM, 288, true, None);
            check_mla_tc(&settings, (64, 576), FP8_FORM, F32_FORM, 96, true, Some(64));
            check_mla_tc(&settings, (64, 576), INT4_FORM, F32_FORM, 64, false, None);
            check_mla_tc(&settings, (64, 576), INT4_FORM, F32_FORM, 288, false, None);
            check_mla_tc(
                &settings,
                (64, 576),
                INT4_FORM,
                BF16_FORM,
                288,
                true,
                Some(64),
            );
            check_mla_tc(&settings, (64, 512), INT4_FORM, F32_FORM, 64, false, None);
        }
        check_gqa_indexer(&settings);
    }
}
