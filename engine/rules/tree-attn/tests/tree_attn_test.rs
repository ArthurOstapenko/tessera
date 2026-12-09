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
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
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

fn build_mla_graph(ctx_max: u64, heads: u64, picks: Option<u64>) -> Graph {
    let m = model_dims(ctx_max);
    let kv = m.kept(ty(kv4(1, 576), F32));
    let mut ports = vec![
        pt(Role::Tokens, r3(heads, 576), F32),
        pt(Role::Tokens, r3(1, 576), F32),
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
    let att = m
        .attend_tree_rows(
            Mask::Causal,
            0.125,
            [&ins[0], &ka, &ka],
            [&ins[2], &ins[3]],
            [ids, None],
            &ins[4],
        )
        .slice(2, 0u64, 512u64);
    let _ = m.finish([(Role::Logits, &att)]);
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

fn check_mla_compact(settings: &Settings, kv_form: &'static dyn Stored, paged: bool, picked: bool) {
    let (prefix, heads) = (16usize, 8usize);
    let parents: &[i32] = &[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7];
    let m = parents.len();
    let g = build_mla_graph(64, heads as u64, picked.then_some(16));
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
            Tensor::f32(vec![r, heads, 576], det(r * heads * 576, seed)),
            Tensor::f32(vec![r, 1, 576], det(r * 576, seed + 1)),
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
        _ => 5e-2,
    };
    assert!(max_diff(got[1][0].floats().unwrap(), exp_tree[0].floats().unwrap()) <= tol);
    assert!(max_diff(got[3][0].floats().unwrap(), exp_dec[0].floats().unwrap()) <= tol);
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
    let im = model_dims(32);
    let ik = im.kept(ty(vec![Seqs.into(), Context.into(), 128u64.into()], F32));
    let [iq, ikin, iw, is, ip, imt] = im.entry(
        Step,
        [
            pt(Role::Tokens, r3(32, 128), F32),
            pt(Role::Tokens, r2(128), F32),
            pt(Role::Tokens, r3(1, 32), F32),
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
    let g_idx = im.finish([(Role::Logits, &sc)]);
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
    let mk_i = |r: usize, pos: Vec<u32>, meta: Vec<u32>, seed: u64| {
        [
            Tensor::f32(vec![r, 32, 128], det(r * 32 * 128, seed)),
            Tensor::f32(vec![r, 128], det(r * 128, seed + 1)),
            Tensor::f32(vec![r, 1, 32], det(r * 32, seed + 2)),
            Tensor::u32(vec![r], vec![0; r]),
            Tensor::u32(vec![r], pos),
            Tensor::u32(vec![r, 3], meta),
        ]
    };
    let x0 = mk_i(prefix, (0..prefix as u32).collect(), lin_meta(prefix), 20);
    let x1 = mk_i(m, tree_pos, tmeta, 23);
    let mut ist = Store::default();
    let _ = run_kept(&g_idx, &[], &mut ist, 0, &x0).unwrap();
    let iexp = run_kept(&g_idx, &[], &mut ist, 0, &x1).unwrap();
    let igot = run_seq(settings, &[&ip0, &ip1], &[&x0, &x1], false);
    for (a, b) in igot[1][0]
        .floats()
        .unwrap()
        .iter()
        .zip(iexp[0].floats().unwrap())
    {
        if b.is_infinite() {
            assert!(a.is_infinite() && a.is_sign_negative());
        } else {
            assert!((a - b).abs() <= 1e-4, "{a} vs {b}");
        }
    }
}

#[test]
fn tree_attn_parity() {
    for settings in runs() {
        check_mla_compact(&settings, F32_FORM, false, false);
        check_mla_compact(&settings, F32_FORM, false, true);
        check_mla_compact(&settings, BF16_FORM, false, false);
        check_mla_compact(&settings, FP8_FORM, false, true);
        if settings.gpu() == Some(Backend::Cuda) {
            check_mla_compact(&settings, F32_FORM, true, false);
            check_mla_compact(&settings, FP8_FORM, true, true);
        }
        check_gqa_indexer(&settings);
    }
}
