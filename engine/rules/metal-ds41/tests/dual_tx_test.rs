//! Lowering and Metal 4 parity tests for `metal_ds41_dual_tx`.

use tessera_graph::DimName::{self, Context as X, HeadDim as D, Heads as H, Rows as R, Seqs as S};
use tessera_graph::{
    CacheComp, DType, Dim, DimExpr as E, DualAttend, Entry, EntryKind, Graph, Op, Output, PathSeg,
    Port, Role, TensorType as Tt, Weight,
};
use tessera_hca as _;
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM as B, F32_FORM as F, FP8_FORM, Load, NVFP4_FORM};
use tessera_lower::{Device, Pins, Plan, kept, lower};
use tessera_metal_ds41 as _;
use tessera_rule_cases::testing::metal::{advance, apple, metal_bf16};
use tessera_rule_cases::testing::{
    close, ds41_dual_tx, has_step, opened, rule_step, to_f32, tuned,
};
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, graphs::push_node, x_pair_of};

const RULE: &str = "metal_ds41_dual_tx";
const SG: &str = "dual_tx_sg";
const BK: &str = "dual_tx_32_bk64";
const SG_SMEM: usize = 24_576;
const SCALE: f32 = 0.044_194_174; // 1 / sqrt(512)

type Fm = [&'static dyn Load; 4];

fn dev_of(base: &Device, fm: Fm, lay: &str, ks: &[&str]) -> Device {
    let mut p = Pins::default().kept(fm[1]).activations(fm[0]);
    (p.outputs, p.weights) = (fm[2], fm[3]);
    let mut d = base.clone().pinned(p);
    d.kept = kept::named(lay).expect("layout");
    let sp: Vec<_> = ks.iter().map(|k| format!("{RULE}:{k}")).collect();
    if sp.is_empty() { d } else { tuned(&d, &sp) }
}

fn g17d(qbf: bool, kv: &'static dyn Load, lay: &str, ks: &[&str]) -> Device {
    let mut p = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    (p.limits.msl_bfloat, p.limits.tensor_ops) = (true, true);
    let q = if qbf { B } else { F };
    dev_of(&Device::guess(&host()).on(p), [q, kv, F, F], lay, ks)
}

fn graph_of(dm: [u64; 4], [window, ratio, topk]: [u32; 3], qbf: bool, ragged: bool) -> Graph {
    use DType::{Bf16, F32 as FT, U32 as UT};
    let (c, tok) = (E::Const, Role::Tokens);
    let dims = vec![
        Dim::fixed(S, dm[0]),
        Dim::bounded(R, dm[2]),
        Dim::bounded(X, dm[1]),
        Dim::fixed(H, dm[3]),
        Dim::fixed(D, 512),
    ];
    let (mut g, mut inputs) = (Graph::new(dims), Vec::new());
    let mut add = |g: &mut Graph, ds: Vec<E>, dt, role| {
        let (port, ty) = (inputs.len() as u32, Tt::new(ds, dt));
        inputs.push(Port {
            role,
            ty: ty.clone(),
        });
        push_node(g, Op::Input { entry: 0, port }, vec![], ty)
    };
    let pfx: &[DimName] = if ragged { &[R] } else { &[S, X] };
    let cat = |t: &[E]| [pfx.iter().map(|&n| n.into()).collect(), t.to_vec()].concat();
    let ty = Tt::new([H], FT);
    let path = vec![PathSeg::Field("attn_sink".into())];
    g.weights.push(Weight {
        path,
        ty: ty.clone(),
    });
    let sk = push_node(&mut g, Op::Weight(0), vec![], ty);
    let qdt = if qbf { Bf16 } else { FT };
    let q = add(&mut g, cat(&[H.into(), D.into()]), qdt, tok);
    let sw0 = add(&mut g, cat(&[c(1), D.into()]), FT, tok);
    let cp0 = add(&mut g, cat(&[D.into()]), FT, tok);
    let ids = add(&mut g, cat(&[c(u64::from(topk))]), UT, tok);
    let args = if ragged {
        let sl = add(&mut g, vec![R.into()], UT, Role::Slots);
        let ps = add(&mut g, vec![R.into()], UT, Role::FramePositions);
        let k0 = Tt::new(vec![S.into(), X.into(), c(1), D.into()], FT);
        let k1 = Tt::new(vec![S.into(), X.into(), c(512 / u64::from(ratio))], FT);
        g.kept = vec![k0.clone(), k1.clone()];
        let sw = push_node(&mut g, Op::Append(0), vec![sw0, sl, ps], k0);
        let cc = Op::CacheComp(CacheComp { kept: 1, ratio });
        let op = if ratio > 1 { cc } else { Op::Append(1) };
        let cp = push_node(&mut g, op, vec![cp0, sl, ps], k1);
        vec![q, sw, cp, ids, sk, sl, ps]
    } else {
        vec![q, sw0, cp0, ids, sk]
    };
    let da = DualAttend {
        window,
        ratio,
        scale: SCALE,
        topk,
        ragged,
        no_sinks: false,
    };
    let oty = Tt::new(cat(&[H.into(), D.into()]), FT);
    let node = push_node(&mut g, Op::DualAttend(da), args, oty);
    let outputs = vec![Output {
        role: Role::Logits,
        node,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs,
        outputs,
    });
    g
}

fn mk_ids(ps: &[u32], tk: usize, rat: u32, bl: &[u32], r: &mut Noise) -> Vec<u32> {
    let mut out = vec![u32::MAX; ps.len() * tk];
    for (row, &p) in ps.iter().enumerate() {
        let kl = (p + 1) / rat;
        if kl == 0 || bl.contains(&p) {
            continue;
        }
        for (i, s) in out[row * tk..(row + 1) * tk].iter_mut().enumerate() {
            *s = match (i % 7, i % 11) {
                (0, _) => u32::MAX,
                (_, 0) => kl + (i as u32 % 5),
                _ => ((r.draw().abs() * 1e5) as u32) % kl,
            };
        }
    }
    out
}

fn mk_rag(
    sl: Vec<u32>,
    ps: Vec<u32>,
    [tk, rat]: [u32; 2],
    bl: &[u32],
    qbf: bool,
    r: &mut Noise,
) -> (Tensor, [Tensor; 6]) {
    let (n, tku) = (sl.len(), tk as usize);
    let mut rf = |k| (0..k).map(|_| r.draw() * 0.25).collect::<Vec<_>>();
    let (qc, qg) = x_pair_of(vec![n, 64, 512], rf(n * 64 * 512), qbf);
    let sw = Tensor::f32(vec![n, 1, 512], B.roundtrip(&rf(n * 512)));
    let cp = Tensor::f32(vec![n, 512], B.roundtrip(&rf(n * 512)));
    let id = Tensor::u32(vec![n, tku], mk_ids(&ps, tku, rat, bl, r));
    let (st, pt) = (Tensor::u32(vec![n], sl), Tensor::u32(vec![n], ps));
    (qc, [qg, sw, cp, id, st, pt])
}

fn chk(p: &Plan, want: &str, smem: usize) {
    let s = rule_step(p, RULE, Some(RULE));
    let n = s.kernel.needs();
    assert_eq!(
        (s.kernel.source().entry(), n.group_bytes, n.group_threads),
        (want, smem, 512)
    );
}

#[test]
fn dual_tx_lowers() {
    ds41_dual_tx::check_lowering();
}

#[test]
fn dual_union_knobs() {
    let u16 = "dual_tx_64_bk64_u16";
    for (rat, qbf, lay) in [(1, false, "paged"), (8, true, "paged"), (1, false, "ring")] {
        let g = graph_of([2, 4224, 2048, 64], [128, rat, 512], qbf, true);
        let (qf, ctx) = (!qbf, if lay == "ring" { 4224 } else { 4096 });
        for &(ks, rows, e, sm, mg, ca) in &[
            (&[][..], 64, BK, 30_864, false, false),
            (&[], 16, BK, 30_864, true, qf),
            (&[], 2048, u16, 27_152, false, false),
            (&["bk32_w=3"], 2048, BK, 30_864, false, false),
            (&["bk32_w=4"], 64, u16, 27_152, true, qf),
            (&["sg=1"], 2048, SG, SG_SMEM, false, false),
            (&["sg=1"], 128, SG, SG_SMEM, false, false),
            (&["sg=1"], 16, SG, SG_SMEM, true, qf),
            (&["sg=1", "splits=1"], 16, SG, SG_SMEM, false, false),
        ] {
            let p = lower(&g, 0, &[(R, rows), (X, ctx)], &g17d(qbf, B, lay, ks)).unwrap();
            chk(&p, e, sm);
            let m = has_step(&p, "metal_ds41_dual_tx_merge");
            assert_eq!((m, has_step(&p, "metal_ds41_dual_tx_cast")), (mg, ca));
        }
    }
    let df = g17d(true, F, "paged", &["sg=1"]);
    let db = g17d(true, B, "paged", &["sg=1"]);
    let g1 = graph_of([2, 4096, 128, 64], [128, 1, 512], true, true);
    chk(
        &lower(&g1, 0, &[(R, 128), (X, 4096)], &df).unwrap(),
        "dual_tx_sg_f32",
        SG_SMEM,
    );
    let gt = graph_of([1, 512, 128, 50], [128, 1, 64], true, true);
    chk(
        &lower(&gt, 0, &[(R, 128), (X, 512)], &db).unwrap(),
        BK,
        30_864,
    );
    let gd = graph_of([2, 64, 128, 64], [32, 1, 32], true, false);
    chk(
        &lower(&gd, 0, &[(X, 64)], &db).unwrap(),
        "dual_tx_sg_f32",
        SG_SMEM,
    );
}

#[test]
fn dual_tx_parity() {
    ds41_dual_tx::check_parity();
}

#[test]
fn dual_tx_sg_parity() {
    let Some(set) = metal_bf16() else { return };
    let base = tuned(&Device::guess(&set), &[format!("{RULE}:bk32_min_rows=16")]);
    if !base.platform.limits.tensor_ops {
        return;
    }
    let mut rng = Noise(0xD541_0001);
    let mut sv: Vec<f32> = (0..64).map(|_| rng.draw() * 1.5).collect();
    (sv[0], sv[63]) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    let skf = Tensor::f32(vec![64], sv.clone());
    let skb = Tensor::f32(vec![64], B.roundtrip(&sv));
    let (sk, bf) = (std::slice::from_ref(&skf), [B, B, F, F]);
    let run_p = |g: &Graph, sz: &[(DimName, u64)], d: &Device, ins: &[Tensor], e, sm| {
        let p = lower(g, 0, sz, d).unwrap();
        chk(&p, e, sm);
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        to_f32(&opened(p, &set, sk).run(&vs).unwrap().remove(0))
    };

    // 1. Ragged BF16/F32 formats, layouts, split-K, fallback, OOB.
    let sf: &[&str] = &["sg=1", "splits=3", "cast_q=0"];
    for &(lay, rat, fm, ks, bf_kv) in &[
        ("paged", 1, [B; 4], &["sg=1", "splits=1"][..], true),
        ("paged", 1, [B; 4], &["sg=1", "splits=3"][..], true),
        ("ring", 8, [F, B, F, F], &["sg=1", "splits=1"][..], true),
        ("interleaved", 1, [F, B, F, F], sf, true),
        ("paged", 1, [F; 4], &["sg=1", "splits=1"][..], false),
        ("paged", 2, [B, F, B, B], &["sg=1", "splits=2"][..], false),
    ] {
        let qbf = fm[0].name() == "bf16";
        let ent = if bf_kv { SG } else { "dual_tx_sg_f32" };
        let g = graph_of([2, 256, 64, 64], [64, rat, 64], qbf, true);
        let gc = graph_of([2, 256, 64, 64], [64, rat, 64], false, true);
        let sr = std::slice::from_ref(if fm[3].name() == "bf16" { &skb } else { &skf });
        let dsg = dev_of(&base, fm, lay, ks);
        let dbk = dev_of(&base, fm, lay, &["bk32_w=3", "splits=1"]);
        let (mut st, mut rsg, mut rbk) = (Store::default(), None, None);
        let sl2: Vec<_> = (0..64).map(|i| u32::from(i >= 32)).collect();
        let ps2: Vec<_> = (64..96).chain(0..32).collect();
        for (sl, ps) in [(vec![0; 64], (0..64).collect()), (sl2, ps2)] {
            let (qc, ins) = mk_rag(sl, ps, [64, rat], &[0, 31], qbf, &mut rng);
            let mut ci = ins.clone();
            ci[0] = qc;
            let want = run_kept(&gc, sr, &mut st, 0, &ci).unwrap().remove(0);
            let psg = lower(&g, 0, &[(R, 64), (X, 256)], &dsg).unwrap();
            chk(&psg, ent, SG_SMEM);
            let got = to_f32(&advance(&mut rsg, psg, &set, Some(&skf), &ins).remove(0));
            close(&got, want.floats().unwrap(), 5e-2, 0.999, lay);
            if bf_kv {
                let pbk = lower(&g, 0, &[(R, 64), (X, 256)], &dbk).unwrap();
                let bk = to_f32(&advance(&mut rbk, pbk, &set, Some(&skf), &ins).remove(0));
                close(&got, &bk, 1e-2, 0.9995, lay);
            }
        }
        let (_, oob) = mk_rag(vec![2; 16], vec![300; 16], [64, 1], &[300], qbf, &mut rng);
        let po = lower(&g, 0, &[(R, 16), (X, 256)], &dsg).unwrap();
        let go = to_f32(&advance(&mut rsg, po, &set, Some(&skf), &oob).remove(0));
        assert!(go.iter().all(|&v| v == 0.0), "{lay} oob");
    }

    // 2. Dense layout and edge key counts 0..560.
    let mut rf = |k| (0..k).map(|_| rng.draw() * 0.25).collect::<Vec<_>>();
    let gd = graph_of([2, 64, 128, 64], [32, 1, 32], true, false);
    let gdc = graph_of([2, 64, 128, 64], [32, 1, 32], false, false);
    let (qc, qg) = x_pair_of(vec![2, 64, 64, 512], rf(128 * 64 * 512), true);
    let sw = Tensor::f32(vec![2, 64, 1, 512], rf(128 * 512));
    let cp = Tensor::f32(vec![2, 64, 512], rf(128 * 512));
    let ps: Vec<u32> = (0..128).map(|i| (i % 64) as u32).collect();
    let id = Tensor::u32(vec![2, 64, 32], mk_ids(&ps, 32, 1, &[0, 31], &mut rng));
    let wd = run(&gdc, sk, 0, &[qc, sw.clone(), cp.clone(), id.clone()]).unwrap();
    let ins = [qg, sw, cp, id];
    let d1 = dev_of(&base, bf, "dense", &["sg=1"]);
    let d2 = dev_of(&base, bf, "dense", &["bk32_w=4"]);
    let gsg = run_p(&gd, &[(X, 64)], &d1, &ins, "dual_tx_sg_f32", SG_SMEM);
    let gbk = run_p(&gd, &[(X, 64)], &d2, &ins, "dual_tx_64_bk64_u16", 27_152);
    close(&gsg, wd[0].floats().unwrap(), 5e-2, 0.999, "dense_cpu");
    close(&gsg, &gbk, 1e-2, 0.9995, "dense_bk64");

    let ge = graph_of([1, 320, 300, 64], [300, 1, 260], true, true);
    let gec = graph_of([1, 320, 300, 64], [300, 1, 260], false, true);
    let (eb, ep) = ([0, 30, 31, 32, 254, 255, 299], (0..300).collect());
    let (qce, ie) = mk_rag(vec![0; 300], ep, [260, 1], &eb, true, &mut rng);
    let mut cie = ie.clone();
    cie[0] = qce;
    let we = run_kept(&gec, sk, &mut Store::default(), 0, &cie).unwrap();
    let dbk = dev_of(&base, bf, "paged16", &["bk32_w=3", "splits=1"]);
    let bke = run_p(&ge, &[(R, 300), (X, 320)], &dbk, &ie, BK, 30_864);
    for sp in ["splits=1", "splits=3"] {
        let d = dev_of(&base, bf, "paged16", &["sg=1", sp]);
        let sg = run_p(&ge, &[(R, 300), (X, 320)], &d, &ie, SG, SG_SMEM);
        close(&sg, we[0].floats().unwrap(), 5e-2, 0.999, sp);
        close(&sg, &bke, 1e-2, 0.9995, sp);
    }
}

const QKV: [(&dyn Load, &str, &str, f32, f32); 2] = [
    (FP8_FORM, "dual_tx_sg_fp8", "fp8", 1e-1, 0.996),
    (NVFP4_FORM, "dual_tx_sg_nvfp4", "nvfp4_g16", 3e-1, 0.98),
];

#[test]
fn dual_tx_qkv_lowers() {
    for &(kv, sge, wk, _, _) in &QKV {
        for &(lay, rat, qbf, ks, rows, e, sm) in &[
            ("paged16", 1, true, &[][..], 16, BK, 30_864),
            ("ring", 2, false, &[], 2048, "dual_tx_64_bk64_u16", 27_152),
            ("dense", 8, true, &["sg=1", "splits=3"], 64, sge, SG_SMEM),
        ] {
            let g = graph_of([2, 4224, 2048, 64], [128, rat, 512], qbf, true);
            let p = lower(&g, 0, &[(R, rows), (X, 4224)], &g17d(qbf, kv, lay, ks)).unwrap();
            chk(&p, e, sm);
            assert!(p.steps.iter().all(|t| t.zone == 0) && !has_step(&p, "widen"));
            let s = rule_step(&p, RULE, Some(RULE));
            assert!(s.reads[1].form.name() == wk && s.reads[2].form.name() == wk);
            assert!(rat < 2 || has_step(&p, "metal_ds41_cache_comp"));
        }
    }
    let gb = graph_of([1, 256, 16, 64], [32, 64, 4], true, true);
    let d = g17d(true, NVFP4_FORM, "dense", &[]);
    let pb = lower(&gb, 0, &[(R, 16), (X, 256)], &d).unwrap();
    assert_eq!(rule_step(&pb, RULE, Some(RULE)).reads[2].form.name(), "fp8");
}

#[test]
fn dual_tx_qkv_parity() {
    let Some(set) = metal_bf16() else { return };
    let base = tuned(&Device::guess(&set), &[format!("{RULE}:bk32_min_rows=16")]);
    if base.platform.limits.tensor_ops {
        let (mut r, sr) = (Noise(0xD541_F908), [Tensor::f32(vec![64], vec![0.25; 64])]);
        let s0: Vec<_> = (0..64).map(|i| u32::from(i >= 32)).collect();
        let p0: Vec<_> = (0..32).chain(0..32).collect();
        for &(kv, sge, _, me, mc) in &QKV {
            for &(lay, rat, ks, we) in &[
                ("paged16", 2, &["sg=1", "splits=3"][..], sge),
                ("ring", 2, &["bk32_w=4", "splits=1"], "dual_tx_64_bk64_u16"),
            ] {
                let g = |q| graph_of([2, 256, 64, 64], [64, rat, 64], q, true);
                let dev = dev_of(&base, [B, kv, B, F], lay, ks);
                let (q, mut x) = mk_rag(s0.clone(), p0.clone(), [64, rat], &[0, 31], true, &mut r);
                let p = lower(&g(true), 0, &[(R, 64), (X, 256)], &dev).unwrap();
                assert_eq!(rule_step(&p, RULE, Some(RULE)).kernel.source().entry(), we);
                let got = to_f32(&advance(&mut None, p, &set, Some(&sr[0]), &x).remove(0));
                x[0] = q;
                let w = run_kept(&g(false), &sr, &mut Store::default(), 0, &x).unwrap();
                close(&got, w[0].floats().unwrap(), me, mc, lay);
                let (_, oob) = mk_rag(vec![2; 16], vec![300; 16], [64, rat], &[300], true, &mut r);
                let po = lower(&g(true), 0, &[(R, 16), (X, 256)], &dev).unwrap();
                let go = to_f32(&advance(&mut None, po, &set, Some(&sr[0]), &oob).remove(0));
                assert!(go.iter().all(|&v| v == 0.0), "{we} {lay} oob");
            }
        }
    }
}
