//! Live Lightning Indexer parity against the interpreter.

use super::metal::{advance, apple, metal, rows};
use super::{has_step, tuned};
use std::collections::BTreeSet;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::Graph;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{GroupStep, group_step};

/// Tag, slots, positions, entry part and tolerance.
pub type IdxCase<'a> = (&'a str, &'a [u32], &'a [u32], &'a str, f32);

/// Fills one slot per `warmup` entry, then checks each case.
pub fn indexer_parity(
    g: &Graph,
    target: (Backend, &str, &[&str]),
    shape: (u64, u64),
    pins: Pins,
    warmup: &[u32],
    cases: &[IdxCase<'_>],
) {
    let ((backend, rule, knobs), (heads, ctx)) = (target, shape);
    let s = tessera_run_device::testing::runs()
        .into_iter()
        .find(|s| s.gpu() == Some(backend))
        .filter(|_| picked() == Some(backend));
    let Some(s) = s else { return };
    let seqs = warmup.len() as u64;
    let low = |r, d: &Device| lower(g, 0, &[(Rows, r), (Seqs, seqs), (Context, ctx)], d).unwrap();
    let plat = open(low(1, &Device::guess(&s)), &s).unwrap().platform();
    let d0 = Device::guess(&s).on(plat);
    if (backend == Backend::Cuda && d0.platform.fp16_tile().is_none())
        || (backend == Backend::Rocm
            && (d0.platform.limits.lanes != 32 || d0.platform.tile().is_none()))
    {
        return;
    }
    let dev = tuned(&d0.pinned(pins), knobs);
    let (mut rng, mut store) = (Noise(4242 + heads), Store::default());
    let mk = |n, sl: Vec<u32>, pos: Vec<u32>, r: &mut Noise| {
        let mut f = |sh: &[usize], sc: f32| {
            Tensor::f32(
                sh.to_vec(),
                (0..sh.iter().product()).map(|_| r.draw() * sc).collect(),
            )
        };
        vec![
            f(&[n, heads as usize, 128], 0.25),
            f(&[n, 128], 0.25),
            f(&[n, 1, heads as usize], 0.5),
            Tensor::u32(vec![n], sl),
            Tensor::u32(vec![n], pos),
        ]
    };
    let mut run = open(low(8, &dev), &s).unwrap();
    for (sl, &lim) in warmup.iter().enumerate() {
        for b0 in (0..lim).step_by(8) {
            let inp = mk(8, vec![sl as u32; 8], (b0..b0 + 8).collect(), &mut rng);
            let _ = run_kept(g, &[], &mut store, 0, &inp).unwrap();
            let v: Vec<_> = inp.iter().map(Tensor::view).collect();
            let _ = run.run(&v).unwrap();
        }
    }
    for &(tag, sl, pos, want, tol) in cases {
        let plan = low(sl.len() as u64, &dev);
        let st = plan.steps.iter().find(|x| x.rule == rule).unwrap();
        assert!(st.kernel.source().entry().contains(want), "h={heads} {tag}");
        run.replan(&plan).unwrap();
        let inp = mk(sl.len(), sl.to_vec(), pos.to_vec(), &mut rng);
        let w = run_kept(g, &[], &mut store, 0, &inp).unwrap();
        let v: Vec<_> = inp.iter().map(Tensor::view).collect();
        let g_out = run.run(&v).unwrap();
        let (wv, gv) = (w[0].floats().unwrap(), g_out[0].floats().unwrap());
        let (wc, mut max_abs, mut dot, mut n1, mut n2) =
            (wv.len() / sl.len(), 0.0f32, 0.0f64, 0.0f64, 0.0f64);
        for (r, &p) in pos.iter().enumerate() {
            for j in 0..ctx as usize {
                let gv0 = gv[r * ctx as usize + j];
                if j > p as usize {
                    assert_eq!(gv0, f32::NEG_INFINITY, "h={heads} {tag} r={r} j={j}");
                } else {
                    let refv = wv[r * wc + j];
                    max_abs = max_abs.max((refv - gv0).abs());
                    dot += f64::from(refv) * f64::from(gv0);
                    n1 += f64::from(refv) * f64::from(refv);
                    n2 += f64::from(gv0) * f64::from(gv0);
                }
            }
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(
            max_abs <= tol && cos >= 0.999,
            "h={heads} {tag} ({want}): max_abs={max_abs} cos={cos}"
        );
    }
}

/// Checks CUDA BF16 indexer score and top-k parity.
pub fn indexer_bf16_parity() {
    use std::collections::HashSet;
    use tessera_gpukit::platform::Platform;
    use tessera_graph::DimName::{HeadDim, Heads};
    use tessera_graph::{Act, DType, Dim, EntryKind::Step, Port, Role::*, TensorType as T};
    use tessera_lower::Cache;
    use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
    use tessera_trace::Model;

    let (cap, live, kt) = (4352u64, 2400u32, 2048usize);
    let mk_g = |tk| {
        let (b, f) = (Dim::bounded, Dim::fixed);
        let dims = vec![
            b(Seqs, 4),
            b(Rows, 64),
            b(Context, cap),
            f(Heads, 8),
            f(HeadDim, 128),
        ];
        let (m, u1) = (Model::new(dims), T::new([Rows], DType::U32));
        let ft = |ds: &[tessera_graph::DimName]| {
            let dims: Vec<tessera_graph::DimExpr> = ds.iter().copied().map(Into::into).collect();
            T::new(dims, DType::F32)
        };
        let p = |role, ty| Port { role, ty };
        let kept = m.kept(ft(&[Seqs, Context, HeadDim]));
        let wt = T::new(vec![Rows.into(), 1u64.into(), Heads.into()], DType::F32);
        let ins = [
            p(Tokens, ft(&[Rows, Heads, HeadDim])),
            p(Tokens, ft(&[Rows, HeadDim])),
            p(Tokens, wt),
            p(Slots, u1.clone()),
            p(Positions, u1),
        ];
        let [q, k, w, sl, pos] = m.entry(Step, ins);
        let h = q
            .matmul_rows(&k.append(&kept, [&sl, &pos]).gather(&sl))
            .act(Act::Relu);
        let sc = h
            .permute(&[0, 2, 1])
            .matmul_rows(&w)
            .reshape(vec![Rows.into(), Context.into()])
            .causal(&pos);
        m.finish([(Logits, &if tk { sc.top_k(kt as u64) } else { sc })])
    };
    let (g_tk, g_sc) = (mk_g(true), mk_g(false));
    let kp = Pins::default().kept(FP8_FORM).activations(BF16_FORM);
    let sz_m = [(Seqs, 4), (Rows, 37), (Context, cap)];
    let hd = tuned(
        &Device::default()
            .on(Platform::preset("cuda", "sm_121").unwrap())
            .pinned(kp.clone()),
        &[
            "fast_indexer:bf16_scores=1",
            "fast_indexer:qt_small_heads=1",
            "fast_top_k:splits=4",
        ],
    );
    let hp = Cache::default()
        .upto(&g_tk, 0, &sz_m, &[Context], &hd)
        .unwrap()
        .0
        .clone();
    assert!(
        hp.steps
            .iter()
            .any(|s| s.rule == "fast_indexer" && s.write.form.name() == "bf16")
    );
    for e in [
        "tessera_topk_bf16_hist",
        "tessera_topk_bf16_filter",
        "tessera_topk_bf16_finish",
    ] {
        assert!(
            hp.steps.iter().any(|s| s.kernel.source().entry() == e),
            "{e}"
        );
    }
    let s = tessera_run_device::testing::runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))
        .filter(|_| picked() == Some(Backend::Cuda));
    let Some(set) = s else { return };
    let mut c0 = Cache::default();
    let p0 = c0
        .upto(
            &g_sc,
            0,
            &[(Seqs, 4), (Rows, 1), (Context, cap)],
            &[Context],
            &Device::guess(&set),
        )
        .unwrap()
        .0
        .clone();
    let d0 = Device::guess(&set).on(open(p0, &set).unwrap().platform());
    if d0.platform.fp16_tile().is_none() {
        return;
    }
    let (mut rng, warm) = (Noise(9012), [2112u32, 2048, 2240, 2176]);
    let mut dr = |n, sc| (0..n).map(|_| rng.draw() * sc).collect::<Vec<f32>>();
    let (wq, ww, wk) = (
        dr(64 * 8 * 128, 0.5),
        dr(64 * 8, 0.25),
        warm.map(|n| dr(n as usize * 128, 0.5)),
    );
    let (qm, km, wm) = (dr(37 * 8 * 128, 0.5), dr(37 * 128, 0.5), dr(37 * 8, 0.25));
    let sm: Vec<u32> = (0..37).map(|i| (i * 3 + (i >> 2)) & 3).collect();
    let mut cur = warm;
    let pm: Vec<u32> = sm
        .iter()
        .map(|&s| {
            let p = cur[s as usize];
            cur[s as usize] += 1;
            p
        })
        .collect();
    let run_g = |g: &Graph, obf, want_bf: Option<bool>, ks: &[&str]| {
        let out_f = if obf { BF16_FORM } else { F32_FORM };
        let d = tuned(&d0.clone().pinned(kp.clone().outputs(out_f)), ks);
        let (mut c, sz_w) = (Cache::default(), [(Seqs, 4), (Rows, 64), (Context, cap)]);
        let (pw, bw) = c.upto(g, 0, &sz_w, &[Context], &d).unwrap();
        let mut r = open(pw.clone(), &set).unwrap();
        let go = |r: &mut Box<dyn tessera_run::Run>, n, (q, k, w), (sl, ps)| {
            let t = [
                Tensor::f32(vec![n, 8, 128], q),
                Tensor::f32(vec![n, 128], k),
                Tensor::f32(vec![n, 1, 8], w),
                Tensor::u32(vec![n], sl),
                Tensor::u32(vec![n], ps),
            ];
            r.run(&t.iter().map(Tensor::view).collect::<Vec<_>>())
                .unwrap()
                .remove(0)
        };
        for (slot, &len) in warm.iter().enumerate() {
            for off in (0..len as usize).step_by(64) {
                r.bind_all(&bw);
                r.bind(Context, (off + 64) as u32);
                let kb = wk[slot][off * 128..(off + 64) * 128].to_vec();
                let ps: Vec<u32> = (off as u32..off as u32 + 64).collect();
                go(
                    &mut r,
                    64,
                    (wq.clone(), kb, ww.clone()),
                    (vec![slot as u32; 64], ps),
                );
            }
        }
        let (pp, bm) = c.upto(g, 0, &sz_m, &[Context], &d).unwrap();
        if let Some(bf) = want_bf {
            let wf = if bf { "bf16" } else { "f32" };
            let ix = pp.steps.iter().find(|s| s.rule == "fast_indexer").unwrap();
            let tk = pp.steps.iter().find(|s| s.rule == "fast_top_k").unwrap();
            assert_eq!((ix.write.form.name(), tk.reads[0].form.name()), (wf, wf));
            assert_eq!(
                tk.kernel.source().entry().starts_with("tessera_topk_bf16_"),
                bf
            );
        }
        r.replan(pp).unwrap();
        r.bind_all(&bm);
        r.bind(Context, live);
        go(
            &mut r,
            37,
            (qm.clone(), km.clone(), wm.clone()),
            (sm.clone(), pm.clone()),
        )
    };
    let rtk = |sc: &[f32]| -> Vec<usize> {
        (0..37)
            .flat_map(|r| {
                let row = &sc[r * cap as usize..r * cap as usize + live as usize];
                let mut it: Vec<_> = row
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| {
                        (v.is_finite() || v == f32::INFINITY)
                            .then_some((if v == 0.0 { 0.0 } else { v }, i))
                    })
                    .collect();
                it.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                (0..kt).map(move |j| it.get(j).map_or(cap as usize, |x| x.1))
            })
            .collect()
    };
    let bk = [
        "fast_indexer:qt_small_heads=1",
        "fast_indexer:qt_tile_keys=64",
        "fast_top_k:min_row_rows=1",
        "fast_top_k:min_row_width=2048",
    ];
    let (w_bf, w_f32) = (
        rtk(run_g(&g_sc, true, None, &bk[..2]).floats().unwrap()),
        rtk(run_g(&g_sc, false, None, &bk[..2]).floats().unwrap()),
    );
    for (bf, sp, want) in [(true, "1", &w_bf), (true, "4", &w_bf), (false, "1", &w_f32)] {
        let (kb, ks) = (
            format!("fast_indexer:bf16_scores={}", usize::from(bf)),
            format!("fast_top_k:splits={sp}"),
        );
        let ks_all = [bk[0], bk[1], bk[2], bk[3], &kb, &ks];
        assert_eq!(
            run_g(&g_tk, false, Some(bf), &ks_all).indices().unwrap(),
            want.as_slice()
        );
    }
    let hits: usize = (0..37)
        .map(|r| {
            let s: HashSet<usize> = w_f32[r * kt..(r + 1) * kt].iter().copied().collect();
            w_bf[r * kt..(r + 1) * kt]
                .iter()
                .filter(|x| s.contains(x))
                .count()
        })
        .sum();
    assert!(hits as f64 / (37 * kt) as f64 >= 0.995);
}

fn group_inputs(
    rng: &mut Noise,
    heads: usize,
    q: Option<Tensor>,
    fixed: [&Tensor; 2],
    idx: [Vec<u32>; 2],
) -> [Tensor; 8] {
    let [ape, kn] = fixed;
    let [slots, pos] = idx;
    let n = slots.len();
    [
        q.unwrap_or_else(|| rng.tensor(vec![n, heads, 128])),
        rng.tensor(vec![n, heads]),
        rng.tensor(vec![n, 128]),
        rng.tensor(vec![n, 128]),
        ape.clone(),
        kn.clone(),
        Tensor::u32(vec![n], slots),
        Tensor::u32(vec![n], pos),
    ]
}

fn pick_set(ids: &[usize], row: usize, width: usize) -> BTreeSet<usize> {
    ids[row * width..(row + 1) * width]
        .iter()
        .copied()
        .filter(|&v| v != u32::MAX as usize)
        .collect()
}

/// Builds a compressed group-index graph for Metal tests.
pub fn group_index_graph(heads: u64, seqs: u64, cap: u64, max_rows: u64, topk: [u64; 2]) -> Graph {
    group_step(&GroupStep {
        heads,
        dim: 128,
        seqs,
        max_rows,
        context: cap,
        ratio: 4,
        rope: 64,
        group_topk: topk[0],
        cand_topk: topk[1],
    })
}

/// Checks Metal 4 compressed group-index dispatch and `tx=0` fallback.
pub fn group_index_dispatch(
    kernel: &str,
    rule: &str,
    base_entry: &str,
    cases: &[(u64, &'static dyn Stored, &str)],
) {
    let mut m5 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    (m5.limits.msl_bfloat, m5.limits.tensor_ops) = (true, true);
    let sz = [(Seqs, 4), (Context, 2048), (Rows, 24)];
    let host = tessera_run_device::testing::host();
    for &(heads, form, want) in cases {
        let g = group_index_graph(heads, 4, 2048, 256, [8, 32]);
        let dev = Device::guess(&host)
            .on(m5.clone())
            .pinned(Pins::default().kept(form));
        let entry = |d: &Device| {
            let p = lower(&g, 0, &sz, d).unwrap();
            let s = p.steps.iter().find(|s| s.kernel.name() == kernel).unwrap();
            s.kernel.source().entry().to_string()
        };
        assert_eq!(entry(&dev), want);
        let mut off = dev.clone();
        off.knobs.parse(&format!("{rule}:tx=0")).unwrap();
        assert_eq!(entry(&off), base_entry);
    }
}

/// Ragged compressed group-index Metal parity against the interpreter.
pub fn group_index_ragged(
    kernel: &str,
    want_entry: &str,
    cases: &[(
        u64,
        &'static dyn Layout,
        &'static dyn Stored,
        &'static dyn Stored,
    )],
) {
    let Some(settings) = metal() else { return };
    let segs: [&[(u32, u32, u32)]; 5] = [
        &[(0, 0, 45)],
        &[(0, 45, 19), (1, 0, 46)],
        &[(0, 64, 2), (1, 46, 2), (0, 66, 1), (1, 48, 1)],
        &[(0, 67, 1), (1, 49, 1)],
        &[(0, 68, 2)],
    ];
    for &(heads, layout, gform, aform) in cases {
        let g = group_index_graph(heads, 2, 256, 256, [8, 32]);
        let mut rng = Noise(911 + heads);
        let (ape, kn) = (rng.tensor(vec![4, 128]), rng.tensor(vec![128]));
        let (mut store, mut runner) = (Store::default(), None);
        for spec in segs {
            let (slots, pos) = rows(spec);
            let n = slots.len();
            let ins = group_inputs(&mut rng, heads as usize, None, [&ape, &kn], [slots, pos]);
            let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap();
            let mut dev =
                Device::guess(&settings).pinned(Pins::default().kept(gform).activations(aform));
            dev.kept = layout;
            let plan = lower(&g, 0, &[(Seqs, 2), (Context, 256), (Rows, n as u64)], &dev).unwrap();
            let st = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == kernel)
                .unwrap();
            if dev.platform.limits.tensor_ops && dev.platform.limits.msl_bfloat {
                assert_eq!(st.kernel.source().entry(), want_entry);
            }
            let got = advance(&mut runner, plan, &settings, None, &ins).remove(0);
            let (gu, wu) = (got.indices().unwrap(), want[0].indices().unwrap());
            for r in 0..n {
                let (gs, ws) = (pick_set(&gu, r, 32), pick_set(&wu, r, 32));
                assert!(gs.intersection(&ws).count() >= (ws.len() * 3) / 4 && gs.len() == ws.len());
            }
        }
    }
}

/// Large 10K-context group-index parity and deterministic pick order.
pub fn group_index_large(kernel: &str, want_entry: &str) {
    let Some(settings) = metal() else { return };
    let cap = 10_240u64;
    let g = group_index_graph(32, 1, cap, 1024, [513, 2052]);
    let mut rng = Noise(1973);
    let (ape, kn) = (rng.tensor(vec![4, 128]), rng.tensor(vec![128]));
    let mut dev =
        Device::guess(&settings).pinned(Pins::default().kept(BF16_FORM).activations(BF16_FORM));
    dev.kept = &kept::PAGED16;
    let dev_ref = dev.clone().without(kernel);
    let (mut run_tx, mut run_tx2, mut run_ref) = (None, None, None);
    for step_i in 0..10u32 {
        let (start, n) = (step_i * 1024, 1024usize);
        let q = (step_i == 9).then(|| Tensor::f32(vec![n, 32, 128], vec![0.0; n * 32 * 128]));
        let (slots, pos) = (vec![0; n], (start..start + n as u32).collect());
        let ins = group_inputs(&mut rng, 32, q, [&ape, &kn], [slots, pos]);
        let ctx = ((start + n as u32) as u64).next_power_of_two().min(cap);
        let sz = [(Seqs, 1), (Context, ctx), (Rows, n as u64)];
        let (pt, pt2, pr) = (
            lower(&g, 0, &sz, &dev).unwrap(),
            lower(&g, 0, &sz, &dev).unwrap(),
            lower(&g, 0, &sz, &dev_ref).unwrap(),
        );
        let st = pt.steps.iter().find(|s| s.kernel.name() == kernel).unwrap();
        if dev.platform.limits.tensor_ops && dev.platform.limits.msl_bfloat {
            assert_eq!(st.kernel.source().entry(), want_entry);
        }
        assert!(!has_step(&pr, kernel) && has_step(&pr, "group_pick_rows"));
        let tx = advance(&mut run_tx, pt, &settings, None, &ins).remove(0);
        let tx2 = advance(&mut run_tx2, pt2, &settings, None, &ins).remove(0);
        let rf = advance(&mut run_ref, pr, &settings, None, &ins).remove(0);
        if step_i >= 8 {
            let (tu, tu2, ru) = (
                tx.indices().unwrap(),
                tx2.indices().unwrap(),
                rf.indices().unwrap(),
            );
            assert_eq!(tu, tu2, "step {step_i}: pick order differed across runs");
            for r in [0usize, 1, 7, 13, 511, 1023] {
                let (gs, ws) = (pick_set(&tu, r, 2052), pick_set(&ru, r, 2052));
                let need = if step_i == 9 {
                    ws.len()
                } else {
                    (ws.len() * 95) / 100
                };
                assert!(gs.intersection(&ws).count() >= need && gs.len() == ws.len());
            }
        }
    }
}
