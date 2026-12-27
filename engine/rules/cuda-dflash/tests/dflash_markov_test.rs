//! Knobs, guards, and CUDA parity tests for `cuda_dspark_markov`.

mod common;

use common::{
    cdev, check_gpu, check_other_backends, fv, has, j1, knobs, lo, no_r, pins_all, pt, rs, wt,
};
use tessera_cuda_dflash::{MARKOV_ENTRIES as ALL, MARKOV_RULE as RULE};
use tessera_gpukit::backend::Backend;
use tessera_graph::{Act, DType, Dim, DimName::*, Graph};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device};
use tessera_rules as _;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Role, Vector};

fn case_graph(idx: usize) -> Graph {
    let (p, b, r, h, v, nr) = (2u64, 4u64, 16u64, 32u64, 64u64, 6u64);
    let (ef, u, f) = (EntryKind::Forward, DType::U32, DType::F32);
    let m = Model::new(vec![
        Dim::fixed(Vocab, if idx == 7 { 512 } else { v }),
        Dim::fixed(Hidden, h),
    ]);
    let y = match idx {
        0 => {
            let [bt] = m.entry(ef, [pt(&[p * b], u)]);
            rs(&wt(&m, "w1", &[v, r]).gather(&bt), &[p, b, r]).slice(1, 0u64, 1u64)
        }
        1 => m.entry(ef, [pt(&[p, 4200], f)])[0].scale(1.0).top_k(1u64),
        2 => {
            let x = m.entry(ef, [pt(&[p, 4201], f)])[0].scale(1.0);
            let li = x.top_k(1u64);
            let pr = rs(&x.take(&li), &[p, 1, 1]).concat(&rs(&li.cast(f), &[p, 1, 1]));
            pr.cast(u)
        }
        3 => {
            let [gv, gi] = m.entry(ef, [pt(&[p, 1, nr], f), pt(&[p, 1, nr], u)]);
            let g = j1(&gv, &gi.cast(f));
            let av = rs(&g.slice(1, 0u64, 1u64), &[p, nr]);
            let ai = rs(&g.slice(1, 1u64, 1u64), &[p, nr]);
            let pad = ai.slice(1, 0u64, 1u64).scale(0.0).shift(129_536.0);
            ai.concat(&pad).take(&av.top_k(1u64)).cast(u)
        }
        4 => {
            let [t0, t1, t2, t3] = m.entry(ef, [(); 4].map(|_| pt(&[p, 1], u)));
            let c = t0.cast(f).concat(&t1.cast(f));
            rs(&c.concat(&t2.cast(f)).concat(&t3.cast(f)), &[p * 4]).cast(u)
        }
        5 | 6 => {
            let (feat, dim) = if idx == 5 {
                let e = pt(&[p, 1, r], f);
                let [dr, e0, e1, e2] = m.entry(ef, [pt(&[p * 3, h], f), e.clone(), e.clone(), e]);
                let st = j1(&j1(&e0.scale(1.0), &e1.scale(1.0)), &e2.scale(1.0));
                (dr.concat(&rs(&st, &[p * 3, r])), h + r)
            } else {
                (m.entry(ef, [pt(&[p * 3, h], f)])[0].scale(1.0), h)
            };
            let pr = Linear::of(wt(&m, "pr", &[1, dim]));
            let bi = Vector::of(wt(&m, "bi", &[1]));
            feat.matmul(&pr).add_vector(&bi).act(Act::Sigmoid)
        }
        _ => {
            let [emb, b3] = m.entry(ef, [pt(&[p, r], f), pt(&[p, 3, 512], f)]);
            let w2 = Linear::of(wt(&m, "w2", &[512, r]));
            let cur = rs(&b3.slice(1, 1u64, 1u64), &[p, 512]).add(&emb.scale(1.0).matmul(&w2));
            let li = cur.top_k(1u64);
            let lif = li.cast(f);
            let pm = lif.shift(-511.0).max(0.0).min(1.0);
            let lv = cur.take(&li).add(&pm.scale(-1e30).scale(1e10));
            let pr = rs(&lv, &[p, 1, 1]).concat(&rs(&lif, &[p, 1, 1]));
            let pv = rs(&pr.slice(2, 0u64, 1u64), &[p, 1]).top_k(1u64);
            rs(&pr.slice(2, 1u64, 1u64), &[p, 1]).take(&pv).cast(u)
        }
    };
    let role = [Role::Tokens, Role::Logits][usize::from(matches!(idx, 0 | 5 | 6))];
    m.finish([(role, &y)])
}

fn case_data() -> [(Vec<IT>, Vec<IT>); 8] {
    let (mut r, p, b, rk, h, v, nr) = (Noise(27182), 2, 4, 16, 32, 64, 6);
    let mut f = |s: &[usize]| fv(s, 0.5, &mut r);
    let bt = IT::u32(vec![p * b], vec![3, 7, 9, 1, 99, 2, 4, 5]);
    let mk_x = |w: usize| {
        let mut x = vec![-2.0f32; p * w];
        (x[5], x[11]) = (3.5, 3.5);
        x[w..].fill(f32::NEG_INFINITY);
        IT::f32(vec![p, w], x)
    };
    let mut vp = vec![1.0, 3.0, 3.0, 2.0, -1.0, 0.5];
    vp.resize(p * nr, f32::NEG_INFINITY);
    let gi = vec![10, 20, 30, 40, 50, 60, 7, 8, 9, 11, 12, 13];
    let ti = |a, c| IT::u32(vec![p, 1], vec![a, c]);
    let mut b3 = vec![-3.0f32; p * 3 * 512];
    (b3[512 + 73], b3[4 * 512 + 211]) = (8.0, 9.0);
    b3[4 * 512..5 * 512].fill(f32::NEG_INFINITY);
    let e5 = [
        f(&[p * 3, h]),
        f(&[p, 1, rk]),
        f(&[p, 1, rk]),
        f(&[p, 1, rk]),
    ];
    let (tb, g3) = (IT::f32(vec![p, 3, 512], b3), IT::u32(vec![p, 1, nr], gi));
    [
        (vec![f(&[v, rk])], vec![bt]),
        (vec![], vec![mk_x(4200)]),
        (vec![], vec![mk_x(4201)]),
        (vec![], vec![IT::f32(vec![p, 1, nr], vp), g3]),
        (vec![], vec![ti(5, 12), ti(9, 44), ti(100, 7), ti(0, 63)]),
        (vec![f(&[1, h + rk]), f(&[1])], e5.to_vec()),
        (vec![f(&[1, h]), f(&[1])], vec![f(&[p * 3, h])]),
        (vec![f(&[512, rk])], vec![f(&[p, rk]), tb]),
    ]
}

/// Knobs, guards, and CUDA parity for Markov entries.
#[test]
fn dflash_markov_suite() {
    let mut cudas = runs();
    cudas.retain(|s| s.gpu() == Some(Backend::Cuda));
    let w0: [&[usize]; 8] = [&[0], &[1], &[2], &[6], &[7], &[8], &[8], &[9, 5]];
    let k_s = knobs(&[
        "dspark_markov:single_max=16384",
        "dspark_markov:step_fuse=1",
    ]);
    let k_p = knobs(&[
        "dspark_markov:single_max=4096",
        "dspark_markov:peaks_parts=16",
    ]);
    for (is_bf16, act) in [(true, BF16_FORM), (false, F32_FORM)] {
        let mut dev = cdev("sm_121", pins_all(act, F32_FORM));
        let mut d_sp = dev.clone();
        (dev.knobs, d_sp.knobs) = (k_s.clone(), k_p.clone());
        for (i, (wts, ins)) in case_data().into_iter().enumerate() {
            if !is_bf16 && matches!(i, 1 | 7) {
                continue;
            }
            let g = case_graph(i);
            let p = lo(&g, &dev);
            assert!(w0[i].iter().all(|&ei| has(&p, ALL[ei])), "case {i}");
            if matches!(i, 1 | 2) {
                let ps = lo(&g, &d_sp);
                assert!(has(&ps, ALL[3]) && has(&ps, ALL[if i == 1 { 4 } else { 5 }]));
            }
            let want = run(&g, &wts, 0, &ins).unwrap();
            let tol = matches!(i, 0 | 5 | 6).then_some([1e-4, 2e-2][usize::from(is_bf16)]);
            for cfg in &cudas {
                let p_act = pins_all(act, F32_FORM);
                let mut d = Device::guess(cfg).pinned(p_act).with_compute(Compute::Bf16);
                let ks: &[&_] = if matches!(i, 1 | 2) {
                    &[&k_s, &k_p]
                } else {
                    &[&k_s]
                };
                for &kn in ks {
                    d.knobs = kn.clone();
                    check_gpu((&g, &d, &ALL), (&wts, &ins, &want[0]), (cfg, tol, true));
                }
            }
        }
    }
    for cfg in &cudas {
        for (np, rk, w2_form) in [
            (1usize, 64usize, "bf16"),
            (10, 64, "bf16"),
            (4, 8, "bf16"),
            (1, 64, "int4_g32"),
            (10, 64, "int4_g32"),
        ] {
            let (pu, ru, ef, f) = (np as u64, rk as u64, EntryKind::Forward, DType::F32);
            let m = Model::new(vec![Dim::fixed(Vocab, 600)]);
            let [emb, b3] = m.entry(ef, [pt(&[pu, ru], f), pt(&[pu, 3, 600], f)]);
            let w2 = Linear::of(wt(&m, "w2", &[600, ru]));
            let cur = rs(&b3.slice(1, 1u64, 1u64), &[pu, 600]).add(&emb.scale(1.0).matmul(&w2));
            let g = m.finish([(Role::Tokens, &cur.top_k(1u64))]);
            let p = pins_all(BF16_FORM, F32_FORM).pin("w2", named(w2_form).unwrap());
            let d = Device::guess(cfg).pinned(p).with_compute(Compute::Bf16);
            assert!(w2_form == "bf16" || has(&lo(&g, &d), ALL[9]));
            let (mut rng, mut bv) = (Noise(13579 + pu + ru), vec![-2.0f32; np * 1800]);
            (0..np).for_each(|i| bv[(i * 3 + 1) * 600 + (i * 37 + 19) % 600] = 6.0);
            let ws = [fv(&[600, rk], 0.2, &mut rng)];
            let xs = [fv(&[np, rk], 0.2, &mut rng), IT::f32(vec![np, 3, 600], bv)];
            check_gpu((&g, &d, &ALL), (&ws, &xs, &ws[0]), (cfg, None, false));
        }
    }
    let d121 = cdev("sm_121", pins_all(BF16_FORM, F32_FORM));
    let with_k = |ss: &[&str]| {
        let mut d = d121.clone();
        d.knobs = knobs(ss);
        d
    };
    let (g5, g7) = (case_graph(5), case_graph(7));
    assert!(no_r(&lo(&g5, &with_k(&["dspark_markov:enabled=0"])), RULE));
    let k_lo = with_k(&["dspark_markov:step_parts=16", "dspark_markov:step_fuse=1"]);
    assert!(has(&lo(&g7, &k_lo), ALL[9]));
    let d90 = cdev("sm_90", pins_all(BF16_FORM, F32_FORM));
    assert!(has(&lo(&g7, &d121), ALL[9]) && has(&lo(&g7, &d90), ALL[9]));
    let ns_plan = lo(&g7, &with_k(&["dspark_markov:step_fuse=0"]));
    assert!(!has(&ns_plan, ALL[9]) && has(&ns_plan, ALL[2]));
    let df = cdev("sm_121", pins_all(F32_FORM, F32_FORM));
    assert!(has(&lo(&g7, &df), ALL[2]));
    check_other_backends(&g5, RULE);
}
