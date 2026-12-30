//! Metal lowering and GPU parity for `metal_dspark_markov`.

use tessera_graph::{DType::F32 as F, DType::U32 as U, DimName::*, *};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3, Load, named};
use tessera_lower::{
    Backend, Compute, Device, Pins, Plan, Platform, Shape, knob_faults, lower, module::*,
};
use tessera_metal_ds41::{MARKOV_ENTRIES as ALL, MARKOV_RULE as RULE};
use tessera_rule_cases::testing::metal::{apple, metal};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights_with};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role, Tensor, Vector};

const SP: &[&str] = &[
    "metal_dspark_markov:single_max=4096",
    "metal_dspark_markov:peaks_parts=16",
];
const T1: &[&str] = &[
    "metal_dspark_markov:step_p_tile=1",
    "metal_dspark_markov:warps=8",
];

fn pt(xs: &[u64], dt: DType) -> Port {
    let ds: Vec<DimExpr> = xs.iter().map(|&v| v.into()).collect();
    Port {
        role: Role::Tokens,
        ty: TensorType::new(ds, dt),
    }
}

fn rs(t: &Tensor, xs: &[u64]) -> Tensor {
    t.reshape(xs.iter().map(|&v| v.into()).collect::<Vec<_>>())
}

fn wt(m: &Model, k: &str, xs: &[u64]) -> Tensor {
    m.weight(&[PathSeg::Field(k.into())], pt(xs, F).ty)
}

fn j1(a: &Tensor, b: &Tensor) -> Tensor {
    let p = |t: &Tensor| t.permute(&[0, 2, 1]);
    p(&p(a).concat(&p(b)))
}

fn grid(across: usize, threads: usize) -> Shape {
    Shape::Grid {
        across,
        down: 1,
        threads,
    }
}

fn core_graph() -> Graph {
    let m = Model::new(vec![Dim::fixed(Vocab, 64), Dim::fixed(Hidden, 32)]);
    let ps = [
        pt(&[8], U),
        pt(&[6, 32], F),
        pt(&[2, 1, 16], F),
        pt(&[2, 4200], F),
        pt(&[2, 1, 6], F),
        pt(&[2, 1, 6], U),
        pt(&[2, 1], U),
        pt(&[2, 1], U),
    ];
    let [bt, dr, em, x2, gv, gi, k0, k1] = m.entry(Forward, ps);
    let y0 = rs(&wt(&m, "w1", &[64, 16]).gather(&bt), &[2, 4, 16]).slice(1, 0u64, 1u64);
    let st = j1(&j1(&em.scale(1.0), &em.scale(0.5)), &em.scale(0.25));
    let head = |x: Tensor, p, b, d| {
        let h = x.matmul(&Linear::of(wt(&m, p, &[1, d])));
        h.add_vector(&Vector::of(wt(&m, b, &[1]))).act(Act::Sigmoid)
    };
    let y1 = head(dr.concat(&rs(&st, &[6, 16])), "p5", "b5", 48);
    let y2 = head(dr.scale(1.0), "p6", "b6", 32);
    let x2s = x2.scale(1.0);
    let li = x2s.top_k(1u64);
    let y3 = rs(&x2s.take(&li), &[2, 1, 1])
        .concat(&rs(&li.cast(F), &[2, 1, 1]))
        .cast(U);
    let gg = j1(&gv, &gi.cast(F));
    let av = rs(&gg.slice(1, 0u64, 1u64), &[2, 6]);
    let ai = rs(&gg.slice(1, 1u64, 1u64), &[2, 6]);
    let pad = ai.slice(1, 0u64, 1u64).scale(0.0).shift(129_536.0);
    let y4 = ai.concat(&pad).take(&av.top_k(1u64)).cast(U);
    let y5 = rs(&k0.cast(F).concat(&k1.cast(F)), &[4]).cast(U);
    let (l, r) = (Role::Logits, Role::Tokens);
    m.finish([(l, &y0), (l, &y1), (l, &y2), (r, &y3), (r, &y4), (r, &y5)])
}

fn dspark_walk(picks: u64, block: u64, vocab: u64, rank: u64, hidden: u64) -> Graph {
    let m = Model::new(vec![Dim::fixed(Vocab, vocab), Dim::fixed(Hidden, hidden)]);
    let pb = picks * block;
    let ins = [pt(&[pb], U), pt(&[pb, hidden], F), pt(&[pb, vocab], F)];
    let [blk, x_pre, logits] = m.entry(Forward, ins);
    let w1 = wt(&m, "w1", &[vocab, rank]);
    let w2 = Linear::of(wt(&m, "w2", &[vocab, rank]));
    let proj = Linear::of(wt(&m, "proj", &[1, hidden + rank]));
    let bias = Vector::of(wt(&m, "bias", &[1]));
    let g0 = rs(&w1.gather(&blk), &[picks, block, rank]).slice(1, 0u64, 1u64);
    let anchor = rs(&g0, &[picks, rank]);
    let base3 = rs(&logits, &[picks, block, vocab]);
    let (mut prev, mut toks, mut embs) = (None::<Tensor>, Vec::new(), Vec::new());
    for s in 0..block {
        let base = rs(&base3.slice(1, s, 1u64), &[picks, vocab]);
        let emb = prev
            .as_ref()
            .map_or_else(|| anchor.clone(), |t| rs(&w1.gather(t), &[picks, rank]));
        let tok = base.add(&emb.matmul(&w2)).top_k(1u64);
        toks.push(tok.cast(F));
        prev = Some(tok);
        embs.push(rs(&emb, &[picks, 1, rank]));
    }
    let cat = toks.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
    let ids = rs(&cat, &[pb]).cast(U);
    let st = embs.into_iter().reduce(|a, b| j1(&a, &b)).unwrap();
    let c = x_pre.concat(&rs(&st, &[pb, rank])).matmul(&proj);
    let conf = rs(&c.add_vector(&bias).act(Act::Sigmoid), &[pb]);
    m.finish([(Role::Tokens, &ids), (Role::Taps, &conf)])
}

fn step_suite() -> Graph {
    let m = Model::new(vec![Dim::fixed(Vocab, 512)]);
    let arms = [(3, "s1", 1, 64), (5, "s2", 4, 8), (7, "s3", 10, 256)];
    let mut ps = vec![pt(&[2, 8201], F), pt(&[2, 16], F), pt(&[2, 3, 512], F)];
    arms.iter()
        .for_each(|&(_, _, p, r)| ps.extend([pt(&[p, r], F), pt(&[p, 3, 600], F)]));
    let ins = m.entry_many(Forward, &ps);
    let step = |i: usize, nm, p, v, r| {
        let b1 = rs(&ins[i + 1].scale(1.0).slice(1, 1u64, 1u64), &[p, v]);
        b1.add(&ins[i].scale(1.0).matmul(&Linear::of(wt(&m, nm, &[v, r]))))
    };
    let (cur, y0) = (step(1, "w2", 2, 512, 16), ins[0].scale(1.0).top_k(1u64));
    let li = cur.top_k(1u64);
    let lif = li.cast(F);
    let pm = lif.shift(-511.0).max(0.0).min(1.0);
    let lv = cur.take(&li).add(&pm.scale(-1e30).scale(1e10));
    let pr = rs(&lv, &[2, 1, 1]).concat(&rs(&lif, &[2, 1, 1]));
    let sl = |c| rs(&pr.slice(2, c, 1u64), &[2, 1]);
    let y1 = sl(1).take(&sl(0).top_k(1u64)).cast(U);
    let [y2, y3, y4] = arms.map(|(i, n, p, r)| step(i, n, p, 600, r).top_k(1u64));
    m.finish([&y0, &y1, &y2, &y3, &y4].map(|y| (Role::Tokens, y)))
}

fn step_graph(picks: u64, vocab: u64, rank: u64, pair: bool) -> Graph {
    let m = Model::new(vec![Dim::fixed(Vocab, vocab)]);
    let [emb, b3] = m.entry(Forward, [pt(&[picks, rank], F), pt(&[picks, 3, vocab], F)]);
    let w2 = Linear::of(wt(&m, "w2", &[vocab, rank]));
    let cur = rs(&b3.slice(1, 1u64, 1u64), &[picks, vocab]).add(&emb.scale(1.0).matmul(&w2));
    let li = cur.top_k(1u64);
    if pair {
        let pr = rs(&cur.take(&li), &[picks, 1, 1]).concat(&rs(&li.cast(F), &[picks, 1, 1]));
        let tok = rs(&pr.slice(2, 1u64, 1u64), &[picks]).cast(U);
        m.finish([(Role::Logits, &pr), (Role::Tokens, &tok)])
    } else {
        m.finish([(Role::Tokens, &li)])
    }
}

fn cfg_dev_io(
    mut d: Device,
    wt: &'static dyn Load,
    act: &'static dyn Load,
    i4: bool,
    ks: &[&str],
) -> Device {
    ks.iter().for_each(|s| d.knobs.parse(s).unwrap());
    let mut pins = Pins::all(wt).activations(act).outputs(F3);
    if i4 {
        pins = pins.pin("w2", named("int4_g32").unwrap());
    }
    d.pinned(pins).with_compute(Compute::Bf16)
}

fn cfg_dev(d: Device, act: &'static dyn Load, i4: bool, ks: &[&str]) -> Device {
    cfg_dev_io(d, act, act, i4, ks)
}

fn dev_on(p: &Platform, act: &'static dyn Load, i4: bool, ks: &[&str]) -> Device {
    cfg_dev(Device::default().on(p.clone()), act, i4, ks)
}

fn lo(g: &Graph, d: &Device) -> Plan {
    lower(g, 0, &[], d).unwrap()
}

fn hs(p: &Plan, i: usize) -> usize {
    p.steps
        .iter()
        .filter(|s| s.rule == RULE && s.kernel.name() == ALL[i])
        .count()
}

fn sp_entry(p: &Plan) -> String {
    p.steps
        .iter()
        .find(|s| s.rule == RULE && s.kernel.name() == ALL[9])
        .unwrap()
        .kernel
        .source()
        .entry()
        .to_string()
}

fn sp_meta(p: &Plan) -> (usize, Shape) {
    let s = p
        .steps
        .iter()
        .find(|s| s.rule == RULE && s.kernel.name() == ALL[9])
        .unwrap();
    (
        s.kernel.needs().dynamic_shared,
        s.kernel.launches(s)[0].shape,
    )
}

/// CPU-only lowering, knob, and DS41 DSpark coverage.
#[test]
fn markov_lowering() {
    assert!(faults().iter().all(|f| !f.contains("dspark_markov")));
    assert_eq!(knob_faults(), Vec::<String>::new());
    let msl = include_str!("../src/dspark_markov.metal");
    assert_eq!(bare_bounds(msl, Backend::Metal), 0);

    let g17 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    let g15 = Platform::preset("metal", "applegpu_g15s").unwrap();
    let (gc, gs) = (core_graph(), step_suite());
    for plat in [&g17, &g15] {
        for act in [BF, F3] {
            let pc = lo(&gc, &dev_on(plat, act, false, &[]));
            let pcs = lo(&gc, &dev_on(plat, act, false, SP));
            assert!([0, 2, 6, 7].into_iter().all(|i| hs(&pc, i) > 0) && hs(&pc, 8) == 2);
            assert!(hs(&pcs, 3) > 0 && hs(&pcs, 5) > 0);
        }
        let pb = lo(&gs, &dev_on(plat, BF, false, &[]));
        let pbs = lo(&gs, &dev_on(plat, BF, false, SP));
        assert!(hs(&pb, 1) > 0 && hs(&pb, 5) > 0 && hs(&pb, 9) == 4);
        assert!(hs(&pbs, 3) > 0 && hs(&pbs, 4) > 0);
    }

    // DS41 DSpark block=5 and block=7 at C=1 and C=8.
    let m5 = dev_on(&g17, BF, false, &[]);
    for block in [5u64, 7u64] {
        for (picks, want_sm, want_gx) in [(1u64, 512usize, 320usize), (8, 1024, 1280)] {
            let p = lo(&dspark_walk(picks, block, 129_280, 256, 5120), &m5);
            let b = block as usize;
            let got = (hs(&p, 0), hs(&p, 9), hs(&p, 4), hs(&p, 7), hs(&p, 8));
            assert_eq!(got, (1, b, b, 1, 1));
            assert_eq!(sp_meta(&p), (want_sm, grid(want_gx, 128)));
            let want_e = if picks == 1 {
                "mdm_step_bf_p1"
            } else {
                "mdm_step_bf_p2"
            };
            assert_eq!(sp_entry(&p), want_e);
        }
        let g = dspark_walk(2, block, 129_280, 256, 5120);
        for off in ["dspark_markov:enabled=0", "metal_dspark_markov:enabled=0"] {
            let po = lo(&g, &dev_on(&g17, BF, false, &[off]));
            assert!(po.steps.iter().all(|s| s.rule != RULE));
        }
        for nf in [
            "dspark_markov:step_fuse=0",
            "metal_dspark_markov:step_fuse=0",
        ] {
            let pn = lo(&g, &dev_on(&g17, BF, false, &[nf]));
            assert!(hs(&pn, 9) == 0 && hs(&pn, 3) > 0);
        }
    }

    // Multi-block picks, rank=512, TG-cap shrink, and tuning knobs.
    let g12 = dspark_walk(12, 5, 129_280, 256, 5120);
    assert_eq!(sp_meta(&lo(&g12, &m5)), (2 * 256 * 2, grid(1920, 128)));
    let kn = &[
        "metal_dspark_markov:step_p_tile=4",
        "metal_dspark_markov:step_parts=64",
        "metal_dspark_markov:warps=8",
    ];
    let p_kn = lo(&g12, &dev_on(&g17, BF, false, kn));
    assert_eq!(sp_meta(&p_kn), (4 * 256 * 2, grid(192, 256)));
    assert_eq!(sp_entry(&p_kn), "mdm_step_bf_p4");
    let p512 = lo(&dspark_walk(8, 5, 163_840, 512, 5120), &m5);
    assert_eq!(sp_meta(&p512).0, 2 * 512 * 2);
    let g2k = dspark_walk(8, 5, 4096, 2048, 64);
    let m5_t8 = dev_on(&g17, BF, false, &["metal_dspark_markov:step_p_tile=8"]);
    assert_eq!(sp_meta(&lo(&g2k, &m5_t8.favoring(RULE))).0, 7 * 2048 * 2);

    // Non-Metal backends never select `metal_dspark_markov`.
    for (b, a) in [("cuda", "sm_121"), ("rocm", "gfx1151")] {
        let d = dev_on(&Platform::preset(b, a).unwrap(), BF, false, &[]);
        assert!(lo(&gc, &d).steps.iter().all(|s| s.rule != RULE));
    }
}

/// CPU-only lowering coverage for `int4_g32` `markov_w2`.
#[test]
fn markov_int4_lowering() {
    let g17 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    let g15 = Platform::preset("metal", "applegpu_g15s").unwrap();
    for plat in [&g17, &g15] {
        for act in [BF, F3] {
            let dev = cfg_dev_io(Device::default().on(plat.clone()), BF, act, true, &[]);
            for block in [5u64, 8u64] {
                for picks in [1u64, 2, 4, 8, 12] {
                    let p = lo(&dspark_walk(picks, block, 129_280, 256, 5120), &dev);
                    let b = block as usize;
                    assert_eq!(
                        (hs(&p, 0), hs(&p, 9), hs(&p, 4), hs(&p, 7), hs(&p, 8)),
                        (1, b, b, 1, 1)
                    );
                    assert!(
                        p.steps
                            .iter()
                            .all(|s| s.rule != "block_metal" && s.rule != "mm_metal")
                    );
                    let (sm, sh) = sp_meta(&p);
                    let pt = if plat.arch == "applegpu_g17d" { 2 } else { 4 };
                    assert_eq!(sm, picks.min(pt) as usize * 512);
                    let want_e = match picks.min(pt) {
                        1 => "mdm_step_i4_p1",
                        2 => "mdm_step_i4_p2",
                        _ => "mdm_step_i4_p4",
                    };
                    assert_eq!(sp_entry(&p), want_e);
                    if plat.arch == "applegpu_g17d" {
                        assert_eq!(sh, grid(picks.div_ceil(2) as usize * 320, 128));
                    }
                }
            }
            for (picks, rank, pair) in [
                (1, 32, false),
                (4, 96, false),
                (8, 256, true),
                (10, 512, false),
            ] {
                let p = lo(&step_graph(picks, 640, rank, pair), &dev);
                assert_eq!((hs(&p, 9), hs(&p, if pair { 5 } else { 4 })), (1, 1));
            }
        }
        let nf = dev_on(plat, BF, true, &["metal_dspark_markov:step_fuse=0"]);
        let pn = lo(&step_graph(4, 640, 256, false), &nf);
        assert!(hs(&pn, 9) == 0 && hs(&pn, 1) > 0);
    }
}

fn rand_tensor(shape: &[usize], rng: &mut Noise) -> IT {
    let n = shape.iter().product();
    IT::f32(shape.to_vec(), (0..n).map(|_| rng.draw() * 0.25).collect())
}

fn peaked_half(shape: &[usize], base: f32, peaks: &[(usize, f32)]) -> IT {
    let total: usize = shape.iter().product();
    let mut vals = vec![base; total];
    peaks.iter().for_each(|&(i, v)| vals[i] = v);
    vals[total / 2..].fill(f32::NEG_INFINITY);
    IT::f32(shape.to_vec(), vals)
}

fn walk_in(p: usize, b: usize, r: &mut Noise) -> [IT; 3] {
    let n = p * b;
    let toks = IT::u32(vec![n], (0..n as u32).map(|i| (i * 13) % 640).collect());
    let mut lv = vec![-2.0f32; n * 640];
    (0..n).for_each(|i| lv[i * 640 + (i * 53 + 7) % 640] = 8.0);
    [toks, rand_tensor(&[n, 64], r), IT::f32(vec![n, 640], lv)]
}

fn run_rt(mut rt: Box<dyn tessera_run::Run>, w: &[IT], x: &[IT]) -> Vec<IT> {
    let vs: Vec<_> = x.iter().map(IT::view).collect();
    (0..w.len()).for_each(|i| rt.load(i as u32, w[i].view()).unwrap());
    rt.run(&vs).unwrap()
}

fn eq_outs(got: &[IT], want: &[IT], tol: f32) {
    for (g, w) in got.iter().zip(want) {
        if let Ok(y) = w.view().to_f32() {
            assert!(max_abs_diff(&g.view().to_f32().unwrap(), &y) <= tol);
        } else {
            assert_eq!(g.indices().unwrap(), w.indices().unwrap());
        }
    }
}

/// Live Metal GPU parity against the reference interpreter.
#[test]
fn markov_parity() {
    let Some(cfg) = metal() else { return };
    let metals = [cfg];
    let (gc, gs) = (core_graph(), step_suite());
    let gw5 = dspark_walk(1, 5, 640, 256, 64);
    let gw7 = dspark_walk(8, 7, 640, 256, 64);
    let mut rng = Noise(31415);
    let wc = weights_with(&gc, &mut rng, |_| (0.0, 0.3));
    let ws = weights_with(&gs, &mut rng, |_| (0.0, 0.3));
    let ww5 = weights_with(&gw5, &mut rng, |_| (0.0, 0.2));
    let ww7 = weights_with(&gw7, &mut rng, |_| (0.0, 0.2));
    let ties = &[(5, 3.5), (11, 3.5)];
    let xc = [
        IT::u32(vec![8], vec![3, 7, 9, 1, 99, 2, 4, 5]),
        rand_tensor(&[6, 32], &mut rng),
        rand_tensor(&[2, 1, 16], &mut rng),
        peaked_half(&[2, 4200], -2.0, ties),
        peaked_half(&[2, 1, 6], -1.0, &[(1, 3.0), (2, 3.0), (3, 2.0)]),
        IT::u32(vec![2, 1, 6], (10..22).collect()),
        IT::u32(vec![2, 1], vec![5, 12]),
        IT::u32(vec![2, 1], vec![9, 44]),
    ];
    let mut xs = vec![
        peaked_half(&[2, 8201], -2.0, ties),
        rand_tensor(&[2, 16], &mut rng),
        peaked_half(&[2, 3, 512], -3.0, &[(585, 8.0)]),
    ];
    for (np, rk) in [(1, 64), (4, 8), (10, 256)] {
        let mut bv = vec![-2.0f32; np * 1800];
        (0..np).for_each(|i| bv[(i * 3 + 1) * 600 + (i * 37 + 19) % 600] = 8.0);
        xs.push(rand_tensor(&[np, rk], &mut rng));
        xs.push(IT::f32(vec![np, 3, 600], bv));
    }
    let (xw5, xw7) = (walk_in(1, 5, &mut rng), walk_in(8, 7, &mut rng));
    let want_c = run(&gc, &wc, 0, &xc).unwrap();
    let want_s = run(&gs, &ws, 0, &xs).unwrap();
    let want_5 = run(&gw5, &ww5, 0, &xw5).unwrap();
    let want_7 = run(&gw7, &ww7, 0, &xw7).unwrap();
    for cfg in &metals {
        let chk = |g: &Graph, a, ss: &[&[&str]], w: &[IT], x: &[IT], tol: f32, want: &[IT]| {
            for &s in ss {
                let p = lo(g, &cfg_dev(Device::guess(cfg), a, false, s));
                eq_outs(&run_rt(tessera_run::open(p, cfg).unwrap(), w, x), want, tol);
            }
        };
        chk(&gc, BF, &[&[], SP], &wc, &xc, 2e-2, &want_c);
        chk(&gc, F3, &[&[], SP], &wc, &xc, 1e-4, &want_c);
        chk(&gs, BF, &[&[], SP, T1], &ws, &xs, 0.0, &want_s);
        chk(&gw5, BF, &[&[], T1], &ww5, &xw5, 2e-2, &want_5);
        chk(&gw7, BF, &[&[], T1], &ww7, &xw7, 2e-2, &want_7);
    }
}

/// Live Metal GPU parity for `int4_g32` `StepPeaks`.
#[test]
fn markov_int4_parity() {
    let Some(cfg) = metal() else { return };
    let metals = [cfg];
    let (i4, mut rng) = (named("int4_g32").unwrap(), Noise(91827));
    let nf = &["metal_dspark_markov:step_fuse=0"];
    let cmp = |g: &Graph, w: &[IT], x: &[IT], want: &[IT], exp: usize, arms: &[&[&str]]| {
        for cfg in &metals {
            let pu = lo(g, &cfg_dev(Device::guess(cfg), BF, true, nf));
            assert_eq!(hs(&pu, 9), 0);
            let uref = run_rt(tessera_run::open(pu, cfg).unwrap(), w, x);
            for &kn in arms {
                let pf = lo(g, &cfg_dev(Device::guess(cfg), BF, true, kn));
                assert_eq!(hs(&pf, 9), exp);
                let got = run_rt(tessera_run::open(pf, cfg).unwrap(), w, x);
                eq_outs(&got, want, 2e-2);
                eq_outs(&got, &uref, 2e-2);
            }
        }
    };
    for (np, rk, pair) in [
        (1, 32, true),
        (4, 96, true),
        (8, 256, true),
        (10, 256, false),
    ] {
        let g = step_graph(np as u64, 640, rk as u64, pair);
        let emb = rand_tensor(&[np, rk], &mut rng);
        let ef = emb.floats().unwrap();
        let mut wv: Vec<f32> = (0..640 * rk).map(|_| rng.draw() * 0.25).collect();
        for ip in 0..np {
            let win = (ip * 67 + 29) % 640;
            (0..rk).for_each(|c| wv[win * rk + c] += 0.35 * ef[ip * rk + c]);
        }
        let w2_rt = IT::f32(vec![640, rk], i4.roundtrip(&wv));
        let w2 = IT::f32(vec![640, rk], wv);
        let ins = [emb, rand_tensor(&[np, 3, 640], &mut rng)];
        let want = run(&g, &[w2_rt], 0, &ins).unwrap();
        let arms: &[&[&str]] = if np == 8 { &[&[], T1] } else { &[&[]] };
        cmp(&g, std::slice::from_ref(&w2), &ins, &want, 1, arms);
    }
    for (np, blk) in [(1, 5), (8, 7)] {
        let g = dspark_walk(np as u64, blk as u64, 640, 256, 64);
        let ws = weights_with(&g, &mut rng, |_| (0.0, 0.2));
        let mut ws_rt = ws.clone();
        ws_rt[1] = IT::f32(vec![640, 256], i4.roundtrip(ws[1].floats().unwrap()));
        let xs = walk_in(np, blk, &mut rng);
        let want = run(&g, &ws_rt, 0, &xs).unwrap();
        cmp(&g, &ws, &xs, &want, blk, &[&[], T1]);
        for cfg in &metals {
            let d = cfg_dev_io(Device::guess(cfg), BF, F3, true, &[]);
            let pf = lo(&g, &d);
            assert_eq!((hs(&pf, 9), hs(&pf, 8)), (blk, 1));
            eq_outs(
                &run_rt(tessera_run::open(pf, cfg).unwrap(), &ws, &xs),
                &want,
                2e-2,
            );
        }
    }
}
