//! Solo DFlash runner and drafter window/TP tests.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tessera_engine::comm::{Error as CommError, Sockets, Transport};
use tessera_engine::testing::{
    collect_ids, gen_ids, host_settings, loopback_links, open_engine, req,
};
use tessera_engine::{Event, Reason, Recipe};
use tessera_engine_hooks::{TapsIn, open_rank};
use tessera_graph::DimName::{Context, Embedding, Picks, Rows, Segments, Seqs};
use tessera_graph::{Graph, Parts, PathSeg, Role};
use tessera_interp::{Tensor, run_ranks};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Cache, Cluster, Device, Pins, Wants, Weight};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate::Speculate;
use tessera_speculate_cases::testing::{open_drafter, open_tp_dflash, spec_events, target_spec};
use tessera_speculate_draft::TapJob;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

struct Counting(Sockets, Arc<AtomicUsize>);

impl Transport for Counting {
    fn rank(&self) -> u32 {
        self.0.rank()
    }

    fn ranks(&self) -> u32 {
        self.0.ranks()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.1.fetch_add(1, Ordering::Relaxed);
        self.0.exchange(mine)
    }
}

#[test]
fn tp_early_stop() {
    let mut cfg = Config::toy(1, 24);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 1, 24);
    let (tg, dg) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let s = host_settings();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let exchanges = Arc::new(AtomicUsize::new(0));
    let (tg1, dg1, s1_cfg) = (tg.clone(), dg.clone(), s.clone());
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = open_tp_dflash(
            (&tg1, 61),
            (&dg1, 67),
            24,
            false,
            &s1_cfg,
            (Box::new(s1), c1),
        );
        Speculate::new(&mut te, &mut dr).unwrap().follow().unwrap();
    });
    let links = (Box::new(s0) as _, Counting(c0, exchanges.clone()));
    let (mut target, mut drafter) = open_tp_dflash((&tg, 61), (&dg, 67), 24, false, &s, links);
    let mut spec = Speculate::new(&mut target, &mut drafter).unwrap();
    // Normal multi-step request uses only request-start and end sync.
    let (full, stats) = spec_events(|e| spec.generate(req(&[2, 6, 1], 7), e));
    assert!(stats.steps >= 2);
    assert_eq!(exchanges.load(Ordering::Relaxed), 2);
    // Early emit stop avoids hangs and allows later requests.
    let mut cut = Vec::new();
    let cut_stats = spec
        .generate(req(&[2, 6, 1], 7), &mut |e| {
            cut.push(e);
            collect_ids(&cut).len() < 2
        })
        .unwrap();
    assert_eq!(cut_stats.emitted, 2);
    assert_eq!(collect_ids(&cut), collect_ids(&full)[..2]);
    assert_eq!(cut.last(), Some(&Event::Done(Reason::Stop)));
    let (after, _) = spec_events(|e| spec.generate(req(&[4, 1, 5], 5), e));
    assert_eq!(collect_ids(&after).len(), 5);
    target.dismiss().unwrap();
    follower.join().unwrap();
}

fn toy_feeds(tap_w: usize) -> Vec<Tensor> {
    vec![
        Tensor::u32(vec![4], vec![2, 0, 0, 0]),
        Tensor::u32(vec![4], vec![2, 3, 4, 5]),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], vec![5; 4]),
        Tensor::f32(vec![2, tap_w], vec![0.1; 2 * tap_w]),
        Tensor::u32(vec![6], vec![0, 1, 2, 3, 4, 5]),
        Tensor::u32(vec![6], vec![0; 6]),
    ]
}

#[test]
fn bf16_store_tp2() {
    let spec = target_spec(1024, 16, 2, false);
    let g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 24));
    let sh = tessera_models::dflash_shard::shard(&g, &Parts::even(2), &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(tessera_graph::DType::F32);
    let tap_w = g.dims.iter().find(|d| d.name == Embedding).unwrap();
    let tap_w = tap_w.size.max() as usize;
    let mk_w = |g: &Graph, pos: usize, neg: usize| {
        let mut w = weights(g, &mut Noise(83));
        let at = g
            .weights
            .iter()
            .position(|wt| matches!(wt.path.last(), Some(PathSeg::Field(f)) if f == "head"))
            .unwrap();
        let cols = w[at].shape[1];
        let mut d = vec![0.0f32; w[at].shape[0] * cols];
        d[pos * cols..(pos + 1) * cols].fill(100.0);
        d[neg * cols..(neg + 1) * cols].fill(-100.0);
        w[at] = Tensor::f32(w[at].shape.clone(), d);
        w
    };
    for (pos, neg) in [(333usize, 335usize), (777, 779)] {
        let want = run_ranks(&sh, &mk_w(&g, pos, neg), 0, &toy_feeds(tap_w), 2).unwrap()[0]
            .indices()
            .unwrap()
            .to_vec();
        let run_one = move |g: Graph, sh: Graph, rank: u32, sums: Sockets| {
            let s = host_settings();
            let dev = Device::guess(&s)
                .pinned(Pins::default().activations(BF16_FORM))
                .zoned(Cluster::two("a", "b"))
                .ranked(vec![0, 1])
                .uneven(Parts::even(2).0)
                .as_rank(rank);
            let dims = [
                (Seqs, 1),
                (Rows, 2),
                (Context, 6),
                (Segments, 1),
                (Picks, 1),
            ];
            let plan = Cache::default()
                .wanting(&sh, 0, Wants::role(&sh, 0, Role::Tokens), &dims, &[], &dev)
                .unwrap()
                .0
                .clone();
            let mut r = open_rank(plan, &s, sums, None).unwrap();
            for (i, t) in mk_w(&g, pos, neg).iter().enumerate() {
                r.load_weight(i as u32, &Weight::Floats(t.clone())).unwrap();
            }
            let f = toy_feeds(tap_w);
            let v: Vec<_> = f.iter().map(Tensor::view).collect();
            r.run(&v).unwrap()[0].indices().unwrap().to_vec()
        };
        let [[s0, s1], _] = loopback_links();
        let (g1, sh1) = (g.clone(), sh.clone());
        let h1 = std::thread::spawn(move || run_one(g1, sh1, 1, s1));
        let got0 = run_one(g.clone(), sh.clone(), 0, s0);
        assert_eq!(got0, h1.join().unwrap());
        assert_eq!(got0, want);
        assert!(got0.iter().all(|&id| id == pos || id == neg));
    }
}

#[test]
fn noncausal_window_bounds() {
    let spec = target_spec(16, 16, 2, false);
    let mut g_cfg = dflash::Config::toy(&spec, 16, 0, 2, 65_536);
    (g_cfg.sliding_window, g_cfg.sample_from_anchor) = (Some(2048), true);
    let g65k = dflash::stepper::<Norm>(&g_cfg);
    assert!(tessera_lower::sliding_ring_with(&g65k, 0, &Default::default()).is_some());
    assert!(
        tessera_models::dflash_shard::shard(&g65k, &Parts::even(2), &|_, _, _, _| true).is_ok()
    );

    let mut cfg = dflash::Config::toy(&spec, 16, 0, 2, 2080);
    (cfg.sliding_window, cfg.sample_from_anchor) = (Some(2048), true);
    let g = dflash::stepper::<Norm>(&cfg);
    let w = weights(&g, &mut Noise(101));
    let s = host_settings();
    let tw = g
        .dims
        .iter()
        .find(|d| d.name == Embedding)
        .unwrap()
        .size
        .max() as usize;
    let wants = Wants::role(&g, 0, Role::Logits);
    let make_taps = |n: usize, seed: f32| -> Vec<f32> {
        (0..n * tw)
            .map(|i| ((i as f32 * 0.13 + seed).sin()) * 0.5)
            .collect()
    };
    let mut dr = open_drafter(&g, &w, 2080, 16, 0, &s);
    let mut check_vis = |start: usize, key: usize, want_rows: [bool; 16]| {
        let base = make_taps(start, 0.2);
        let mut pert = base.clone();
        for x in &mut pert[key * tw..(key + 1) * tw] {
            *x += 50.0;
        }
        let o0 = dr
            .run_taps(0, 3, start, 0, TapsIn::Host(&base), wants)
            .unwrap();
        let l0 = dr.read_draft_logits(&o0).unwrap().unwrap().1;
        let o1 = dr
            .run_taps(1, 3, start, 0, TapsIn::Host(&pert), wants)
            .unwrap();
        let l1 = dr.read_draft_logits(&o1).unwrap().unwrap().1;
        let got: [bool; 16] = std::array::from_fn(|r| {
            l0[r * 16..(r + 1) * 16]
                .iter()
                .zip(&l1[r * 16..(r + 1) * 16])
                .any(|(a, b)| (a - b).abs() > 1e-4)
        });
        assert_eq!(got, want_rows, "start={start} key={key}");
    };
    let mut r0_only = [false; 16];
    r0_only[0] = true;
    let mut r0_14 = [true; 16];
    r0_14[15] = false;
    check_vis(2047, 0, r0_only);
    check_vis(2047, 14, r0_14);
    check_vis(2047, 15, [true; 16]);
    check_vis(2048, 0, [false; 16]);
    check_vis(2048, 1, r0_only);
    check_vis(2048, 15, r0_14);
    check_vis(2048, 16, [true; 16]);
    check_vis(4, 0, [true; 16]);

    // Interleaved batch starts and partial-tail follow-up match solo.
    let (t0, t1) = (make_taps(2047, 0.5), make_taps(5, 1.1));
    let (f0, f1) = (make_taps(3, 1.7), make_taps(3, 2.3));
    let mut solo = open_drafter(&g, &w, 2080, 16, 0, &s);
    let mut one = |sl, a, st, cp, t| {
        let o = solo
            .run_taps(sl, a, st, cp, TapsIn::Host(t), wants)
            .unwrap();
        solo.read_draft_logits(&o).unwrap().unwrap().1
    };
    let (s0_toks, s0b_toks) = (one(0, 3, 2047, 0, &t0), one(0, 5, 2050, 2047, &f0));
    let (s1_toks, s1b_toks) = (one(1, 4, 5, 0, &t1), one(1, 6, 8, 5, &f1));

    let mut batch = open_drafter(&g, &w, 2080, 16, 0, &s);
    let job = |slot, anchor, start, ctx_pos, taps| TapJob {
        slot,
        anchor,
        start,
        ctx_pos,
        taps: TapsIn::Host(taps),
        gumbel: None,
    };
    let bw = batch.draft_wants();
    let jobs1 = [job(0, 3, 2047, 0, &t0), job(1, 4, 5, 0, &t1)];
    let b1 = batch.run_taps_batch(&jobs1, bw).unwrap();
    let b1_out = batch.read_draft_coupled(&b1, &[None, None]).unwrap();
    let jobs2 = [job(0, 5, 2050, 2047, &f0), job(1, 6, 8, 5, &f1)];
    let b2 = batch.run_taps_batch(&jobs2, bw).unwrap();
    let b2_out = batch.read_draft_coupled(&b2, &[None, None]).unwrap();
    let argmax = |logits: &[f32]| -> Vec<u32> {
        logits
            .as_chunks::<16>()
            .0
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32
            })
            .collect()
    };
    assert_eq!(b1_out[0].0, argmax(&s0_toks));
    assert_eq!(b1_out[1].0, argmax(&s1_toks));
    assert_eq!(b2_out[0].0, argmax(&s0b_toks));
    assert_eq!(b2_out[1].0, argmax(&s1b_toks));
}

#[test]
fn window_trim_solo() {
    let mut t_cfg = Config::toy(2, 64);
    (t_cfg.tied, t_cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(
        t_cfg.stack.vocab,
        t_cfg.stack.hidden,
        t_cfg.stack.layers,
        false,
    );
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 2, 20);
    d_cfg.sliding_window = Some(6);
    let (tg, dg) = (
        stepper::<Norm, Swiglu>(&t_cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let (tw, dw) = (weights(&tg, &mut Noise(107)), weights(&dg, &mut Noise(109)));
    let s = host_settings();
    let p_over: Vec<u32> = (0..26).map(|i| (i * 3 + 1) % 16).collect();
    let p_cross: Vec<u32> = (0..8).map(|i| (i * 5 + 2) % 16).collect();
    let want_over = gen_ids(
        &mut open_engine(&tg, &tw, 64, &Recipe::default(), &s),
        req(&p_over, 8),
    );
    let want_cross = gen_ids(
        &mut open_engine(&tg, &tw, 64, &Recipe::default(), &s),
        req(&p_cross, 18),
    );
    let over = (&p_over, 8, &want_over, None);
    let cross = (&p_cross, 18, &want_cross, None);
    for (p, max, want, chunk) in [over, cross, (&p_cross, 18, &want_cross, Some(5))] {
        let mut te = open_engine(&tg, &tw, 64, &Recipe::default(), &s);
        let mut dr = open_drafter(&dg, &dw, 20, 4, 0, &s);
        let (ev, st) = spec_events(|e| {
            let solo = Speculate::new(&mut te, &mut dr).unwrap();
            match chunk {
                Some(rows) => solo.with_prefill_chunk(rows),
                None => solo,
            }
            .generate(req(p, max), e)
        });
        assert!(st.dflash_steps > 0);
        assert_eq!(&collect_ids(&ev), want);
    }
}

/// TP=2 sharding parity for wide-block DSpark entries.
#[test]
fn dspark_wide_tp2() {
    use tessera_graph::{DType, Parts, PathSeg, verify};
    use tessera_interp::{Tensor, run, run_ranks};
    use tessera_models::ds41::{self, Moe, dspark};
    use tessera_models::shared::dflash_shard::shard as shard_dflash;
    use tessera_testkit::max_abs_diff;

    let mut tcfg = ds41::Config::ds41_small();
    (tcfg.stack.max_seqs, tcfg.stack.max_context) = (2, 32);
    for shortlist in [0u64, 16] {
        let mut dcfg = dspark::Config::small(&tcfg);
        (dcfg.wide_block_size, dcfg.markov_shortlist) = (Some(5), shortlist);
        let g = dspark::stepper::<Moe>(&dcfg);
        verify(&g).unwrap();
        assert_eq!(g.entries.len(), 5);
        let sh = shard_dflash(&g, &Parts::even(2), &|_, _, _, _| true)
            .unwrap()
            .graph
            .wired(DType::F32);
        verify(&sh).unwrap();
        let [pc, ps] = dcfg.plain_rope();
        let mut ws = weights(&g, &mut Noise(41 + shortlist));
        for (w, t) in g.weights.iter().zip(&mut ws) {
            let n = PathSeg::dotted(&w.path);
            if n == "plain_cos" || n == "plain_sin" {
                *t = Tensor::f32(
                    t.shape.clone(),
                    if n == "plain_cos" { &pc } else { &ps }.clone(),
                );
            } else if n.ends_with(".scale") {
                *t = Tensor::f32(t.shape.clone(), vec![0.1; t.len()]);
            }
        }
        let u = |v: Vec<u32>| Tensor::u32(vec![v.len()], v);
        let (picks, tw) = (2usize, dcfg.tap_width() as usize);
        let taps: Vec<f32> = (0..4 * tw)
            .map(|i| ((i * 7 + 3) % 19) as f32 * 0.05)
            .collect();
        for (entry, blk, with_ctx) in [(0, 3, true), (1, 3, false), (3, 5, true), (4, 5, false)] {
            let ctx = if with_ctx { 2usize } else { 0 };
            let mut toks = vec![dcfg.noise_token; picks * blk];
            (toks[0], toks[blk]) = (5, 11);
            let [mut bpos, mut bslots, mut kvpos, mut kvslots]: [Vec<u32>; 4] = Default::default();
            for s in 0..picks as u32 {
                kvpos.extend(0..ctx as u32);
                kvslots.extend(std::iter::repeat_n(s, ctx));
                bpos.extend(ctx as u32..(ctx + blk) as u32);
                bslots.extend(std::iter::repeat_n(s, blk));
            }
            kvpos.extend_from_slice(&bpos);
            kvslots.extend_from_slice(&bslots);
            let mut ins = vec![
                u(toks),
                u(bpos),
                u(bslots),
                u(vec![(ctx + blk - 1) as u32; picks * blk]),
            ];
            if with_ctx {
                ins.push(Tensor::f32(vec![picks * ctx, tw], taps.clone()));
            }
            ins.extend([u(kvpos), u(kvslots)]);
            let (want, got) = (
                run(&g, &ws, entry, &ins).unwrap(),
                run_ranks(&sh, &ws, entry, &ins, 2).unwrap(),
            );
            assert_eq!(got[0].indices().unwrap(), want[0].indices().unwrap());
            assert!(max_abs_diff(got[1].floats().unwrap(), want[1].floats().unwrap()) < 1e-4);
            assert!(max_abs_diff(got[2].floats().unwrap(), want[2].floats().unwrap()) < 1e-4);
        }
    }
}
