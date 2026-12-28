//! Hy4 DFly2 speculative decoding and batch parity tests.

mod common;

use common::tp_kv_grow::{dfly_pair, load_dfly};
use common::{
    answer, collect_ids, float_weights, gen_ids, greedy_answers, host_settings, kept_count,
    loopback_links, open_on, req, run_all, two_place,
};
use tessera_engine::comm::Sockets;
use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings, ThinkLimit};
use tessera_engine_hooks::Hooks;
use tessera_models::hy4;
use tessera_speculate::{BatchDfly, DflyDrafter, DflySpeculate, SlotDraft, SpecLen};

/// A float-weight engine on one rank.
fn open_loaded(g: Graph, ctx: usize, recipe: &Recipe, settings: &Settings, seed: u64) -> Engine {
    open_on(g, None, (ctx, recipe, settings), (seed, false))
}

fn collect_spec(spec: &mut DflySpeculate<'_>, max_tokens: usize) -> Vec<u32> {
    let mut out = Vec::new();
    spec.generate(req(&[1, 3, 5, 7, 9, 11], max_tokens), &mut |ev| {
        if let Event::Token(t) = ev {
            out.push(t);
        }
        true
    })
    .unwrap();
    spec.settle().unwrap();
    out
}

#[test]
fn dfly_matches_target() {
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair(hy4::Config::hy4_small(), (32, 32), (2048, 1));
    let dfly_w = float_weights(&dfly_g, 19);
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let ref_toks = gen_ids(
        &mut open_loaded(plain_g, 32, &recipe, &settings, 7),
        req(&[1, 3, 5, 7, 9, 11], 10),
    );
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, 7);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    assert_eq!(drafter.weight_count() as usize, dfly_w.len());
    assert!(drafter.share(0).is_none());
    load_dfly(&mut drafter, &dfly_w);
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(collect_spec(&mut spec, 10), ref_toks);
}

fn open_ranked_dfly(
    (tg, dg): (Graph, Graph),
    mask: u32,
    cfg: (&Recipe, &Settings),
    links: [Sockets; 3],
) -> (Engine, DflyDrafter) {
    let [ts, tc, ds] = links;
    let (tw, dw) = (float_weights(&tg, 7), float_weights(&dg, 19));
    let mut te = Engine::open_ranked(tg, 32, cfg, two_place(false), ts, Box::new(tc)).unwrap();
    te.load(&tw).unwrap();
    let mut dr = DflyDrafter::open_ranked(dg, 32, mask, cfg, two_place(false), ds).unwrap();
    load_dfly(&mut dr, &dw);
    (te, dr)
}

fn with_tp_dfly<R>(
    graphs: (Graph, Graph),
    mask: u32,
    recipe: &Recipe,
    settings: &Settings,
    follow_fn: impl FnOnce(&mut Engine, &mut DflyDrafter) + Send + 'static,
    lead_fn: impl FnOnce(&mut Engine, &mut DflyDrafter) -> R,
) -> R {
    let [[ts0, ts1], [tc0, tc1]] = loopback_links();
    let [[ds0, ds1], _] = loopback_links();
    let (fg, s_f, r_f) = (graphs.clone(), settings.clone(), recipe.clone());
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = open_ranked_dfly(fg, mask, (&r_f, &s_f), [ts1, tc1, ds1]);
        follow_fn(&mut te, &mut dr);
    });
    let (mut target, mut drafter) =
        open_ranked_dfly(graphs, mask, (recipe, settings), [ts0, tc0, ds0]);
    assert!((0..drafter.weight_count()).any(|at| drafter.share(at).is_some()));
    let res = lead_fn(&mut target, &mut drafter);
    target.dismiss().unwrap();
    follower.join().unwrap();
    res
}

/// The target and the drafter both wrap sliding rings.
#[test]
fn dfly_self_ring_parity() {
    let steps = 20;
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair(hy4::Config::hy4_small_sparse(), (4096, 4096), (8, 1));
    assert!(tessera_lower::sliding_ring(&dfly_g, 0).is_some());
    let dfly_w = float_weights(&dfly_g, 29);
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let mut base = open_loaded(plain_g, 4096, &recipe, &settings, 11);
    assert!(
        base.stateful(),
        "hy4_small at ctx=4096 must use a sliding ring"
    );
    let ref_toks = gen_ids(&mut base, req(&[1, 3, 5, 7, 9, 11], steps));
    let mut target = open_loaded(tapped_g, 4096, &recipe, &settings, 11);
    assert!(target.stateful());
    let mut drafter = DflyDrafter::open(dfly_g, 4096, dcfg.mask_token, &recipe, &settings).unwrap();
    load_dfly(&mut drafter, &dfly_w);
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(collect_spec(&mut spec, steps), ref_toks);
}

fn dfly_pair_evs(batch: &mut BatchDfly<'_>, requests: [Request; 2]) -> [Vec<Event>; 2] {
    run_all(batch, requests.into()).try_into().unwrap()
}

fn open_batch_dfly<'a>(t: &'a mut Engine, d: &'a mut DflyDrafter, k: usize) -> BatchDfly<'a> {
    BatchDfly::new(t, d)
        .unwrap()
        .with_spec_len(SpecLen::fixed(k))
        .with_prefill_chunk(4)
}

#[test]
fn dfly_batch_matches_single() {
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair(hy4::Config::hy4_small(), (32, 32), (2048, 2));
    let dfly_w = float_weights(&dfly_g, 19);
    let (recipe, settings) = (paged(), Settings::default());
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, 7);
    let (p0, p1, p2) = ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8], [7]);
    let [want0, want1] = [p0.as_slice(), p1.as_slice()].map(|p| gen_ids(&mut base, req(p, 8)));
    // A zero budget bans the first greedy id.
    let think = Some(ThinkLimit {
        open: tessera_engine::TokenSeq::one(want0[0]),
        close: tessera_engine::TokenSeq::one(want0[1]),
        budget: 0,
        inside: false,
    });
    let ask = || Request {
        think,
        ..req(&p0, 8)
    };
    let limited = gen_ids(&mut base, ask());
    assert!(!limited.contains(&want0[0]), "{limited:?}");
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, 7);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    load_dfly(&mut drafter, &dfly_w);
    let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
    assert!(batch.reuse());
    let g = dfly_pair_evs(&mut batch, [req(&p0, 8), req(&p1, 8)]).map(|e| collect_ids(&e));
    assert_eq!(g, [want0.clone(), want1.clone()]);
    let t = dfly_pair_evs(&mut batch, [ask(), req(&p1, 8)]).map(|e| collect_ids(&e));
    assert_eq!(t, [limited, want1.clone()]);
    let r = |(p, t, l): (&[u32], f32, usize)| {
        let mut q = req(p, 4);
        (q.sampling.temperature, q.sampling.seed, q.logprobs) = (t, Some(3), Some(l));
        q
    };
    let cs = [(&p0[..], 2.0, 3), (&p1[..], 0.0, 2), (&p2[..], 2.0, 3)];
    let [bs0, bg1, bs2] = cs.map(|c| {
        let mut e = Vec::new();
        base.generate(r(c), &mut |x| e.push(x)).unwrap();
        first_ev(&e)
    });
    assert!(bs0.0 != want0[0] && bs2.0 != gen_ids(&mut base, req(&p2, 1))[0]);
    let [se, ge] = dfly_pair_evs(&mut batch, [r(cs[0]), r(cs[1])]);
    let [me, pe] = dfly_pair_evs(&mut batch.with_prefill_chunk(8), [r(cs[2]), req(&p1, 4)]);
    let (f, w4) = (first_ev, &want1[..4]);
    assert_eq!((f(&se), f(&ge), f(&me), f(&pe).1), (bs0, bg1, bs2, 0));
    assert_eq!((&collect_ids(&ge)[..], &collect_ids(&pe)[..]), (w4, w4));
}

/// Turns two and four reuse turns one and three.
#[test]
fn dfly_batch_reuses() {
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair(hy4::Config::hy4_small_sparse(), (4096, 4096), (8, 2));
    let dfly_w = float_weights(&dfly_g, 38);
    let settings = Settings::default();
    let mut base = open_loaded(plain_g, 4096, &Recipe::default(), &settings, 11);
    let first = [1, 3, 5, 7, 9, 11];
    let ids = gen_ids(&mut base, req(&first, 12));
    let mut asks = vec![(first.to_vec(), 12), ([&first[..], &ids, &[9]].concat(), 4)];
    let mut want = greedy_answers(&mut base, &asks);
    let cut = want[0][..5].to_vec();
    let next = ([&first[..], &cut, &[9]].concat(), 4);
    want.extend([cut, gen_ids(&mut base, req(&next.0, 4))]);
    asks.extend([(first.to_vec(), 12), next]);
    for (is_paged, recipe) in [(false, Recipe::default()), (true, paged())] {
        let mut target = open_loaded(tapped_g.clone(), 4096, &recipe, &settings, 11);
        let mut drafter =
            DflyDrafter::open(dfly_g.clone(), 4096, dcfg.mask_token, &recipe, &settings).unwrap();
        load_dfly(&mut drafter, &dfly_w);
        assert_eq!(target.lanes().is_some(), is_paged);
        assert!(drafter.lanes().is_none());
        assert!(tessera_speculate::dfly_ring_slack(&drafter) < usize::MAX);
        let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
        assert!(batch.reuse());
        let mut kept_rows = Vec::new();
        for (n, ((p, max), w)) in asks.iter().zip(&want).enumerate() {
            let stop = want[0][5..6].repeat(usize::from(n == 2));
            let ask = Request {
                stop,
                ..req(p, *max)
            };
            let evs = run_all(&mut batch, vec![ask]).remove(0);
            assert_eq!(&collect_ids(&evs), w);
            kept_rows.push(kept_count(&evs));
            if n == 2 {
                // Turn three stops mid-block after an accepted draft.
                let last = &evs[evs.len() - 2];
                assert!(matches!(last, Event::Spec { accepted: 1.., .. }), "{evs:?}");
            }
        }
        // Turn one leaves its last token unwritten.
        assert_eq!(kept_rows, [0, 6 + 12 - 1, 4, 6 + 5]);
        if is_paged {
            let other = [2, 4, 6, 8, 10, 12];
            let ow = gen_ids(&mut base, req(&other, 6));
            let oe = dfly_pair_evs(&mut batch, [req(&other, 6), req(&asks[1].0, 4)]);
            assert_eq!(
                [collect_ids(&oe[0]), collect_ids(&oe[1])],
                [ow, want[1].clone()]
            );
            assert!(kept_count(&oe[1]) >= 4);
        }
    }
}

#[test]
fn dfly_batch_tp_matches() {
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair(hy4::Config::hy4_small(), (32, 32), (2048, 1));
    let (recipe, settings) = (paged(), host_settings());
    let (p0, p1) = ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8]);
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, 7);
    let [want0, want1] = [p0.as_slice(), p1.as_slice()].map(|p| gen_ids(&mut base, req(p, 6)));
    let k = dcfg.draft_k as usize;
    let got = with_tp_dfly(
        (tapped_g, dfly_g),
        dcfg.mask_token,
        &recipe,
        &settings,
        move |te, dr| open_batch_dfly(te, dr, k).follow().unwrap(),
        move |target, drafter| {
            let mut batch = open_batch_dfly(target, drafter, k);
            dfly_pair_evs(&mut batch, [req(&p0, 6), req(&p1, 6)]).map(|e| collect_ids(&e))
        },
    );
    assert_eq!(got, [want0, want1]);
}

/// A follower whose kept pool picks another slot fails.
#[test]
fn dfly_follower_slot_err() {
    let (_, tapped_g, dfly_g, dcfg) = dfly_pair(hy4::Config::hy4_small(), (32, 32), (2048, 2));
    let (recipe, settings) = (paged(), Settings::default());
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, 7);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
    batch.submit(req(&[1, 3, 5], 4), Box::new(|_| true));
    // Rank 0 holds one slot. The follower picks the other.
    let admitted = SlotDraft::admit_local(&mut batch, false).unwrap();
    let res = SlotDraft::admit(&mut batch, admitted, true);
    assert!(
        matches!(res, Err(tessera_engine::Error::RowPlace)),
        "{res:?}"
    );
    // A dense drafter with a paged target refuses reuse.
    let dense_g = dfly_pair(hy4::Config::hy4_small(), (32, 32), (2048, 2)).2;
    let dense = DflyDrafter::open(dense_g, 32, dcfg.mask_token, &Recipe::default(), &settings);
    let mut dense = dense.unwrap();
    assert!(!open_batch_dfly(&mut target, &mut dense, dcfg.draft_k as usize).reuse());
}

fn paged() -> Recipe {
    Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    }
}

fn first_ev(evs: &[Event]) -> (u32, usize, Option<tessera_engine_hooks::TokenLogprob>) {
    let mut lps = Vec::new();
    for e in evs {
        if let Event::Logprob(l) = e {
            lps.push(l.clone());
        }
    }
    (collect_ids(evs)[0], lps.len(), lps.into_iter().next())
}

#[test]
fn dfly_prompt_lp() {
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair(hy4::Config::hy4_small(), (32, 32), (2048, 2));
    let dfly_w = float_weights(&dfly_g, 19);
    let (recipe, settings) = (paged(), Settings::default());
    let prompt = [1, 3, 5, 7, 9, 11];
    let mk = |max_tokens| Request {
        logprobs: Some(1),
        prompt_logprobs: Some(1),
        ..req(&prompt, max_tokens)
    };
    let run = |batch: &mut BatchDfly<'_>, q: Request| run_all(batch, vec![q]).remove(0);
    let plps = |evs: &[Event]| -> Vec<f32> {
        evs.iter()
            .filter_map(|e| match e {
                Event::PromptLogprobs(v) => Some(v.iter().map(|x| x.logprob)),
                _ => None,
            })
            .flatten()
            .collect()
    };
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, 7);
    let mut ref_batch = tessera_engine::Batch::new(&mut base, Box::new(tessera_engine::Fair));
    let ref_evs = [0, 1, 2].map(|max| answer(&mut ref_batch, mk(max)));
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, 7);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    load_dfly(&mut drafter, &dfly_w);
    let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
    assert!(batch.reuse());
    for (max, want) in [0, 1, 2].into_iter().zip(&ref_evs) {
        let got = run(&mut batch, mk(max));
        assert_eq!(collect_ids(&got), collect_ids(want));
        assert_eq!(kept_count(&got), 0);
        let (gp, wp) = (plps(&got), plps(want));
        assert_eq!((gp.len(), wp.len()), (prompt.len() - 1, prompt.len() - 1));
        for (g, w) in gp.iter().zip(&wp) {
            assert!((g - w).abs() < 1e-4, "max={max} got {g} want {w}");
        }
        if max == 1 {
            let after = run(&mut batch, req(&prompt, 4));
            assert_eq!(kept_count(&after), 0);
            assert_eq!(collect_ids(&after), gen_ids(&mut base, req(&prompt, 4)));
        }
    }
}

fn dfly_v21_pair(slots: u64) -> (Graph, Graph, Graph, hy4::dfly::DflyConfig) {
    let (plain_g, tapped_g, _, mut dcfg) =
        dfly_pair(hy4::Config::hy4_small(), (32, 32), (2048, slots));
    dcfg.fusion = hy4::dfly::DflyFusion::Fuse012;
    dcfg.correction = hy4::dfly::DflyCorrection::Logit {
        intermediate: dcfg.hidden,
        rank: 8,
        num_slots: Some(3),
    };
    dcfg.sample_from_anchor = true;
    dcfg.confidence = Some(hy4::dfly::DflyConfidence { with_lc: true });
    let dfly_g = hy4::dfly::stepper(&dcfg);
    (plain_g, tapped_g, dfly_g, dcfg)
}

#[test]
fn dfly_v21_matches_target() {
    let (plain_g, tapped_g, dfly_g, dcfg) = dfly_v21_pair(1);
    let dfly_w = float_weights(&dfly_g, 23);
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let ref_toks = gen_ids(
        &mut open_loaded(plain_g, 32, &recipe, &settings, 7),
        req(&[1, 3, 5, 7, 9, 11], 10),
    );
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, 7);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    assert_eq!(drafter.block(), dcfg.draft_k as usize);
    assert_eq!(drafter.draft_k(), dcfg.draft_k as usize);
    assert!(drafter.has_conf());
    load_dfly(&mut drafter, &dfly_w);
    let adaptive = SpecLen::adaptive(
        dcfg.draft_k as usize,
        tessera_speculate::CostModel::dflash(),
    )
    .with_block_draft()
    .with_fine_levels()
    .with_conf_prior()
    .with_allow_zero();
    for sl in [SpecLen::fixed(dcfg.draft_k as usize), adaptive] {
        let mut spec = DflySpeculate::new(&mut target, &mut drafter)
            .unwrap()
            .with_spec_len(sl)
            .with_prefill_chunk(4);
        assert_eq!(collect_spec(&mut spec, 10), ref_toks);
    }
}

#[test]
fn dfly_v21_tp_matches() {
    let (plain_g, tapped_g, dfly_g, dcfg) = dfly_v21_pair(2);
    let (recipe, settings) = (paged(), host_settings());
    let (p0, p1) = ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8]);
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, 7);
    let [want0, want1] = [p0.as_slice(), p1.as_slice()].map(|p| gen_ids(&mut base, req(p, 6)));
    let k = dcfg.draft_k as usize;
    let got = with_tp_dfly(
        (tapped_g, dfly_g),
        dcfg.mask_token,
        &recipe,
        &settings,
        move |te, dr| open_batch_dfly(te, dr, k).follow().unwrap(),
        move |target, drafter| {
            let mut batch = open_batch_dfly(target, drafter, k);
            dfly_pair_evs(&mut batch, [req(&p0, 6), req(&p1, 6)]).map(|e| collect_ids(&e))
        },
    );
    assert_eq!(got, [want0, want1]);
}
