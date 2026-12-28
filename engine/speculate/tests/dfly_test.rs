//! Hy4 DFly2 speculative decoding and batch parity tests.

mod common;

use common::tp_dfly_edge::{dfly_batch, dfly_open_pair, dfly_solo_ids, dfly_v21_pair};
use common::tp_kv_grow::{dfly_pair, load_dfly, paged_recipe};
use common::{
    collect_ids, float_weights, gen_ids, host_settings, loopback_links, open_on, req, run_all,
    two_place,
};
use tessera_engine::comm::Sockets;
use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings, ThinkLimit};
use tessera_models::hy4;
use tessera_speculate::{BatchDfly, DflyDrafter, DflySpeculate, SpecLen};

fn open_loaded(g: Graph, ctx: usize, r: &Recipe, s: &Settings, seed: u64) -> Engine {
    open_on(g, None, (ctx, r, s), (seed, false))
}

#[test]
fn dfly_matches_target() {
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair(hy4::Config::hy4_small(), (32, 32), (2048, 1));
    let (settings, recipe, p) = (Settings::default(), Recipe::default(), [1, 3, 5, 7, 9, 11]);
    let ref_toks = gen_ids(
        &mut open_loaded(plain_g, 32, &recipe, &settings, 7),
        req(&p, 10),
    );
    let (mut target, mut drafter) = dfly_open_pair(
        (tapped_g, dfly_g.clone()),
        (32, dcfg.mask_token, 7, 19),
        (&recipe, &settings),
    );
    assert_eq!(
        drafter.weight_count() as usize,
        float_weights(&dfly_g, 19).len()
    );
    assert!(drafter.share(0).is_none());
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(dfly_solo_ids(&mut spec, &p, 10), ref_toks);
}

fn open_ranked_dfly(
    (tg, dg): (Graph, Graph),
    mask: u32,
    cfg: (&Recipe, &Settings),
    [ts, tc, ds]: [Sockets; 3],
) -> (Engine, DflyDrafter) {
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
    let ([[ts0, ts1], [tc0, tc1]], [[ds0, ds1], _]) = (loopback_links(), loopback_links());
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
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair(hy4::Config::hy4_small_sparse(), (4096, 4096), (8, 1));
    assert!(tessera_lower::sliding_ring(&dfly_g, 0).is_some());
    let (settings, recipe, p) = (Settings::default(), Recipe::default(), [1, 3, 5, 7, 9, 11]);
    let mut base = open_loaded(plain_g, 4096, &recipe, &settings, 11);
    assert!(
        base.stateful(),
        "hy4_small at ctx=4096 must use a sliding ring"
    );
    let ref_toks = gen_ids(&mut base, req(&p, 20));
    let (mut target, mut drafter) = dfly_open_pair(
        (tapped_g, dfly_g),
        (4096, dcfg.mask_token, 11, 29),
        (&recipe, &settings),
    );
    assert!(target.stateful());
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(dfly_solo_ids(&mut spec, &p, 20), ref_toks);
}

fn dfly_pair_evs(b: &mut BatchDfly<'_>, reqs: [Request; 2]) -> [Vec<Event>; 2] {
    run_all(b, reqs.into()).try_into().unwrap()
}

#[test]
fn dfly_batch_matches_single() {
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair(hy4::Config::hy4_small(), (32, 32), (2048, 2));
    let (recipe, settings) = (paged_recipe(), Settings::default());
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, 7);
    let (p0, p1, p2) = ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8], [7]);
    let [want0, want1] = [p0.as_slice(), p1.as_slice()].map(|p| gen_ids(&mut base, req(p, 8)));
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
    let (mut target, mut drafter) = dfly_open_pair(
        (tapped_g, dfly_g),
        (32, dcfg.mask_token, 7, 19),
        (&recipe, &settings),
    );
    let mut batch = dfly_batch(&mut target, &mut drafter, dcfg.draft_k as usize);
    assert!(batch.reuse());
    assert_eq!(
        dfly_pair_evs(&mut batch, [req(&p0, 8), req(&p1, 8)]).map(|e| collect_ids(&e)),
        [want0.clone(), want1.clone()]
    );
    assert_eq!(
        dfly_pair_evs(&mut batch, [ask(), req(&p1, 8)]).map(|e| collect_ids(&e)),
        [limited, want1.clone()]
    );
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
    assert_eq!(
        (first_ev(&se), first_ev(&ge), first_ev(&me), first_ev(&pe).1),
        (bs0, bg1, bs2, 0)
    );
    assert_eq!(
        (&collect_ids(&ge)[..], &collect_ids(&pe)[..]),
        (&want1[..4], &want1[..4])
    );
}

fn check_tp_pair((plain_g, tapped_g, dfly_g, dcfg): (Graph, Graph, Graph, hy4::dfly::DflyConfig)) {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let (p0, p1) = ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8]);
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, 7);
    let [want0, want1] = [p0.as_slice(), p1.as_slice()].map(|p| gen_ids(&mut base, req(p, 6)));
    let k = dcfg.draft_k as usize;
    let got = with_tp_dfly(
        (tapped_g, dfly_g),
        dcfg.mask_token,
        &recipe,
        &settings,
        move |te, dr| dfly_batch(te, dr, k).follow().unwrap(),
        move |t, d| {
            dfly_pair_evs(&mut dfly_batch(t, d, k), [req(&p0, 6), req(&p1, 6)])
                .map(|e| collect_ids(&e))
        },
    );
    assert_eq!(got, [want0, want1]);
}

#[test]
fn dfly_batch_tp_matches() {
    check_tp_pair(dfly_pair(hy4::Config::hy4_small(), (32, 32), (2048, 1)));
}

#[test]
fn dfly_v21_tp_matches() {
    check_tp_pair(dfly_v21_pair(2));
}

fn first_ev(evs: &[Event]) -> (u32, usize, Option<tessera_engine_hooks::TokenLogprob>) {
    let lps: Vec<_> = evs
        .iter()
        .filter_map(|e| match e {
            Event::Logprob(l) => Some(l.clone()),
            _ => None,
        })
        .collect();
    (collect_ids(evs)[0], lps.len(), lps.into_iter().next())
}

macro_rules! dfly_cases {
    ($($name:ident),* $(,)?) => { $(#[test] fn $name() { common::tp_dfly_edge::$name(); })* };
}
dfly_cases!(
    dfly_batch_reuses,
    dfly_follower_slot_err,
    dfly_prompt_lp,
    dfly_v21_matches_target,
    dfly_live_knobs,
    dfly_window_skip,
);
