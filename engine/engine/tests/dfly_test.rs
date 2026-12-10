//! Speculative batch parity: Hy4 DFly2 and stateful MTP reuse.

use std::sync::mpsc::{Receiver, channel};

use tessera_engine::comm::Sockets;
use tessera_engine::qwen4_exp::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, kept_k, loopback_links, ple_table, req,
    two_place,
};
use tessera_engine::{
    BatchDfly, Engine, Event, Graph, PleStore, Recipe, Request, Settings, ThinkLimit, Weight,
    qwen35,
};
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_speculate::dfly_host::SlotDraft;
use tessera_speculate::{BatchMtp, DflyDrafter, DflySpeculate, Drafter, MtpDrafter, SpecLen};

fn dfly_pair_win(
    mut cfg: hy4::Config,
    max_context: u64,
    (window, slots): (u64, u64),
) -> (Graph, Graph, Graph, dfly::DflyConfig) {
    (cfg.stack.max_seqs, cfg.stack.max_context) = (slots, max_context);
    let dcfg = dfly::DflyConfig {
        layers: 1,
        vocab: cfg.stack.vocab,
        hidden: cfg.stack.hidden,
        heads: cfg.stack.heads,
        q_lora: cfg.q_latent,
        kv_lora: cfg.latent,
        nope: cfg.nope,
        rope: cfg.rope,
        v_head: cfg.stack.head_dim,
        intermediate: 48,
        hc_intermediate: cfg.stack.hidden,
        rope_theta: cfg.rope_theta_dsa,
        eps: cfg.eps,
        mask_token: (cfg.stack.vocab - 1) as u32,
        target_kv_layers: vec![1],
        draft_k: 3,
        slots,
        max_context,
        window,
        post_proj_norm: cfg.post_proj_norm,
        kfly_hid_ffn: 0,
        kfly_kv_ffn: 0,
    };
    let mut plain_cfg = cfg.clone();
    plain_cfg.stack.taps.clear();
    let plain_g = hy4::stepper::<PlainLatent>(&plain_cfg);
    cfg.stack.taps = dcfg.target_taps(cfg.stack.layers);
    (
        plain_g,
        hy4::stepper::<PlainLatent>(&cfg),
        dfly::stepper(&dcfg),
        dcfg,
    )
}

fn small_dfly_pair() -> (Graph, Graph, Graph, dfly::DflyConfig) {
    dfly_pair_win(hy4::Config::hy4_small(), 32, (2048, 1))
}

fn load_drafter(drafter: &mut DflyDrafter, weights: &[Weight]) {
    for (at, w) in weights.iter().enumerate() {
        drafter.load_weight(at as u32, w).unwrap();
    }
}

fn open_loaded(g: Graph, ctx: usize, recipe: &Recipe, settings: &Settings, w: &[Weight]) -> Engine {
    let mut e = Engine::open(g, ctx, recipe, settings).unwrap();
    e.load(w).unwrap();
    e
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
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let (target_w, dfly_w) = (float_weights(&plain_g, 7), float_weights(&dfly_g, 19));
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let ref_toks = gen_ids(
        &mut open_loaded(plain_g, 32, &recipe, &settings, &target_w),
        req(&[1, 3, 5, 7, 9, 11], 10),
    );
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, &target_w);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    assert_eq!(drafter.weight_count() as usize, dfly_w.len());
    assert!(drafter.share(0).is_none());
    load_drafter(&mut drafter, &dfly_w);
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
    load_drafter(&mut dr, &dw);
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
        dfly_pair_win(hy4::Config::hy4_small_sparse(), 4096, (8, 1));
    assert!(tessera_lower::sliding_ring(&dfly_g, 0).is_some());
    let (target_w, dfly_w) = (float_weights(&plain_g, 11), float_weights(&dfly_g, 29));
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let mut base = open_loaded(plain_g, 4096, &recipe, &settings, &target_w);
    assert!(
        base.stateful(),
        "hy4_small at ctx=4096 must use a sliding ring"
    );
    let ref_toks = gen_ids(&mut base, req(&[1, 3, 5, 7, 9, 11], steps));
    let mut target = open_loaded(tapped_g, 4096, &recipe, &settings, &target_w);
    assert!(target.stateful());
    let mut drafter = DflyDrafter::open(dfly_g, 4096, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(collect_spec(&mut spec, steps), ref_toks);
}

fn ask(tokens: &[u32], max_tokens: usize, think: Option<ThinkLimit>) -> Request {
    Request {
        think,
        ..req(tokens, max_tokens)
    }
}

fn collect_dfly_pair(batch: &mut BatchDfly<'_>, requests: [Request; 2]) -> [Vec<u32>; 2] {
    let rxs = requests.map(|request| {
        let (tx, rx) = channel();
        batch.submit(request, Box::new(move |ev| tx.send(ev).is_ok()));
        rx
    });
    while batch.step().unwrap() {}
    rxs.map(|rx| collect_ids(&rx.try_iter().collect::<Vec<_>>()))
}

fn open_batch_dfly<'a>(t: &'a mut Engine, d: &'a mut DflyDrafter, k: usize) -> BatchDfly<'a> {
    BatchDfly::new(t, d)
        .unwrap()
        .with_spec_len(SpecLen::fixed(k))
        .with_prefill_chunk(4)
}

#[test]
fn dfly_batch_matches_single() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let (target_w, dfly_w) = (float_weights(&plain_g, 7), float_weights(&dfly_g, 19));
    let (recipe, settings) = (paged_recipe(true), Settings::default());
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, &target_w);
    let (p0, p1) = ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8]);
    let [want0, want1] = [p0.as_slice(), p1.as_slice()].map(|p| gen_ids(&mut base, req(p, 8)));
    // A zero budget bans the first greedy id.
    let think = Some(ThinkLimit {
        open: tessera_engine::TokenSeq::one(want0[0]),
        close: tessera_engine::TokenSeq::one(want0[1]),
        budget: 0,
        inside: false,
    });
    let limited = gen_ids(&mut base, ask(&p0, 8, think));
    assert!(!limited.contains(&want0[0]), "{limited:?}");

    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, &target_w);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
    assert!(batch.reuse());
    assert_eq!(
        collect_dfly_pair(&mut batch, [req(&p0, 8), req(&p1, 8)]),
        [want0.clone(), want1.clone()]
    );
    assert_eq!(
        collect_dfly_pair(&mut batch, [ask(&p0, 8, think), req(&p1, 8)]),
        [limited, want1]
    );
}

/// Turns two and four reuse turns one and three.
#[test]
fn dfly_batch_reuses() {
    let (plain_g, tapped_g, dfly_g, dcfg) =
        dfly_pair_win(hy4::Config::hy4_small_sparse(), 4096, (8, 1));
    let (target_w, dfly_w) = (float_weights(&plain_g, 11), float_weights(&dfly_g, 29));
    let (recipe, settings) = (Recipe::default(), Settings::default());
    let mut base = open_loaded(plain_g, 4096, &recipe, &settings, &target_w);
    let first = [1, 3, 5, 7, 9, 11];
    let (mut asks, mut want) = turns(&mut base, &first, 12);
    let cut = want[0][..5].to_vec();
    let next = (cat(&cat(&first, &cut), &[9]), 4);
    want.extend([cut, gen_ids(&mut base, req(&next.0, 4))]);
    asks.extend([(first.to_vec(), 12), next]);
    let mut target = open_loaded(tapped_g, 4096, &recipe, &settings, &target_w);
    let mut drafter = DflyDrafter::open(dfly_g, 4096, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    assert!(tessera_speculate::dfly_ring_slack(&drafter) < usize::MAX);
    let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
    assert!(batch.reuse());
    let mut kept_rows = Vec::new();
    for (n, ((p, max), w)) in asks.iter().zip(&want).enumerate() {
        let (tx, rx) = channel();
        let stop = want[0][5..6].repeat(usize::from(n == 2));
        let ask = Request {
            stop,
            ..req(p, *max)
        };
        batch.submit(ask, Box::new(move |e| tx.send(e).is_ok()));
        while batch.step().unwrap() {}
        let evs: Vec<_> = rx.try_iter().collect();
        assert_eq!(&collect_ids(&evs), w);
        kept_rows.push(kept(&evs));
        if n == 2 {
            // Turn three stops mid-block after an accepted draft.
            let last = &evs[evs.len() - 2];
            assert!(matches!(last, Event::Spec { accepted: 1.., .. }), "{evs:?}");
        }
    }
    // Turn one leaves its last token unwritten.
    assert_eq!(kept_rows, [0, 6 + 12 - 1, 4, 6 + 5]);
}

#[test]
fn dfly_batch_tp_matches() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let (target_w, recipe, settings) = (
        float_weights(&plain_g, 7),
        paged_recipe(true),
        host_settings(),
    );
    let (p0, p1) = ([1, 3, 5, 7, 9, 11], [2, 4, 6, 8]);
    let mut base = open_loaded(plain_g, 32, &Recipe::default(), &settings, &target_w);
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
            collect_dfly_pair(&mut batch, [req(&p0, 6), req(&p1, 6)])
        },
    );
    assert_eq!(got, [want0, want1]);
}

/// A follower whose kept pool picks another slot fails.
#[test]
fn dfly_follower_slot_err() {
    let (_, tapped_g, dfly_g, dcfg) = dfly_pair_win(hy4::Config::hy4_small(), 32, (2048, 2));
    let (recipe, settings) = (paged_recipe(true), Settings::default());
    let w = float_weights(&tapped_g, 7);
    let mut target = open_loaded(tapped_g, 32, &recipe, &settings, &w);
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    let mut batch = open_batch_dfly(&mut target, &mut drafter, dcfg.draft_k as usize);
    batch.submit(req(&[1, 3, 5], 4), Box::new(|_| true));
    // Rank 0 holds one slot. The follower picks the other.
    let admitted = SlotDraft::admit_local(&mut batch, false);
    let res = SlotDraft::admit(&mut batch, admitted, true);
    assert!(
        matches!(res, Err(tessera_engine::Error::RowPlace)),
        "{res:?}"
    );
    // A dense drafter with a paged target refuses reuse.
    let dense_g = dfly_pair_win(hy4::Config::hy4_small(), 32, (2048, 2)).2;
    let dense = DflyDrafter::open(dense_g, 32, dcfg.mask_token, &Recipe::default(), &settings);
    let mut dense = dense.unwrap();
    assert!(!open_batch_dfly(&mut target, &mut dense, dcfg.draft_k as usize).reuse());
}

fn paged_recipe(paged: bool) -> Recipe {
    let mut recipe = Recipe::default();
    if paged {
        recipe.kept = Engine::paged_layout();
    }
    recipe
}

/// Prompts with their max token counts.
type Asks = Vec<(Vec<u32>, usize)>;

fn kept(ev: &[Event]) -> usize {
    kept_k(ev).unwrap_or(0)
}

fn cat(a: &[u32], b: &[u32]) -> Vec<u32> {
    [a, b].concat()
}

/// A tiny PLE target and MTP drafter, ranked over `links`.
fn mtp_pair(recipe: &Recipe, links: Option<[Sockets; 2]>) -> (Engine, MtpDrafter) {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (3, 48);
    c.stack.taps = vec![mtp_tap_layer(&c)];
    let (g, mg) = (stepper::<Moe>(&c), mtp_stepper::<Moe>(&mtp_config(&c)));
    let (hs, ts, ms) = (host_settings(), float_weights(&g, 5), float_weights(&mg, 7));
    let (mut e, mut d) = match links {
        Some([sums, ctl]) => {
            let [t, m] = Drafter::share_transport(Box::new(sums));
            let at = (recipe, &hs);
            (
                Engine::open_ranked(g, 48, at, two_place(false), t, Box::new(ctl)).unwrap(),
                MtpDrafter::open_ranked(mg, 48, at, two_place(false), m).unwrap(),
            )
        }
        None => (
            Engine::open(g, 48, recipe, &hs).unwrap(),
            MtpDrafter::open(mg, 48, recipe, &hs).unwrap(),
        ),
    };
    e.load(&ts).unwrap();
    d.load(&ms).unwrap();
    e.set_ple(PleStore::open(ple_table().1).unwrap());
    (e, d)
}

fn batch<'a>(t: &'a mut Engine, d: &'a mut MtpDrafter, reuse: bool) -> BatchMtp<'a> {
    let mut b = BatchMtp::new(t, d, 3).unwrap().with_prefill_chunk(6);
    reuse.then(|| assert!(b.reuse()));
    b.with_knobs(|k, n| (k == "spec" && n == "depth_probe").then_some(0))
}

fn submit(b: &mut BatchMtp<'_>, p: &[u32], max: usize) -> Receiver<Event> {
    let (tx, rx) = channel();
    b.submit(req(p, max), Box::new(move |e| tx.send(e).is_ok()));
    rx
}

/// Runs `asks` in order. Returns kept rows per request.
fn run(b: &mut BatchMtp<'_>, asks: &[(Vec<u32>, usize)], want: &[Vec<u32>]) -> Vec<usize> {
    let mut out = Vec::new();
    for ((p, max), w) in asks.iter().zip(want) {
        let rx = submit(b, p, *max);
        while b.step().unwrap() {}
        let evs: Vec<_> = rx.try_iter().collect();
        assert_eq!(&collect_ids(&evs), w, "{p:?}");
        out.push(kept(&evs));
    }
    out
}

/// Answers each ask alone on a plain target.
fn answers(base: &mut Engine, asks: &[(Vec<u32>, usize)]) -> Vec<Vec<u32>> {
    asks.iter()
        .map(|(p, m)| gen_ids(base, req(p, *m)))
        .collect()
}

/// Turn two continues turn one. Returns asks and answers.
fn turns(base: &mut Engine, first: &[u32], max: usize) -> (Asks, Vec<Vec<u32>>) {
    let ids = gen_ids(base, req(first, max));
    let asks = vec![(first.to_vec(), max), (cat(&cat(first, &ids), &[9]), 4)];
    let want = answers(base, &asks);
    (asks, want)
}

/// Runs `asks` with and without reuse. Returns reuse kept rows.
fn both(recipe: &Recipe, asks: &[(Vec<u32>, usize)], want: &[Vec<u32>]) -> Vec<usize> {
    let [(k0, d0), (k1, d1)] = [false, true].map(|reuse| {
        let (mut t, mut d) = mtp_pair(recipe, None);
        let mut b = batch(&mut t, &mut d, reuse);
        let k = run(&mut b, asks, want);
        (k, b.digest())
    });
    assert!(k0.iter().all(|&k| k == 0), "{k0:?}");
    assert_eq!(d0, d1, "drafts diverge {asks:?}");
    k1
}

/// PLE `BatchMtp` reuse matches fresh tokens and drafts, ranked too.
#[test]
fn ple_mtp_reuses() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    assert!(base.stateful() && base.exact_tail_reusable());
    let first = vec![1u32, 3, 5, 2, 7];
    let ids = gen_ids(&mut base, req(&first, 4));
    let doc: Vec<u32> = (0..13).map(|i| (i % 7) + 1).collect();
    let asks: Vec<_> = [
        first.clone(),
        cat(&cat(&first, &ids), &[9]),
        vec![1, 3, 11, 2, 7],
        cat(&doc, &[4, 5]),
        cat(&doc, &[6, 7]),
        cat(&doc[..7], &[9, 8, 7]),
        cat(&doc[..6], &[9, 8, 7]),
    ]
    .into_iter()
    .map(|p| (p, 4))
    .collect();
    let want = answers(&mut base, &asks);
    let full = vec![0, first.len() + ids.len() - 1, 0, 0, 12, 6, 0];
    for paged in [false, true] {
        let recipe = paged_recipe(paged);
        assert_eq!(both(&recipe, &asks, &want), full, "paged={paged}");
    }
    // Followers adopt the same rows. Rank hashes cover drafts.
    let [[s0, s1], [c0, c1]] = loopback_links();
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = mtp_pair(&Recipe::default(), Some([s1, c1]));
        batch(&mut te, &mut dr, true).follow().unwrap();
    });
    let (mut target, mut drafter) = mtp_pair(&Recipe::default(), Some([s0, c0]));
    let mut b = batch(&mut target, &mut drafter, true);
    assert_eq!(run(&mut b, &asks, &want), full);
    drop(b);
    target.dismiss().unwrap();
    follower.join().unwrap();
}

/// Short answers keep prompts. Shared pools keep tails past drafts.
#[test]
fn short_mtp_keeps() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    let mut shared = Recipe::default();
    shared.share_kept(32);
    let cases: [(Recipe, &[usize]); 3] = [
        (paged_recipe(false), &[1, 2, 3]),
        (paged_recipe(true), &[1, 2, 3]),
        (shared, &[1, 3, 4, 5]),
    ];
    for (recipe, maxes) in &cases {
        for &max in *maxes {
            let (asks, want) = turns(&mut base, &[1, 3, 5, 2, 7], max);
            let k = both(recipe, &asks, &want);
            assert_eq!(k, [0, 5 + max - 1], "{:?} max={max}", recipe.kept);
        }
    }
}

/// One lane ends while the other drafts. Both keep rows.
#[test]
fn mixed_mtp_keeps() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    // Lane b ends during verify while lane a drafts.
    let (a, b) = (vec![1u32], vec![4u32]);
    let (ia, ib) = (
        gen_ids(&mut base, req(&a, 16)),
        gen_ids(&mut base, req(&b, 2)),
    );
    let next: Vec<_> = [cat(&cat(&a, &ia), &[9]), cat(&cat(&b, &ib), &[9])]
        .into_iter()
        .map(|p| (p, 4))
        .collect();
    let want = answers(&mut base, &next);
    let rows = [a.len() + ia.len() - 1, b.len() + ib.len() - 1];
    for paged in [false, true] {
        let recipe = paged_recipe(paged);
        let digests = [false, true].map(|reuse| {
            let (mut t, mut d) = mtp_pair(&recipe, None);
            let mut bt = batch(&mut t, &mut d, reuse);
            let (ra, rb) = (submit(&mut bt, &a, 16), submit(&mut bt, &b, 2));
            while bt.step().unwrap() {}
            assert_eq!(collect_ids(&ra.try_iter().collect::<Vec<_>>()), ia);
            assert_eq!(collect_ids(&rb.try_iter().collect::<Vec<_>>()), ib);
            // Sequential turns keep the digest order fixed.
            let k = run(&mut bt, &next, &want);
            assert_eq!(k, rows.map(|r| r * usize::from(reuse)), "paged={paged}");
            bt.digest()
        });
        assert_eq!(digests[0], digests[1], "drafts diverge, paged={paged}");
    }
}

/// `BatchMtp::new` rejects paged/dense layout mismatches between target and drafter.
#[test]
fn paged_mismatch_err() {
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (2, 48);
    c.stack.taps = vec![qwen35::mtp_tap_layer(&c)];
    let (tg, mg) = (
        qwen35::stepper(&c),
        qwen35::mtp_stepper(&qwen35::mtp_config(&c)),
    );
    let (tw, mw) = (float_weights(&tg, 89), float_weights(&mg, 97));
    let (hs, dense) = (host_settings(), Recipe::default());
    let mut paged = Recipe::default();
    paged.share_kept(32);
    let open = |tr: &Recipe, mr: &Recipe| {
        let mut t = Engine::open(tg.clone(), 48, tr, &hs).unwrap();
        t.load(&tw).unwrap();
        let mut d = MtpDrafter::open(mg.clone(), 48, mr, &hs).unwrap();
        d.load(&mw).unwrap();
        (t, d)
    };
    let (mut tp, mut dd) = open(&paged, &dense);
    assert!(matches!(
        BatchMtp::new(&mut tp, &mut dd, 2),
        Err(tessera_engine::Error::Rows)
    ));
    let (mut td, mut dp) = open(&dense, &paged);
    assert!(matches!(
        BatchMtp::new(&mut td, &mut dp, 2),
        Err(tessera_engine::Error::Rows)
    ));
    let (mut t_ok, mut d_ok) = open(&paged, &paged);
    assert!(BatchMtp::new(&mut t_ok, &mut d_ok, 2).is_ok());
}
