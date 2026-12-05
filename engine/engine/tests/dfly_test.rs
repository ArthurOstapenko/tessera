//! Speculative batch parity: Hy4 DFly2 and stateful MTP reuse.

use std::sync::mpsc::{Receiver, channel};

use tessera_engine::comm::Sockets;
use tessera_engine::qwen4_exp::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, loopback_links, open_target, ple_table,
    req, two_place,
};
use tessera_engine::{
    BatchDfly, Engine, Event, Graph, PleStore, Recipe, Request, Settings, ThinkLimit, Weight,
    qwen35,
};
use tessera_interp::Tensor;
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_speculate::{BatchMtp, DflyDrafter, DflySpeculate, Drafter, MtpDrafter, SpecLen};
use tessera_testkit::{Noise, weights};

fn synth_weights(g: &Graph, mut s: u64) -> Vec<Weight> {
    g.weights
        .iter()
        .map(|w| {
            let shape: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                    .collect();
            let data = (0..shape.iter().product::<usize>())
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((s >> 40) as f32 / (1u32 << 24) as f32) - 0.5) * 0.2
                })
                .collect();
            Weight::Floats(Tensor::f32(shape, data))
        })
        .collect()
}

fn dfly_pair(cfg: hy4::Config, max_context: u64) -> (Graph, Graph, Graph, dfly::DflyConfig) {
    dfly_pair_win(cfg, max_context, 2048)
}

fn dfly_pair_win(
    mut cfg: hy4::Config,
    max_context: u64,
    window: u64,
) -> (Graph, Graph, Graph, dfly::DflyConfig) {
    cfg.stack.max_seqs = 1;
    cfg.stack.max_context = max_context;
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
        slots: 1,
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
    let tapped_g = hy4::stepper::<PlainLatent>(&cfg);
    let dfly_g = dfly::stepper(&dcfg);
    (plain_g, tapped_g, dfly_g, dcfg)
}

fn small_dfly_pair() -> (Graph, Graph, Graph, dfly::DflyConfig) {
    dfly_pair(hy4::Config::hy4_small(), 32)
}

fn load_drafter(drafter: &mut DflyDrafter, weights: &[Weight]) {
    for (at, w) in weights.iter().enumerate() {
        drafter.load_weight(at as u32, w).unwrap();
    }
}

fn sample_req(max_tokens: usize) -> Request {
    Request {
        tokens: vec![1, 3, 5, 7, 9, 11],
        max_tokens,
        ..Request::default()
    }
}

fn collect_base(
    plain_g: Graph,
    target_w: &[Weight],
    settings: &Settings,
    max_tokens: usize,
) -> Vec<u32> {
    let mut base = Engine::open(plain_g, 32, &Recipe::default(), settings).unwrap();
    base.load(target_w).unwrap();
    let mut out = Vec::new();
    base.generate(sample_req(max_tokens), &mut |ev| {
        if let Event::Token(t) = ev {
            out.push(t);
        }
    })
    .unwrap();
    out
}

fn collect_spec(spec: &mut DflySpeculate<'_>, max_tokens: usize) -> Vec<u32> {
    let mut out = Vec::new();
    spec.generate(sample_req(max_tokens), &mut |ev| {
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
    let target_w = synth_weights(&plain_g, 7);
    let dfly_w = synth_weights(&dfly_g, 19);
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let ref_toks = collect_base(plain_g, &target_w, &settings, 10);
    let mut target = Engine::open(tapped_g, 32, &recipe, &settings).unwrap();
    target.load(&target_w).unwrap();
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

fn with_tp_dfly<R>(
    tapped_g: tessera_graph::Graph,
    dfly_g: tessera_graph::Graph,
    mask: u32,
    recipe: &Recipe,
    settings: &Settings,
    follow_fn: impl FnOnce(&mut Engine, &mut DflyDrafter) + Send + 'static,
    lead_fn: impl FnOnce(&mut Engine, &mut DflyDrafter) -> R,
) -> R {
    let [[ts0, ts1], [tc0, tc1]] = loopback_links();
    let [[ds0, ds1], _] = loopback_links();
    let (tg_f, dg_f, s_f, r_f) = (
        tapped_g.clone(),
        dfly_g.clone(),
        settings.clone(),
        recipe.clone(),
    );
    let follower = std::thread::spawn(move || {
        let mut te = Engine::open_ranked(
            tg_f.clone(),
            32,
            (&r_f, &s_f),
            two_place(false),
            ts1,
            Box::new(tc1),
        )
        .unwrap();
        te.load(&synth_weights(&tg_f, 7)).unwrap();
        let mut dr =
            DflyDrafter::open_ranked(dg_f.clone(), 32, mask, (&r_f, &s_f), two_place(false), ds1)
                .unwrap();
        load_drafter(&mut dr, &synth_weights(&dg_f, 19));
        follow_fn(&mut te, &mut dr);
    });
    let mut target = Engine::open_ranked(
        tapped_g.clone(),
        32,
        (recipe, settings),
        two_place(false),
        ts0,
        Box::new(tc0),
    )
    .unwrap();
    target.load(&synth_weights(&tapped_g, 7)).unwrap();
    let mut drafter = DflyDrafter::open_ranked(
        dfly_g.clone(),
        32,
        mask,
        (recipe, settings),
        two_place(false),
        ds0,
    )
    .unwrap();
    assert!((0..drafter.weight_count()).any(|at| drafter.share(at).is_some()));
    load_drafter(&mut drafter, &synth_weights(&dfly_g, 19));
    let res = lead_fn(&mut target, &mut drafter);
    target.dismiss().unwrap();
    follower.join().unwrap();
    res
}

#[test]
fn dfly_tp_matches_target() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let target_w = synth_weights(&plain_g, 7);
    let (settings, recipe) = (host_settings(), Recipe::default());
    let ref_toks = collect_base(plain_g, &target_w, &settings, 6);
    let spec_toks = with_tp_dfly(
        tapped_g,
        dfly_g,
        dcfg.mask_token,
        &recipe,
        &settings,
        |te, dr| {
            DflySpeculate::new(te, dr).unwrap().follow().unwrap();
        },
        |target, drafter| {
            let mut spec = DflySpeculate::new(target, drafter).unwrap();
            collect_spec(&mut spec, 6)
        },
    );
    assert_eq!(spec_toks, ref_toks);
}
fn check_dfly_ring_parity(cfg: hy4::Config, window: u64, steps: usize) {
    let (plain_g, tapped_g, dfly_g, dcfg) = dfly_pair_win(cfg, 4096, window);
    if window < 1024 {
        assert!(tessera_lower::sliding_ring(&dfly_g, 0).is_some());
    }
    let target_w = synth_weights(&plain_g, 11);
    let dfly_w = synth_weights(&dfly_g, 29);
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let mut base = Engine::open(plain_g, 4096, &recipe, &settings).unwrap();
    base.load(&target_w).unwrap();
    assert!(
        base.stateful(),
        "hy4_small at ctx=4096 must use a sliding ring"
    );
    let mut ref_toks = Vec::new();
    base.generate(sample_req(steps), &mut |ev| {
        if let Event::Token(t) = ev {
            ref_toks.push(t);
        }
    })
    .unwrap();
    let mut target = Engine::open(tapped_g, 4096, &recipe, &settings).unwrap();
    target.load(&target_w).unwrap();
    assert!(target.stateful());
    let mut drafter = DflyDrafter::open(dfly_g, 4096, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(collect_spec(&mut spec, steps), ref_toks);
}

#[test]
fn dfly_sliding_ring_parity() {
    check_dfly_ring_parity(hy4::Config::hy4_small(), 2048, 12);
}

#[test]
fn dfly_sparse_ring_parity() {
    check_dfly_ring_parity(hy4::Config::hy4_small_sparse(), 2048, 20);
}

#[test]
fn dfly_self_ring_parity() {
    check_dfly_ring_parity(hy4::Config::hy4_small_sparse(), 8, 20);
}

fn ask(tokens: &[u32], max_tokens: usize, think: Option<ThinkLimit>) -> Request {
    Request {
        tokens: tokens.to_vec(),
        max_tokens,
        think,
        ..Request::default()
    }
}

fn gen_tokens(engine: &mut Engine, request: Request) -> Vec<u32> {
    let mut out = Vec::new();
    engine
        .generate(request, &mut |ev| {
            if let Event::Token(t) = ev {
                out.push(t);
            }
        })
        .unwrap();
    out
}

fn collect_dfly_pair(
    batch: &mut tessera_engine::BatchDfly<'_>,
    requests: [Request; 2],
) -> [Vec<u32>; 2] {
    let (tx0, rx0) = std::sync::mpsc::channel();
    let (tx1, rx1) = std::sync::mpsc::channel();
    for (request, tx) in requests.into_iter().zip([tx0, tx1]) {
        batch.submit(
            request,
            Box::new(move |ev| {
                let _ = tx.send(ev);
                true
            }),
        );
    }
    while batch.step().unwrap() {}
    [rx0, rx1].map(|rx| {
        rx.into_iter()
            .filter_map(|e| match e {
                Event::Token(t) => Some(t),
                _ => None,
            })
            .collect()
    })
}

#[test]
fn dfly_batch_matches_single() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let (target_w, dfly_w) = (synth_weights(&plain_g, 7), synth_weights(&dfly_g, 19));
    let recipe = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let settings = Settings::default();

    let mut base = Engine::open(plain_g, 32, &Recipe::default(), &settings).unwrap();
    base.load(&target_w).unwrap();
    let (p0, p1) = (vec![1, 3, 5, 7, 9, 11], vec![2, 4, 6, 8]);
    let [want0, want1] = [&p0, &p1].map(|p| gen_tokens(&mut base, ask(p, 8, None)));
    // A zero budget bans the first greedy id.
    let think = Some(ThinkLimit {
        open: want0[0],
        close: want0[1],
        budget: 0,
        inside: false,
    });
    let limited = gen_tokens(&mut base, ask(&p0, 8, think));
    assert!(!limited.contains(&want0[0]), "{limited:?}");

    let mut target = Engine::open(tapped_g, 32, &recipe, &settings).unwrap();
    target.load(&target_w).unwrap();
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    let mut batch = BatchDfly::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    let got = collect_dfly_pair(&mut batch, [ask(&p0, 8, None), ask(&p1, 8, None)]);
    assert_eq!(got, [want0.clone(), want1.clone()]);
    let got = collect_dfly_pair(&mut batch, [ask(&p0, 8, think), ask(&p1, 8, None)]);
    assert_eq!(got, [limited, want1]);
}

#[test]
fn dfly_batch_tp_matches() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let target_w = synth_weights(&plain_g, 7);
    let recipe = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let settings = host_settings();
    let (p0, p1) = (vec![1, 3, 5, 7, 9, 11], vec![2, 4, 6, 8]);
    let mut base = Engine::open(plain_g, 32, &Recipe::default(), &settings).unwrap();
    base.load(&target_w).unwrap();
    let [want0, want1] = [&p0, &p1].map(|p| gen_tokens(&mut base, ask(p, 6, None)));
    let k = dcfg.draft_k as usize;
    let [got0, got1] = with_tp_dfly(
        tapped_g,
        dfly_g,
        dcfg.mask_token,
        &recipe,
        &settings,
        move |te, dr| {
            BatchDfly::new(te, dr)
                .unwrap()
                .with_spec_len(SpecLen::fixed(k))
                .with_prefill_chunk(4)
                .follow()
                .unwrap();
        },
        move |target, drafter| {
            let mut batch = BatchDfly::new(target, drafter)
                .unwrap()
                .with_spec_len(SpecLen::fixed(k))
                .with_prefill_chunk(4);
            collect_dfly_pair(&mut batch, [ask(&p0, 6, None), ask(&p1, 6, None)])
        },
    );
    assert_eq!(got0, want0);
    assert_eq!(got1, want1);
}

/// Prompts with their max token counts.
type Asks = Vec<(Vec<u32>, usize)>;

fn kept(ev: &[Event]) -> usize {
    ev.iter()
        .find_map(|e| match *e {
            Event::Kept(k) => Some(k),
            _ => None,
        })
        .unwrap_or(0)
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
    reuse.then(|| b.reuse());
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
        let mut recipe = Recipe::default();
        if paged {
            recipe.kept = &tessera_lower::kept::PAGED16;
        }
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

/// One and two token answers still keep the prompt.
#[test]
fn short_mtp_keeps() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    for paged in [false, true] {
        let mut recipe = Recipe::default();
        if paged {
            recipe.kept = &tessera_lower::kept::PAGED16;
        }
        for max in [1, 2, 3] {
            let (asks, want) = turns(&mut base, &[1, 3, 5, 2, 7], max);
            let k = both(&recipe, &asks, &want);
            assert_eq!(k, [0, 5 + max - 1], "paged={paged} max={max}");
        }
    }
}

/// Shared paged pools keep tails with drafter lookahead.
#[test]
fn shared_mtp_keeps() {
    let mut base = mtp_pair(&Recipe::default(), None).0;
    let mut recipe = Recipe::default();
    recipe.share_kept(32);
    for max in [1, 3, 4, 5] {
        let (asks, want) = turns(&mut base, &[1, 3, 5, 2, 7], max);
        assert_eq!(both(&recipe, &asks, &want), [0, 5 + max - 1], "max={max}");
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
        let mut recipe = Recipe::default();
        if paged {
            recipe.kept = &tessera_lower::kept::PAGED16;
        }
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

/// Stateful Qwen3.5 `BatchMtp` reuses tails and snapshots exactly.
#[test]
fn stateful_mtp_reuse() {
    let mut c = qwen35::small();
    c.stack.max_seqs = 3;
    c.stack.max_context = 48;
    c.stack.taps = vec![qwen35::mtp_tap_layer(&c)];
    let g = qwen35::stepper(&c);
    let mg = qwen35::mtp_stepper(&qwen35::mtp_config(&c));
    let hs = host_settings();
    let (ts, ms) = (float_weights(&g, 211), float_weights(&mg, 223));
    let mut base = open_target(&g, &weights(&g, &mut Noise(211)), 48, &hs);
    let first = vec![1u32, 3, 5, 2, 7];
    let ids = gen_ids(&mut base, req(&first, 4));
    let doc: Vec<u32> = (0..13).map(|i| (i % 7) + 1).collect();
    // Snapshot p adopts only when token p matches.
    let asks: Vec<_> = [
        first.clone(),
        cat(&cat(&first, &ids), &[9]),
        vec![1, 3, 11, 2, 7],
        cat(&doc, &[4, 5]),
        cat(&doc, &[6, 7]),
        cat(&doc, &[8, 2]),
        cat(&doc[..7], &[9, 8, 7]),
        cat(&doc[..6], &[9, 8, 7]),
    ]
    .into_iter()
    .map(|p| (p, 4))
    .collect();
    let want = answers(&mut base, &asks);
    let full = [0, first.len() + ids.len() - 1, 0, 0, 12, 12, 6, 0];
    for paged in [false, true] {
        let mut recipe = Recipe::default();
        if paged {
            recipe.kept = &tessera_lower::kept::PAGED16;
        }
        let digests = [false, true].map(|reuse| {
            let mut target = Engine::open(g.clone(), 48, &recipe, &hs).unwrap();
            target.load(&ts).unwrap();
            assert!(target.stateful() && target.exact_tail_reusable());
            let mut drafter = MtpDrafter::open(mg.clone(), 48, &recipe, &hs).unwrap();
            drafter.load(&ms).unwrap();
            let mut b = BatchMtp::new(&mut target, &mut drafter, 2)
                .unwrap()
                .with_prefill_chunk(6);
            reuse.then(|| b.reuse());
            let k = run(&mut b, &asks, &want);
            assert_eq!(k, full.map(|k| k * usize::from(reuse)), "paged={paged}");
            b.digest()
        });
        assert_eq!(digests[0], digests[1], "drafts diverge, paged={paged}");
    }
}
