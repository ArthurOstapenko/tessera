//! Stateful MTP batch reuse parity.

use super::ranks;
use tessera_engine::comm::Sockets;
use tessera_engine::qwen4_exp::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, kept_k, ple_table, req, two_place,
};
use tessera_engine::{Engine, PleStore, Recipe, qwen35};
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter};

fn paged_recipe(paged: bool) -> Recipe {
    let mut recipe = Recipe::default();
    if paged {
        recipe.kept = Engine::paged_layout();
    }
    recipe
}

/// Prompts with their max token counts.
type Asks = Vec<(Vec<u32>, usize)>;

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

/// Runs `asks` in order. Returns kept rows per request.
fn run(b: &mut BatchMtp<'_>, asks: &[(Vec<u32>, usize)], want: &[Vec<u32>]) -> Vec<usize> {
    let mut out = Vec::new();
    for ((p, max), w) in asks.iter().zip(want) {
        let evs = super::run_all(b, vec![req(p, *max)]).remove(0);
        assert_eq!(&collect_ids(&evs), w, "{p:?}");
        out.push(kept_k(&evs).unwrap_or(0));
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
pub fn ple_mtp_reuses() {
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
    let lead = |(t, d): &mut (Engine, MtpDrafter)| {
        let mut b = batch(t, d, true);
        let got = run(&mut b, &asks, &want);
        drop(b);
        t.dismiss().unwrap();
        got
    };
    let follow = |(t, d): &mut (Engine, MtpDrafter)| batch(t, d, true).follow().unwrap();
    let open = |_, s, c| mtp_pair(&Recipe::default(), Some([s, c]));
    assert_eq!(ranks(open, lead, follow).0, full);
}

/// Short answers keep prompts. Shared pools keep tails past drafts.
pub fn short_mtp_keeps() {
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
pub fn mixed_mtp_keeps() {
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
            let got = super::run_all(&mut bt, vec![req(&a, 16), req(&b, 2)]);
            assert_eq!(super::ids_of(&got), [ia.clone(), ib.clone()]);
            // Sequential turns keep the digest order fixed.
            let k = run(&mut bt, &next, &want);
            assert_eq!(k, rows.map(|r| r * usize::from(reuse)), "paged={paged}");
            bt.digest()
        });
        assert_eq!(digests[0], digests[1], "drafts diverge, paged={paged}");
    }
}

/// `BatchMtp::new` rejects paged/dense layout mismatches between target and drafter.
pub fn paged_mismatch_err() {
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
    for (tr, mr) in [(&paged, &dense), (&dense, &paged)] {
        let (mut t, mut d) = open(tr, mr);
        let refused = BatchMtp::new(&mut t, &mut d, 2);
        assert!(matches!(refused, Err(tessera_engine::Error::Rows)));
    }
    let (mut t_ok, mut d_ok) = open(&paged, &paged);
    assert!(BatchMtp::new(&mut t_ok, &mut d_ok, 2).is_ok());
}

struct YocoSpy<'a> {
    inner: &'a mut Engine,
    early: usize,
    fills: usize,
    taps: usize,
}

impl tessera_engine_hooks::Hooks for YocoSpy<'_> {
    crate::fwd_hooks_common!(@spy);
    crate::fwd_hooks_common! { @m
        fn logits_local(&mut self, r: &[tessera_engine::Row], p: &[u32], t: bool, k: bool) -> Result<(Vec<f32>, usize, Option<tessera_engine_hooks::TapsBuf>), tessera_engine::Error>;
    }
    fn fill_local(&mut self, r: &[tessera_engine::Row]) -> Result<(), tessera_engine::Error> {
        self.fills += 1;
        tessera_engine_hooks::Hooks::fill_local(self.inner, r)
    }
    fn fill_early_local(&mut self, r: &[tessera_engine::Row]) -> Result<(), tessera_engine::Error> {
        self.early += 1;
        tessera_engine_hooks::Hooks::fill_early_local(self.inner, r)
    }
    fn step_taps_only(
        &mut self,
        r: &[tessera_engine::Row],
    ) -> Result<tessera_engine_hooks::TapsBuf, tessera_engine::Error> {
        self.taps += 1;
        tessera_engine_hooks::Hooks::step_taps_only(self.inner, r)
    }
}

/// Checks YOCO prefill skipping on DFly and MTP runners.
pub fn yoco_spec_parity() {
    use super::tp_dfly_edge::{dfly_open_pair, dfly_solo_ids};
    use super::tp_kv_grow::dfly_pair;
    use tessera_engine::testing::open_on;
    use tessera_models::{ds41, hy4, mtp};
    use tessera_speculate::{DflySpeculate, MtpSpeculate, SpecLen};
    use tessera_speculate_flash::BatchDfly;

    let (hs, rec) = (host_settings(), Recipe::default());
    // 1. DflySolo + BatchDfly on YOCO target (`hy4_small_sparse`).
    let (pg, tg, dg, dc) = dfly_pair(hy4::Config::hy4_small_sparse(), (4096, 4096), (8, 2));
    let prompt: Vec<u32> = (0..24).map(|i| (i % 13) + 1).collect();
    let mut base = open_on(pg, None, (4096, &rec, &hs), (17, false));
    assert!(base.yoco_tail() > 0);
    let want = gen_ids(&mut base, req(&prompt, 6));
    let (mut te, mut dr) = dfly_open_pair(
        (tg.clone(), dg.clone()),
        (4096, dc.mask_token, 17, 53),
        (&rec, &hs),
    );
    let mut spy = YocoSpy {
        inner: &mut te,
        early: 0,
        fills: 0,
        taps: 0,
    };
    {
        let mut sp = DflySpeculate::new(&mut spy, &mut dr)
            .unwrap()
            .with_spec_len(SpecLen::fixed(dc.draft_k as usize))
            .with_prefill_chunk(4);
        assert_eq!(dfly_solo_ids(&mut sp, &prompt, 6), want);
    }
    assert!(
        spy.early > 0 && spy.taps > 0,
        "solo dfly: e={} t={}",
        spy.early,
        spy.taps
    );

    // DflySolo with draft_off skips all chunk taps via Wants::EARLY.
    let (mut te2, mut dr2) = dfly_open_pair(
        (tg.clone(), dg.clone()),
        (4096, dc.mask_token, 17, 53),
        (&rec, &hs),
    );
    let mut spy2 = YocoSpy {
        inner: &mut te2,
        early: 0,
        fills: 0,
        taps: 0,
    };
    {
        let mut sp = DflySpeculate::new(&mut spy2, &mut dr2)
            .unwrap()
            .with_spec_len(SpecLen::fixed(dc.draft_k as usize))
            .with_knobs(|k, n| (k == "spec" && n == "draft_mode").then_some(1))
            .with_prefill_chunk(4);
        assert_eq!(dfly_solo_ids(&mut sp, &prompt, 6), want);
    }
    assert!(
        spy2.early > 0 && spy2.taps == 0,
        "dfly off: e={} t={}",
        spy2.early,
        spy2.taps
    );

    // BatchDfly skips pre-window chunks via Wants::EARLY and preserves reuse.
    let (mut bte, mut bdr) = dfly_open_pair((tg, dg), (4096, dc.mask_token, 17, 53), (&rec, &hs));
    let cap = bdr.ring_cap().unwrap();
    let long_p: Vec<u32> = (0..(cap + 64)).map(|i| ((i % 13) + 1) as u32).collect();
    let w_long = gen_ids(&mut base, req(&long_p, 4));
    let turn2 = [&long_p[..], &w_long, &[5]].concat();
    let w_t2 = gen_ids(&mut base, req(&turn2, 4));
    let mut bspy = YocoSpy {
        inner: &mut bte,
        early: 0,
        fills: 0,
        taps: 0,
    };
    {
        let mut bd = BatchDfly::new(&mut bspy, &mut bdr)
            .unwrap()
            .with_spec_len(SpecLen::fixed(dc.draft_k as usize))
            .with_prefill_chunk(32);
        assert!(bd.reuse());
        let ev1 = super::run_all(&mut bd, vec![req(&long_p, 4)]).remove(0);
        assert_eq!(collect_ids(&ev1), w_long);
        let ev2 = super::run_all(&mut bd, vec![req(&turn2, 4)]).remove(0);
        assert_eq!(collect_ids(&ev2), w_t2);
        assert!(kept_k(&ev2).is_some_and(|k| k >= long_p.len()));
    }
    assert!(bspy.early > 0, "batch dfly early={}", bspy.early);

    // 2. MtpSolo on YOCO target (`ds41_small`, yoco_tail=7).
    let mut tcfg = ds41::Config::ds41_small();
    (tcfg.stack.max_seqs, tcfg.stack.max_context) = (1, 48);
    tcfg.stack.taps = vec![3];
    let ds_g = ds41::stepper::<ds41::Moe>(&tcfg);
    let ds_w = float_weights(&ds_g, 61);
    let mut mcfg = super::mla_cfg(false, 16);
    (mcfg.stack.vocab, mcfg.stack.hidden, mcfg.stack.max_seqs) = (64, 128, 1);
    let mtp_g = mtp::stepper::<tessera_models::mla::Moe>(&mtp::config(&mcfg, false));
    let mtp_w = float_weights(&mtp_g, 67);
    let mut ds_base = Engine::open(ds_g.clone(), 48, &rec, &hs).unwrap();
    ds_base.load(&ds_w).unwrap();
    assert_eq!(ds_base.yoco_tail(), 7);
    let p_short: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % 60 + 1).collect();
    let p_long: Vec<u32> = (0..20).map(|i| (i * 5 + 1) % 60 + 1).collect();
    let want_s = gen_ids(&mut ds_base, req(&p_short, 4));
    let want_l = gen_ids(&mut ds_base, req(&p_long, 4));
    let want_1 = gen_ids(&mut ds_base, req(&p_long, 1));

    let run_mtp = |p: &[u32], max_t: usize, off: bool| -> (Vec<u32>, usize, usize) {
        let mut te = Engine::open(ds_g.clone(), 48, &rec, &hs).unwrap();
        te.load(&ds_w).unwrap();
        let mut dr = MtpDrafter::open(mtp_g.clone(), 16, &rec, &hs).unwrap();
        dr.load(&mtp_w).unwrap();
        let mut spy = YocoSpy {
            inner: &mut te,
            early: 0,
            fills: 0,
            taps: 0,
        };
        let mut evs = Vec::new();
        {
            let mut sp = MtpSpeculate::new(&mut spy, &mut dr, 2)
                .unwrap()
                .with_prefill_chunk(4);
            if off {
                sp = sp.with_knobs(|k, n| (k == "spec" && n == "draft_mode").then_some(1));
            }
            sp.generate(req(p, max_t), &mut |e| {
                evs.push(e);
                true
            })
            .unwrap();
        }
        (collect_ids(&evs), spy.early, spy.taps)
    };
    // Active MTP feeds full-prompt KV: never skips taps.
    let (got_s, e_s, t_s) = run_mtp(&p_short, 4, false);
    assert_eq!(got_s, want_s);
    assert!(e_s == 0 && t_s > 0, "active mtp: e={e_s} t={t_s}");
    // draft_off skips chunk taps via Wants::EARLY.
    let (got_off, e_off, t_off) = run_mtp(&p_long, 4, true);
    assert_eq!(got_off, want_l);
    assert!(
        e_off > 0 && t_off == 0,
        "mtp draft_off: e={e_off} t={t_off}"
    );
    // prompt_len > max_ctx (20 > 16) skips chunk taps via Wants::EARLY.
    let (got_ov, e_ov, t_ov) = run_mtp(&p_long, 4, false);
    assert_eq!(got_ov, want_l);
    assert!(e_ov > 0 && t_ov == 0, "mtp over ctx: e={e_ov} t={t_ov}");
    // max_tokens == 1 skips chunk taps via Wants::EARLY.
    let (got_1, e_1, t_1) = run_mtp(&p_long, 1, false);
    assert_eq!(got_1, want_1);
    assert!(e_1 > 0 && t_1 == 0, "mtp max_t=1: e={e_1} t={t_1}");
}

fn stateful_dual_triple(
    seqs: u64,
    df_slots: u64,
    ctx: u64,
    recipe: &Recipe,
    links: Option<[Sockets; 2]>,
) -> (Engine, Drafter, MtpDrafter) {
    use tessera_models::dflash;
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (seqs, ctx);
    let spec = super::target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, c.tied);
    let dc = dflash::Config::toy(&spec, 4, 0, df_slots, ctx);
    c.stack.taps = dc
        .tap_layers()
        .into_iter()
        .chain([mtp_tap_layer(&c)])
        .collect();
    let (tg, dg, mg) = (
        stepper::<Moe>(&c),
        dflash::stepper::<()>(&dc),
        mtp_stepper::<Moe>(&mtp_config(&c)),
    );
    let (hs, tw, dw, mw) = (
        host_settings(),
        float_weights(&tg, 43),
        float_weights(&dg, 47),
        float_weights(&mg, 53),
    );
    let df_rec = Recipe::default();
    let (mut e, mut d, mut m) = match links {
        Some([sums, ctl]) => {
            let [ts, ds] = Drafter::share_transport(Box::new(sums));
            let [ts, ms] = Drafter::share_transport(ts);
            let at = (recipe, &hs);
            (
                Engine::open_ranked(tg, ctx as usize, at, two_place(false), ts, Box::new(ctl))
                    .unwrap(),
                Drafter::open_ranked(
                    dg,
                    ctx as usize,
                    4,
                    0,
                    (&df_rec, &hs),
                    two_place(false),
                    ds,
                    None,
                )
                .unwrap(),
                MtpDrafter::open_ranked(mg, ctx as usize, at, two_place(false), ms).unwrap(),
            )
        }
        None => (
            Engine::open(tg, ctx as usize, recipe, &hs).unwrap(),
            Drafter::open(dg, ctx as usize, 4, 0, &df_rec, &hs).unwrap(),
            MtpDrafter::open(mg, ctx as usize, recipe, &hs).unwrap(),
        ),
    };
    e.load(&tw).unwrap();
    d.load(&dw).unwrap();
    m.load(&mw).unwrap();
    e.set_ple(PleStore::open(ple_table().1).unwrap());
    (e, d, m)
}

/// Guards, solo switching, exact reuse, and TP=2 on stateful dual.
pub fn stateful_dual_parity() {
    use tessera_engine::Error;
    use tessera_speculate::{CostModel, DualSelector, DualSpeculate, SpecLen};

    let sel = || {
        DualSelector::new(
            SpecLen::adaptive(3, CostModel::dual_dflash()),
            SpecLen::adaptive(2, CostModel::dual_mtp()).with_mtp_seeds(),
        )
        .with_dwell(1)
        .with_probe(1)
    };

    // 1. Sliding-ring target rejects depth > slack and accepts depth=2.
    {
        use tessera_graph::{Mask, Op};
        let mut c = Config::tiny();
        (c.stack.max_seqs, c.stack.max_context) = (1, 256);
        let spec = super::target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, c.tied);
        let dc = tessera_models::dflash::Config::toy(&spec, 4, 0, 1, 256);
        c.stack.taps = dc
            .tap_layers()
            .into_iter()
            .chain([mtp_tap_layer(&c)])
            .collect();
        let mut tg = stepper::<Moe>(&c);
        for node in &mut tg.nodes {
            if let Op::Attend(a) = &mut node.op {
                a.mask = Mask::Back(15);
            }
        }
        let dg = tessera_models::dflash::stepper::<()>(&dc);
        let mg = mtp_stepper::<Moe>(&mtp_config(&c));
        let mut ring_rec = Recipe::default();
        ring_rec.shape.set("kv:ring_chunk", 64).unwrap();
        ring_rec.shape.set("kv:ring_slack", 64).unwrap();
        let hs = host_settings();
        let mut t = Engine::open(tg, 256, &ring_rec, &hs).unwrap();
        let mut d = Drafter::open(dg, 256, 4, 0, &Recipe::default(), &hs).unwrap();
        let mut m = MtpDrafter::open(mg, 256, &Recipe::default(), &hs).unwrap();
        let slack = tessera_engine_hooks::Hooks::exact_tail_slack(&t);
        assert!((3..usize::MAX).contains(&slack), "slack={slack}");
        assert!(matches!(
            DualSpeculate::new(&mut t, &mut d, &mut m, slack + 1),
            Err(Error::Stateful)
        ));
        assert!(matches!(
            BatchMtp::new_dual(&mut t, &mut d, &mut m, slack + 1, sel()),
            Err(Error::Stateful)
        ));
        assert!(DualSpeculate::new(&mut t, &mut d, &mut m, 2).is_ok());
        assert!(BatchMtp::new_dual(&mut t, &mut d, &mut m, 2, sel()).is_ok());
    }

    // 2. Solo DualSpeculate exercises DFlash and MTP with greedy parity.
    let mut base = stateful_dual_triple(4, 4, 48, &Recipe::default(), None).0;
    assert!(base.stateful() && base.exact_tail_reusable());
    let p1 = vec![1u32, 3, 5, 2, 7];
    let w1 = gen_ids(&mut base, req(&p1, 16));
    {
        let (mut t, mut d, mut m) = stateful_dual_triple(1, 1, 48, &Recipe::default(), None);
        let force_switch = DualSelector::new(
            SpecLen::fixed(3).with_cost(CostModel {
                base_ms: 1.0,
                per_row_ms: 0.0,
                draft_round_ms: 100.0,
                draft_each_ms: 0.0,
            }),
            SpecLen::fixed(2)
                .with_cost(CostModel {
                    base_ms: 1.0,
                    per_row_ms: 0.0,
                    draft_round_ms: 0.1,
                    draft_each_ms: 0.0,
                })
                .with_mtp_seeds(),
        )
        .with_dwell(1)
        .with_margin(0.0)
        .with_probe(1);
        let mut sp = DualSpeculate::new(&mut t, &mut d, &mut m, 2)
            .unwrap()
            .with_selector(force_switch)
            .with_prefill_chunk(3);
        let (evs, stats) = super::spec_events(|e| sp.generate(req(&p1, 16), e));
        assert_eq!(collect_ids(&evs), w1, "solo dual parity");
        assert!(
            stats.dflash_steps > 0 && stats.mtp_steps > 0 && stats.switches > 0,
            "expected DFlash<->MTP switch: {stats:?}"
        );
    }

    // 4. Solo verify_solo timers + packed C=4 stateful dual parity.
    {
        let (mut t, mut d, mut m) = stateful_dual_triple(4, 4, 48, &Recipe::default(), None);
        let mut b = BatchMtp::new_dual(&mut t, &mut d, &mut m, 2, sel())
            .unwrap()
            .with_prefill_chunk(16);
        let win = tessera_speculate::SpecStats::metrics_window();
        let evs = super::run_all(&mut b, vec![req(&p1, 10)]).remove(0);
        let metrics = win.finish();
        assert_eq!(collect_ids(&evs), w1[..10], "solo dual batch parity");
        assert!(
            metrics["tessera:spec_verify_us_total"] > 0
                && metrics["tessera:spec_draft_us_total"] > 0,
            "solo dual verify/draft timers: {metrics:?}"
        );
        let ps = [
            vec![1u32, 3, 5, 2, 7],
            vec![2u32, 4, 6, 8, 1],
            vec![3u32, 1, 4, 1, 5, 9],
            vec![7u32, 6, 5, 4, 3],
        ];
        let wants: Vec<Vec<u32>> = ps.iter().map(|p| gen_ids(&mut base, req(p, 8))).collect();
        let got = super::run_all(&mut b, ps.iter().map(|p| req(p, 8)).collect());
        for (i, (evs, want)) in got.iter().zip(&wants).enumerate() {
            assert_eq!(collect_ids(evs), *want, "packed dual slot {i}");
        }
    }

    // 5. Dense & paged BatchMtp::new_dual exact reuse + TP=2 ranked reuse parity.
    let turn2 = cat(&cat(&p1, &w1[..6]), &[9]);
    let w_p1_6 = w1[..6].to_vec();
    let w_turn2 = gen_ids(&mut base, req(&turn2, 5));
    let asks = vec![(p1.clone(), 6), (turn2.clone(), 5)];
    let want = vec![w_p1_6, w_turn2];
    let full = vec![0, p1.len() + 6 - 1];
    for paged in [false, true] {
        let recipe = paged_recipe(paged);
        let [(k0, d0), (k1, d1)] = [false, true].map(|reuse| {
            let (mut t, mut d, mut m) = stateful_dual_triple(2, 2, 48, &recipe, None);
            let mut b = BatchMtp::new_dual(&mut t, &mut d, &mut m, 2, sel())
                .unwrap()
                .with_prefill_chunk(3);
            if reuse {
                assert!(b.reuse());
            }
            let k = run(&mut b, &asks, &want);
            (k, b.digest())
        });
        assert!(k0.iter().all(|&k| k == 0));
        assert_eq!(k1, full, "paged={paged}");
        assert_eq!(d0, d1, "dual reuse digests diverge paged={paged}");
    }
    let lead = |(t, d, m): &mut (Engine, Drafter, MtpDrafter)| {
        let mut b = BatchMtp::new_dual(t, d, m, 2, sel())
            .unwrap()
            .with_prefill_chunk(3);
        assert!(b.reuse());
        let got = run(&mut b, &asks, &want);
        drop(b);
        t.dismiss().unwrap();
        got
    };
    let follow = |(t, d, m): &mut (Engine, Drafter, MtpDrafter)| {
        let mut b = BatchMtp::new_dual(t, d, m, 2, sel())
            .unwrap()
            .with_prefill_chunk(3);
        assert!(b.reuse());
        b.follow().unwrap();
    };
    let open = |_, s, c| stateful_dual_triple(2, 2, 48, &Recipe::default(), Some([s, c]));
    assert_eq!(ranks(open, lead, follow).0, full);
}
