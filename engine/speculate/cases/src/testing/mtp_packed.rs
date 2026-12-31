//! Paged KV and multi-rank packed prefill tests for `BatchMtp`.

use super::{
    asks, greedy_answers, ids_of, mla_cfg, open_mtp_on, open_mtp_pair, ranks, run_all, sink,
    tight_paged,
};
use std::collections::BTreeSet;
use std::sync::mpsc::Receiver;
use tessera_engine::comm::Sockets;
use tessera_engine::testing::{
    collect_ids, gen_events, host_settings, kept_k, open_engine, open_target, req,
};
use tessera_engine::{Engine, Event, Recipe, Request, Sampling, Steps};
use tessera_engine_hooks::lanes::Lanes;
use tessera_engine_hooks::{Error, Head, Hooks, Pick, Row, TapsBuf, TapsSlice, VerifyOut};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_models::{mla, mtp};
use tessera_speculate::{BatchMtp, MtpDrafter};
use tessera_testkit::{Noise, weights};

type LaunchRow = (u32, u32, u32);

/// Records target prefill launches and slicing on `inner`.
struct PackSpy<'a> {
    inner: &'a mut Engine,
    launches: Vec<Vec<LaunchRow>>,
    packed: usize,
    slices_started: usize,
    slices_woken: usize,
    c_max: Option<usize>,
}

impl<'a> PackSpy<'a> {
    fn new(inner: &'a mut Engine) -> Self {
        Self {
            inner,
            launches: Vec::new(),
            packed: 0,
            slices_started: 0,
            slices_woken: 0,
            c_max: None,
        }
    }

    fn record(&mut self, rows: &[Row]) {
        let slots: BTreeSet<u32> = rows.iter().map(|r| r.slot).collect();
        if slots.len() > 1 {
            self.packed += 1;
        }
        let batch = rows.iter().map(|r| (r.slot, r.position, r.token)).collect();
        self.launches.push(batch);
    }
}

impl Hooks for PackSpy<'_> {
    crate::fwd_hooks_common!(@base);
    crate::fwd_hooks_common! { @m
        fn fill_local(&mut self, r: &[Row]) -> Result<(), Error>;
        fn step_verify_rows(&mut self, r: &[Row], p: &[Pick]) -> Result<(VerifyOut, TapsBuf), Error>;
        fn lanes(&self) -> Option<&Lanes>;
        fn min_pool_pages(&self) -> usize;
        fn max_pool_pages(&self) -> usize;
        fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error>;
        fn knob(&self, kernel: &str, name: &str) -> Option<usize>;
        fn vocab(&self) -> Option<usize>;
        fn clear_slice(&mut self);
        fn state_period(&self) -> usize;
        fn yoco_tail(&self) -> usize;
        fn bounded_chunk_cap(&self, slot: u32) -> Option<usize>;
        fn reset_bounded(&mut self, slot: u32);
        fn has_kv_store(&self) -> bool;
        fn load_kv_pages(&mut self, p: &[u32], t: &[u32], v: usize, c: usize) -> Result<usize, Error>;
    }

    fn step_taps_only(&mut self, rows: &[Row]) -> Result<TapsBuf, Error> {
        self.record(rows);
        Hooks::step_taps_only(self.inner, rows)
    }

    fn start_slice(&mut self, rows: &[Row], slices: usize) -> Result<TapsSlice, Error> {
        let out = Hooks::start_slice(self.inner, rows, slices)?;
        if matches!(out, TapsSlice::Pending(_)) {
            self.slices_started += 1;
        }
        Ok(out)
    }

    fn launch_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error> {
        self.record(rows);
        Hooks::launch_local(self.inner, rows, picks, head, taps, peek)
    }

    fn resume_slice(
        &mut self,
        state: &mut tessera_run::SlicedPlan,
        rows: usize,
        finish: bool,
    ) -> Result<Option<TapsBuf>, Error> {
        if finish {
            self.slices_woken += 1;
        }
        Hooks::resume_slice(self.inner, state, rows, finish)
    }

    fn bounded_c_max(&self) -> Option<usize> {
        self.c_max.or_else(|| Hooks::bounded_c_max(self.inner))
    }

    fn logits_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error> {
        self.record(rows);
        Hooks::logits_local(self.inner, rows, picks, taps, peek)
    }
}

/// Masked indexed target and MTP graphs for packed tests.
fn pair_graphs(ctx: usize, slots: u64, ffn: u64, vocab: u64, layers: u64) -> (Graph, Graph) {
    let mut cfg = mla_cfg(true, ffn);
    cfg.stack.steps = Steps::Masked;
    cfg.stack.vocab = vocab;
    cfg.stack.layers = layers;
    cfg.stack.max_seqs = slots;
    cfg.stack.max_context = ctx as u64;
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    let m_cfg = mtp::config(&cfg, true);
    (
        mla::stepper::<mla::Moe>(&cfg),
        mtp::stepper::<mla::Moe>(&m_cfg),
    )
}

/// Deterministic prompt ids modulo `vocab`.
fn ramp_ids(len: usize, mul: u32, add: u32, vocab: u32) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (i * mul + add) % (vocab - 1) + 1)
        .collect()
}

/// Drains receiver events and records first-token step.
fn drain_step(
    rxs: &[Option<Receiver<Event>>],
    got: &mut [Vec<Event>],
    first_step: &mut [Option<usize>],
    step: usize,
) {
    for i in 0..rxs.len() {
        let Some(rx) = &rxs[i] else { continue };
        for ev in rx.try_iter() {
            if matches!(ev, Event::Token(_)) && first_step[i].is_none() {
                first_step[i] = Some(step);
            }
            got[i].push(ev);
        }
    }
}

/// Runs staggered requests and returns events plus TTFT steps.
fn run_staggered(
    batch: &mut BatchMtp<'_>,
    schedule: Vec<(usize, Request)>,
) -> (Vec<Vec<Event>>, Vec<usize>) {
    let n = schedule.len();
    let mut pending: Vec<Option<(usize, Request)>> = schedule.into_iter().map(Some).collect();
    let mut rxs: Vec<Option<Receiver<Event>>> = (0..n).map(|_| None).collect();
    let mut got: Vec<Vec<Event>> = vec![Vec::new(); n];
    let mut first_step: Vec<Option<usize>> = vec![None; n];
    let mut step = 0usize;
    loop {
        for (i, slot) in pending.iter_mut().enumerate() {
            if slot.as_ref().is_some_and(|(at, _)| *at <= step) {
                let (_, r) = slot.take().expect("scheduled request");
                let (s, rx) = sink();
                batch.submit(r, s);
                rxs[i] = Some(rx);
            }
        }
        let progressed = batch.step().unwrap();
        drain_step(&rxs, &mut got, &mut first_step, step);
        step += 1;
        if !progressed && pending.iter().all(Option::is_none) {
            break;
        }
    }
    let ttfts = first_step.into_iter().map(|s| s.expect("token")).collect();
    (got, ttfts)
}

/// Paged recipe, graphs, and weights for one packed test.
struct Fixture {
    paged: Recipe,
    page: usize,
    ctx: usize,
    tg: Graph,
    mg: Graph,
    tw: Vec<Tensor>,
    mw: Vec<Tensor>,
}

impl Fixture {
    fn open(pool: usize, ctx_pages: usize, slots: u64, layers: u64, seeds: (u64, u64)) -> Self {
        let (paged, page, ctx) = tight_paged(pool, ctx_pages);
        let (tg, mg) = pair_graphs(ctx, slots, 16, 64, layers);
        let tw = weights(&tg, &mut Noise(seeds.0));
        let mw = weights(&mg, &mut Noise(seeds.1));
        Self {
            paged,
            page,
            ctx,
            tg,
            mg,
            tw,
            mw,
        }
    }

    fn pair(&self, hs: &tessera_lower::Settings) -> (Engine, MtpDrafter) {
        (
            open_engine(&self.tg, &self.tw, self.ctx, &self.paged, hs),
            open_mtp_on(&self.mg, &self.mw, self.ctx, (&self.paged, hs)),
        )
    }

    fn baseline(&self, hs: &tessera_lower::Settings) -> Engine {
        open_target(&self.tg, &self.tw, self.ctx, hs)
    }
}

/// Paged KV multi-request packed prefill with staggered arrivals and preemption.
pub fn paged_staggered() {
    let hs = host_settings();
    let f = Fixture::open(12, 4, 4, 2, (311, 313));
    let prompts = [
        (ramp_ids(f.page * 2 + 6, 3, 1, 64), 8usize),
        (ramp_ids(f.page * 2 + 4, 5, 2, 64), 8),
        (ramp_ids(6, 7, 3, 64), 8),
        (ramp_ids(f.page * 2 + 2, 11, 4, 64), 8),
    ];
    let want = greedy_answers(&mut f.baseline(&hs), &prompts);
    let mut short_ttft = [0usize; 4];

    for (idx, (pack, order)) in [(1, 0), (1, 1), (1, 2), (0, 0)].into_iter().enumerate() {
        let (mut target, mut drafter) = f.pair(&hs);
        let mut spy = PackSpy::new(&mut target);
        let mut batch = BatchMtp::new(&mut spy, &mut drafter, 2)
            .unwrap()
            .with_prefill_chunk(f.page + 2)
            .with_knobs(|k, n| match (k, n) {
                ("spec", "pack_prefill") => Some(pack),
                ("batch", "prefill_order") => Some(order),
                _ => None,
            })
            .with_admit_headroom(0);
        let sched: Vec<_> = asks(&prompts).into_iter().enumerate().collect();
        let (got, ttfts) = run_staggered(&mut batch, sched);
        drop(batch);
        assert_eq!(ids_of(&got), want, "pack={pack} order={order}");
        if pack == 1 {
            assert!(spy.packed > 0, "expected packed paged launch order={order}");
        } else {
            assert_eq!(spy.packed, 0, "pack=0 must not pack");
        }
        short_ttft[idx] = ttfts[2];
    }
    assert!(
        short_ttft[0] < short_ttft[1] && short_ttft[2] < short_ttft[1],
        "short prompt should beat FIFO under SRPT and short-first: {short_ttft:?}"
    );

    // Tight paged pool forces NoRoom preemption mid-pack without losing prompts.
    let tf = Fixture::open(2, 3, 3, 2, (317, 331));
    let tight_prompts = [
        (ramp_ids(tf.page - 2, 3, 1, 64), 8usize),
        (ramp_ids(tf.page - 2, 5, 2, 64), 8),
        (ramp_ids(tf.page + 2, 7, 3, 64), 6),
    ];
    let twant = greedy_answers(&mut tf.baseline(&hs), &tight_prompts);
    let (mut target, mut drafter) = tf.pair(&hs);
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(tf.page + 4)
        .with_admit_headroom(0);
    batch.reuse();
    assert_eq!(ids_of(&run_all(&mut batch, asks(&tight_prompts))), twant);
}

/// 2-rank TP packed prefill stays lockstep and syncs policy.
pub fn tp_packed_sync() {
    let (paged, page, ctx) = tight_paged(8, 4);
    let (tg, mg) = pair_graphs(ctx, 4, 512, 128, 2);
    let hs = host_settings();
    let tw = weights(&tg, &mut Noise(337));
    let mut base = open_target(&tg, &tw, ctx, &hs);

    let p0 = ramp_ids(page + 4, 3, 1, 128);
    let p1 = ramp_ids(page + 2, 5, 2, 128);
    let p2 = ramp_ids(5, 7, 3, 128);
    let p3 = ramp_ids(page + 3, 11, 4, 128);
    let mut sp = Sampling::default();
    (sp.temperature, sp.top_k, sp.seed) = (0.8, 8, Some(11));
    let mk_reqs = || {
        let mut r2 = req(&p2, 6);
        (r2.sampling, r2.logprobs) = (sp, Some(2));
        vec![req(&p0, 6), req(&p1, 6), r2, req(&p3, 6)]
    };
    let want_greedy = greedy_answers(&mut base, &[(&p0, 6), (&p1, 6), (&p3, 6)]);
    let want_sampled = gen_events(&mut base, mk_reqs().remove(2));

    let open = |_rank: u32, s: Sockets, c: Sockets| {
        open_mtp_pair(
            (tg.clone(), mg.clone(), ctx),
            (&paged, &hs),
            (337, 347),
            None,
            (Box::new(s) as _, Box::new(c) as _),
        )
    };

    for (pack, order) in [(1usize, 2usize), (0, 0)] {
        let lead_reqs = mk_reqs();
        let (lead, fol) = ranks(
            open,
            |r: &mut (Engine, MtpDrafter)| {
                let mut spy = PackSpy::new(&mut r.0);
                let mut batch = BatchMtp::new(&mut spy, &mut r.1, 2)
                    .unwrap()
                    .with_prefill_chunk(page + 4)
                    .with_knobs(|k, n| match (k, n) {
                        ("spec", "pack_prefill") => Some(pack),
                        ("batch", "prefill_order") => Some(order),
                        _ => None,
                    })
                    .with_admit_headroom(0);
                let sched: Vec<_> = lead_reqs.into_iter().enumerate().collect();
                let (got, _) = run_staggered(&mut batch, sched);
                let dig = batch.digest();
                drop(batch);
                let out = (got, dig, spy.packed, spy.launches.clone());
                r.0.dismiss().unwrap();
                out
            },
            |r: &mut (Engine, MtpDrafter)| {
                // Follower opens with default knobs to verify wire Policy sync.
                let mut spy = PackSpy::new(&mut r.0);
                let mut batch = BatchMtp::new(&mut spy, &mut r.1, 2).unwrap();
                batch.follow().unwrap();
                let dig = batch.digest();
                drop(batch);
                (dig, spy.packed, spy.launches.clone())
            },
        );
        let (got, l_dig, l_packed, l_launches) = lead;
        let (f_dig, f_packed, f_launches) = fol;
        assert_eq!(l_launches, f_launches, "rank row mismatch pack={pack}");
        assert_eq!(l_dig, f_dig, "rank digest mismatch pack={pack}");
        assert_eq!(l_packed, f_packed);
        if pack == 1 {
            assert!(l_packed > 0, "expected TP packed launches");
        } else {
            assert_eq!(l_packed, 0, "policy pack=0 must sync to follower");
        }
        assert_eq!(
            &[
                collect_ids(&got[0]),
                collect_ids(&got[1]),
                collect_ids(&got[3]),
            ][..],
            &want_greedy[..]
        );
        let has_lp = got[2].iter().any(|e| matches!(e, Event::Logprob(_)));
        assert!(has_lp, "sampled packed TP answer must emit logprobs");
        assert_eq!(
            collect_ids(&got[2])[0],
            collect_ids(&want_sampled)[0],
            "sampled anchor must match baseline"
        );
    }
}

/// Prefix reuse, `agree_taps`, and MTP tap handoff after packed prefill.
pub fn packed_reuse_handoff() {
    let (paged, page, ctx) = tight_paged(12, 4);
    let (tg, mg) = pair_graphs(ctx, 3, 512, 128, 2);
    let hs = host_settings();
    let tw = weights(&tg, &mut Noise(353));
    let mw = weights(&mg, &mut Noise(359));
    let mut base = open_target(&tg, &tw, ctx, &hs);

    let turn1 = [
        (ramp_ids(page + 5, 3, 1, 128), 6usize),
        (ramp_ids(page + 3, 5, 2, 128), 6),
        (ramp_ids(page + 7, 7, 3, 128), 6),
    ];
    let turn2: [(Vec<u32>, usize); 3] = [
        ([&turn1[0].0[..page + 2], &[19, 23, 29]].concat(), 6),
        ([&turn1[1].0[..page + 1], &[31, 37, 41]].concat(), 6),
        ([&turn1[2].0[..page + 3], &[43, 47, 53]].concat(), 6),
    ];
    let want1 = greedy_answers(&mut base, &turn1);
    let want2 = greedy_answers(&mut base, &turn2);
    let drafted_any = |evs: &[Event]| {
        evs.iter()
            .any(|e| matches!(e, Event::Spec { drafted, .. } if *drafted > 0))
    };

    // Single-rank paged reuse and packed tail handoff.
    let mut target = open_engine(&tg, &tw, ctx, &paged, &hs);
    let mut drafter = open_mtp_on(&mg, &mw, ctx, (&paged, &hs));
    let mut spy = PackSpy::new(&mut target);
    let mut batch = BatchMtp::new(&mut spy, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(page + 2)
        .with_admit_headroom(0);
    assert!(batch.reuse());
    let g1 = run_all(&mut batch, asks(&turn1));
    let g2 = run_all(&mut batch, asks(&turn2));
    drop(batch);
    assert_eq!((ids_of(&g1), ids_of(&g2)), (want1.clone(), want2.clone()));
    assert!(g1.iter().all(|e| drafted_any(e)), "turn1 must draft");
    assert!(spy.packed >= 2, "both turns must pack: {}", spy.packed);
    for (i, evs) in g2.iter().enumerate() {
        let kept = kept_k(evs).unwrap_or(0);
        assert!(kept >= page, "turn2[{i}] kept={kept}");
        assert!(drafted_any(evs), "turn2[{i}] must draft via MTP handoff");
    }

    // 2-rank TP paged reuse with agree_taps and MTP handoff.
    let open = |_rank: u32, s: Sockets, c: Sockets| {
        open_mtp_pair(
            (tg.clone(), mg.clone(), ctx),
            (&paged, &hs),
            (353, 359),
            None,
            (Box::new(s) as _, Box::new(c) as _),
        )
    };
    let (lead, fol) = ranks(
        open,
        |r: &mut (Engine, MtpDrafter)| {
            let mut spy = PackSpy::new(&mut r.0);
            let mut batch = BatchMtp::new(&mut spy, &mut r.1, 2)
                .unwrap()
                .with_prefill_chunk(page + 2)
                .with_admit_headroom(0);
            assert!(batch.reuse());
            let g1 = run_all(&mut batch, asks(&turn1));
            let g2 = run_all(&mut batch, asks(&turn2));
            let dig = batch.digest();
            drop(batch);
            let out = (g1, g2, dig, spy.packed, spy.launches.clone());
            r.0.dismiss().unwrap();
            out
        },
        |r: &mut (Engine, MtpDrafter)| {
            let mut spy = PackSpy::new(&mut r.0);
            let mut batch = BatchMtp::new(&mut spy, &mut r.1, 2).unwrap();
            assert!(batch.reuse());
            batch.follow().unwrap();
            let dig = batch.digest();
            drop(batch);
            (dig, spy.packed, spy.launches.clone())
        },
    );
    let (g1, g2, l_dig, l_packed, l_launches) = lead;
    let (f_dig, f_packed, f_launches) = fol;
    assert_eq!(l_launches, f_launches);
    assert_eq!((l_dig, l_packed), (f_dig, f_packed));
    assert!(l_packed >= 2);
    assert_eq!((ids_of(&g1), ids_of(&g2)), (want1, want2));
    for (i, evs) in g2.iter().enumerate() {
        assert!(
            kept_k(evs).unwrap_or(0) >= page,
            "tp turn2[{i}] missed reuse"
        );
        assert!(drafted_any(evs), "tp turn2[{i}] missed MTP handoff");
    }
}

/// Active decode interleaves every step with zero multi-round admit lockout.
pub fn packed_decode_interleave() {
    let hs = host_settings();
    let f = Fixture::open(8, 4, 4, 2, (367, 373));
    let p0 = ramp_ids(4, 3, 1, 64);
    let p1 = ramp_ids(f.page + 6, 5, 2, 64);
    let p2 = ramp_ids(f.page + 5, 7, 3, 64);
    let p3 = ramp_ids(f.page + 4, 11, 4, 64);
    let prompts = [(&p0[..], 10usize), (&p1, 3), (&p2, 3), (&p3, 3)];
    let want = greedy_answers(&mut f.baseline(&hs), &prompts);

    let (mut target, mut drafter) = f.pair(&hs);
    let mut spy = PackSpy::new(&mut target);
    let mut batch = BatchMtp::new(&mut spy, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(f.page + 2)
        .with_admit_headroom(0);
    let (s0, rx0) = sink();
    batch.submit(req(&p0, 10), s0);
    assert!(batch.step().unwrap());
    let mut got0: Vec<Event> = rx0.try_iter().collect();
    assert!(!collect_ids(&got0).is_empty(), "p0 must start decoding");

    let mut extra = vec![req(&p1, 3), req(&p2, 3), req(&p3, 3)].into_iter();
    let mut rxs = Vec::new();
    let mut gots: Vec<Vec<Event>> = vec![Vec::new(); 3];
    let mut max_gap = 0usize;
    let mut gap = 0usize;
    let mut p0_done = got0.iter().any(|e| matches!(e, Event::Done(_)));

    while batch.busy() || extra.len() > 0 {
        if let Some(r) = extra.next() {
            let (s, rx) = sink();
            batch.submit(r, s);
            rxs.push(rx);
        }
        assert!(batch.step().unwrap());
        assert!(
            batch.core.waiting.is_empty(),
            "staggered prompt locked out in waiting"
        );
        let step0: Vec<Event> = rx0.try_iter().collect();
        if !p0_done {
            let made = step0.iter().any(|e| matches!(e, Event::Token(_)));
            p0_done = step0.iter().any(|e| matches!(e, Event::Done(_)));
            if made || p0_done {
                gap = 0;
            } else {
                gap += 1;
                max_gap = max_gap.max(gap);
            }
        }
        got0.extend(step0);
        for (rx, g) in rxs.iter().zip(&mut gots) {
            g.extend(rx.try_iter());
        }
    }
    drop(batch);
    assert_eq!(max_gap, 0, "active decode stalled during packed prefill");
    assert!(spy.packed > 0, "expected packed prefill beside decode");
    let mut all = vec![collect_ids(&got0)];
    all.extend(gots.iter().map(|e| collect_ids(e)));
    assert_eq!(all, want);

    // Queued prompt wakes sliced single prefill without multi-round lockout.
    let sf = Fixture::open(24, 10, 3, 2, (379, 383));
    let sa = ramp_ids(4, 3, 1, 64);
    let sb = ramp_ids(132, 5, 2, 64);
    let sc = ramp_ids(130, 7, 3, 64);
    let sprompts = [(&sa[..], 12usize), (&sb, 2), (&sc, 2)];
    let swant = greedy_answers(&mut sf.baseline(&hs), &sprompts);

    let (mut target, mut drafter) = sf.pair(&hs);
    let mut spy = PackSpy::new(&mut target);
    let mut batch = BatchMtp::new(&mut spy, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(128)
        .with_admit_headroom(0);
    let (s0, rx0) = sink();
    batch.submit(req(&sa, 12), s0);
    assert!(batch.step().unwrap());
    let (s1, rx1) = sink();
    batch.submit(req(&sb, 2), s1);
    assert!(batch.step().unwrap());
    // Submit `sc` while `sb` is sliced to wake packing.
    let (s2, rx2) = sink();
    batch.submit(req(&sc, 2), s2);
    let mut wait_steps = 0usize;
    let mut g = [
        rx0.try_iter().collect::<Vec<_>>(),
        rx1.try_iter().collect::<Vec<_>>(),
        Vec::new(),
    ];
    while batch.step().unwrap() {
        if !batch.core.waiting.is_empty() {
            wait_steps += 1;
        }
        g[0].extend(rx0.try_iter());
        g[1].extend(rx1.try_iter());
        g[2].extend(rx2.try_iter());
    }
    drop(batch);
    assert!(
        wait_steps <= 1,
        "waiting prompt locked out for {wait_steps} steps while sliced"
    );
    assert!(
        spy.slices_started > 0 && spy.slices_woken > 0,
        "expected sliced prefill to start and wake: started={} woken={}",
        spy.slices_started,
        spy.slices_woken
    );
    assert!(spy.packed > 0, "expected packed prefill after wake");
    assert_eq!(ids_of(&g), swant);
}

/// Oversized sole prompt returns `NoRoom` instead of pause livelock.
pub fn packed_no_room() {
    let hs = host_settings();
    let f = Fixture::open(2, 4, 2, 2, (389, 397));
    let big = ramp_ids(f.page * 2 + 2, 3, 1, 64);
    let small = ramp_ids(4, 5, 2, 64);
    let (mut target, mut drafter) = f.pair(&hs);
    assert_eq!(
        tessera_engine::testing::set_pool_pages(&mut target, 2, 2),
        2
    );
    drafter.lanes_mut().unwrap().set_pool(2);
    let mut spy = PackSpy::new(&mut target);
    spy.c_max = Some(f.page);
    let mut batch = BatchMtp::new(&mut spy, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(f.page * 3)
        .with_knobs(|k, n| ((k, n) == ("batch", "prefill_order")).then_some(1))
        .with_admit_headroom(0);
    let (s0, _) = sink();
    let (s1, _) = sink();
    batch.submit(req(&big, 4), s0);
    batch.submit(req(&small, 4), s1);
    let err = batch.step();
    assert!(
        matches!(err, Err(Error::Kept(tessera_engine::kv::Error::NoRoom(_)))),
        "expected NoRoom, got {err:?}"
    );
    assert_eq!(batch.prefilling.len(), 1);
    assert!(batch.active.is_empty() && batch.core.waiting.is_empty());
    drop(batch);
    assert!(spy.launches.is_empty());
}
