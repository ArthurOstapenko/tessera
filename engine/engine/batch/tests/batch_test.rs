//! Answers through one batch: reuse, preemption, parking and budgets.

use std::sync::mpsc::channel;
use tessera_engine::testing::{
    answer, collect_ids, collect_ids as ids, gen_ids, interp_greedy as reference, kept_k,
    open_engine, open_seeded as open, open_sized, open_target, req, row, toy_decoder,
};
use tessera_engine::{
    Allowed, Asks, Engine, Event, Fault, Graph, Guide, Knobs, Reason, Request, Settings, Steps,
    Tensor,
};
use tessera_engine_batch::{Batch, Fair};
use tessera_lower::{Recipe, kept};
use tessera_models::mla;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};

/// Parking mid-request preserves and flushes profile samples across eviction.
#[test]
fn profile_survives_park() {
    let ask_req = || req(&[3, 9, 4], 4);
    let noop = || -> tessera_engine::Sink { Box::new(|_| true) };
    let fresh = || open(17, 1, &Settings::default()).2;
    let step_park = |mut b: Batch<'_, Engine>| {
        b.submit(ask_req(), noop());
        assert!(b.step().unwrap());
        b.park().unwrap()
    };
    let mut eng1 = fresh();
    let (asks, (send, got), (wake_tx, wake_rx)) = (Asks::default(), channel(), channel());
    eng1.profile_into(asks.clone(), Box::new(move |r| send.send(r).unwrap()));
    asks.on_empty(move || _ = wake_tx.send(()));
    let mut b1 = Batch::new(&mut eng1, Box::new(Fair));
    let (ask, (done_tx, done_rx)) = (asks.hold(), channel());
    let on_done: tessera_engine::Sink = Box::new(move |ev| {
        if matches!(ev, Event::Done(_)) {
            let _ = done_tx.send(());
        }
        true
    });
    b1.submit(ask_req(), on_done);
    assert!(b1.step().unwrap() && b1.busy() && got.try_recv().is_err());
    let parked = b1.park().unwrap();
    drop(eng1);
    assert!(got.try_recv().is_err());
    let mut eng2 = fresh();
    let mut b2 = Batch::resumed(&mut eng2, Box::new(Fair), parked);
    while b2.step().unwrap() {}
    done_rx.try_recv().unwrap();
    assert!(got.try_recv().is_err());
    drop(ask);
    wake_rx.try_recv().unwrap();
    assert!(!b2.step().unwrap());
    let ranks = got.try_recv().unwrap();
    let prof = ranks.profiles[0].as_ref().unwrap();
    assert_eq!((ranks.launches, prof.spent["engine: launch"].count), (4, 4));
    assert!(
        prof.spent
            .keys()
            .any(|k| k.contains('[') && k.contains('|'))
    );
    // Ask dropped while parked still flushes on resume.
    let (ask2, parked2) = (asks.hold(), step_park(b2));
    drop((eng2, ask2));
    assert!(got.try_recv().is_err());
    let mut eng3 = fresh();
    let mut b3 = Batch::resumed(&mut eng3, Box::new(Fair), parked2);
    assert!(b3.step().unwrap());
    assert_eq!(got.try_recv().unwrap().launches, 1);
    while b3.step().unwrap() {}
    // Dropping parked state without resuming flushes preserved samples.
    let (ask3, parked3) = (asks.hold(), step_park(b3));
    drop(eng3);
    assert!(got.try_recv().is_err());
    drop((parked3, ask3));
    assert_eq!(got.try_recv().unwrap().launches, 1);
    // Parking after ask already dropped flushes immediately.
    let (mut eng4, (tx4, rx4), asks4) = (fresh(), channel(), Asks::default());
    eng4.profile_into(asks4.clone(), Box::new(move |r| tx4.send(r).unwrap()));
    let mut b4 = Batch::new(&mut eng4, Box::new(Fair));
    let ask4 = asks4.hold();
    b4.submit(ask_req(), noop());
    assert!(b4.step().unwrap());
    drop(ask4);
    let _ = b4.park().unwrap();
    assert_eq!(rx4.try_recv().unwrap().launches, 1);
}

/// Several answers through one batch, each against its own reference.
fn batched(seed: u64, slots: u64, budget: usize, cancel_after: Option<usize>, s: &Settings) {
    let (g, weights, mut engine) = open(seed, slots, s);
    let prompts: [&[u32]; 5] = [
        &[3, 9, 4],
        &[1, 2, 3, 4, 5, 6],
        &[7],
        &[8, 8],
        &[2, 4, 6, 8],
    ];
    let wants: Vec<Vec<u32>> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| reference(&g, &weights, p, 3 + i))
        .collect();
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    batch.budget(budget);
    let mut taken = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let (events, receiver) = channel();
        let mut sent = 0;
        batch.submit(
            req(prompt, 3 + i),
            Box::new(move |e| {
                sent += 1;
                events.send(e).is_ok() && cancel_after.is_none_or(|n| sent < n)
            }),
        );
        taken.push(receiver);
    }
    while batch.step().unwrap() {}
    for (i, receiver) in taken.into_iter().enumerate() {
        let got: Vec<Event> = receiver.try_iter().collect();
        let (want, end) = match cancel_after {
            None => (wants[i].clone(), Reason::Length),
            Some(n) => (wants[i][..n].to_vec(), Reason::Stop),
        };
        let done = Some(&Event::Done(end));
        assert_eq!((ids(&got), got.last()), (want, done), "answer {i}");
    }
}

#[test]
fn batch_matches_single() {
    for s in runs() {
        // More answers than slots, with whole prompts in one step.
        batched(17, 3, 64, None, &s);
        // Prompts in chunks of two rows, shared across answers.
        batched(19, 2, 2, None, &s);
        // Cancelled answers free their slots for the rest.
        batched(23, 2, 64, Some(2), &s);
    }
}

fn solo_wants(g: &Graph, w: &[Tensor], ctx: usize, s: &Settings, ps: &[&[u32]]) -> Vec<Vec<u32>> {
    let mut solo = open_target(g, w, ctx, s);
    ps.iter()
        .map(|p| {
            asked(&mut Batch::new(&mut solo, Box::new(Fair)), &[p])
                .0
                .pop()
                .unwrap()
        })
        .collect()
}

/// A paged recipe with `rows` kept rows if set.
fn paged(rows: Option<usize>) -> Recipe {
    Recipe {
        kept: &kept::PAGED16,
        kept_rows: rows,
        ..Recipe::default()
    }
}

/// Each request's events, and the steps to the end.
fn events_of(
    batch: &mut Batch<'_, Engine>,
    reqs: impl IntoIterator<Item = Request>,
) -> (Vec<Vec<Event>>, usize) {
    let mut taken = Vec::new();
    for r in reqs {
        let (events, receiver) = channel();
        batch.submit(r, Box::new(move |e| events.send(e).is_ok()));
        taken.push(receiver);
    }
    let mut steps = 0;
    while batch.step().unwrap() {
        steps += 1;
    }
    let got = taken.iter().map(|r| r.try_iter().collect()).collect();
    (got, steps)
}

/// Three ids after each prompt, and the steps they took.
fn asked(batch: &mut Batch<'_, Engine>, prompts: &[&[u32]]) -> (Vec<Vec<u32>>, usize) {
    let (got, steps) = events_of(batch, prompts.iter().map(|p| req(p, 3)));
    (got.iter().map(|e| ids(e)).collect(), steps)
}

/// A reusing batch on `engine`, `budget` rows a step.
fn reusing(engine: &mut Engine, budget: usize) -> Batch<'_, Engine> {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    batch.budget(budget);
    batch
}

#[test]
fn kept_rows_resume() {
    for s in runs() {
        let (g, weights, mut engine) = open(31, 2, &s);
        let mut batch = reusing(&mut engine, 1);
        let first = reference(&g, &weights, &[3, 9, 4], 3);
        let longer = [&[3, 9, 4], &first[..]].concat();
        // Each prompt, and the step count for its new rows.
        let cases: [(&[u32], usize); 3] = [(&[3, 9, 4], 5), (&longer, 3), (&[3, 9, 7, 1], 4)];
        for (prompt, steps) in cases {
            let want = reference(&g, &weights, prompt, 3);
            assert_eq!(asked(&mut batch, &[prompt]), (vec![want], steps));
        }
        // The engine tells the sink the rows it kept.
        let (events, taken) = channel();
        let request = req(&longer, 1);
        batch.submit(request, Box::new(move |e| events.send(e).is_ok()));
        batch.step().unwrap();
        assert_eq!(taken.try_iter().next(), Some(Event::Kept(2)));
        let totals = batch.totals().unwrap();
        assert_eq!((totals.hits, totals.misses), (3, 1));
        assert_eq!((totals.pool.size, totals.pool.active), (32, 16));
    }
}

#[test]
fn paged_slots_share() {
    let recipe = paged(None);
    for s in runs() {
        let (g, weights, mut engine) = open_sized(37, [2, 64], Steps::Plain, recipe.clone(), &s);
        let mut batch = reusing(&mut engine, 1);
        let base: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % 32).collect();
        let (a, b) = (
            [&base[..18], &[1, 2]].concat(),
            [&base[..17], &[5]].concat(),
        );
        let rounds: [(&[&[u32]], usize); 2] = [(&[&base], 22), (&[&a, &b], 3)];
        for (prompts, steps) in rounds {
            let want = prompts.iter().map(|p| reference(&g, &weights, p, 3));
            assert_eq!(asked(&mut batch, prompts), (want.collect(), steps));
        }
        let (g1, w1, mut e1) = open_sized(39, [1, 32], Steps::Plain, recipe.clone(), &s);
        let mut b1 = reusing(&mut e1, 1);
        let (short, ext) = (&base[..10], [&base[..9], &[4, 7]].concat());
        for (p, steps) in [(short, 12), (&ext[..], 4)] {
            assert_eq!(
                asked(&mut b1, &[p]),
                (vec![reference(&g1, &w1, p, 3)], steps)
            );
        }
    }
}

/// Fails on its first pick.
struct Broken;

impl Guide for Broken {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        Err("broken".into())
    }
}

#[test]
fn failures_stay_local() {
    let (_, _, mut engine) = open(37, 2, &runs()[0]);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let guides = [Some(Box::new(Broken) as Box<dyn Guide>), None];
    let reqs = guides.map(|guide| Request {
        guide,
        ..req(&[3, 9], 3)
    });
    let (got, _) = events_of(&mut batch, reqs);
    let ends: Vec<_> = got.into_iter().map(|mut e| e.pop()).collect();
    let want = [Reason::Guide, Reason::Length].map(|r| Some(Event::Done(r)));
    assert_eq!(ends, want);
}

const PREEMPT_PROMPTS: [&[u32]; 4] = [
    &[3, 9, 4, 11, 2, 7, 5, 1, 8, 6],
    &[5, 2, 8, 1, 9, 3, 4, 6, 7, 10],
    &[12, 1, 6, 7, 10, 2, 3, 8, 5, 4],
    &[2, 14, 1, 5, 9, 4, 7, 3, 6, 8],
];

fn paged_mla(seed: u64, s: &Settings) -> (Graph, Vec<Tensor>, Vec<Vec<u32>>, Engine) {
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.max_context = 32;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let w = weights(&g, &mut Noise(seed));
    let want = solo_wants(&g, &w, 32, s, &PREEMPT_PROMPTS);
    let recipe = paged(Some(32));
    let shared = open_engine(&g, &w, 32, &recipe, s);
    (g, w, want, shared)
}

/// Preempted answers match, then prompt logprobs survive preemption.
#[test]
fn shared_pool_preempts() {
    use tessera_engine_hooks::sample::top_logprobs;
    let s = Settings::default();
    let (g, w, want, mut shared) = paged_mla(17, &s);
    let mut batch = Batch::new(&mut shared, Box::new(Fair));
    assert_eq!(asked(&mut batch, &PREEMPT_PROMPTS).0, want);
    assert_eq!(batch.totals().unwrap().pool.size, 32);
    drop(batch);
    let mut ref_eng = open_engine(&g, &w, 32, &Recipe::default(), &s);
    let mut batch = reusing(&mut shared, 4);
    let reqs = PREEMPT_PROMPTS.iter().enumerate().map(|(i, &p)| Request {
        prompt_logprobs: (i == 0 || i == 3).then_some(1),
        ..req(p, if i == 0 { 0 } else { 3 })
    });
    let (got, _) = events_of(&mut batch, reqs);
    for (i, (evs, p)) in got.into_iter().zip(PREEMPT_PROMPTS).enumerate() {
        assert_eq!(ids(&evs), if i == 0 { &[][..] } else { &want[i][..] });
        if i == 0 || i == 3 {
            let rows: Vec<_> = (0..p.len()).map(|j| row(0, p[j], j as u32)).collect();
            let picks: Vec<u32> = (0..p.len() as u32).collect();
            let (l, v) = ref_eng.logits_for(&rows, &picks).unwrap();
            let mut got = Vec::new();
            for e in evs {
                if let Event::PromptLogprobs(xs) = e {
                    got.extend(xs);
                }
            }
            assert_eq!(got.len(), p.len() - 1);
            for (j, g) in got.iter().enumerate() {
                let w = top_logprobs(&l[j * v..(j + 1) * v], p[j + 1], 1).0;
                assert!((g.logprob - w).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn cancel_prefill() {
    let r = paged(Some(64));
    let (_, _, mut eng) = open_sized(19, [1, 64], Steps::Plain, r, &Settings::default());
    let mut batch = reusing(&mut eng, 4);
    let prompt: Vec<u32> = (1..=20).map(|i| i % 15 + 1).collect();
    let cs: [tessera_engine::Cancel; 2] = Default::default();
    for (c, tok) in [(&cs[0], &prompt[..]), (&cs[1], &[1, 2, 3, 4][..])] {
        let mut r = req(tok, 4);
        r.cancel = Some(c.clone());
        batch.submit(r, Box::new(|_| panic!("cancelled")));
    }
    assert!(batch.step().unwrap() && batch.busy());
    cs.iter().for_each(tessera_engine::Cancel::set);
    assert!(!batch.step().unwrap() && !batch.busy());
    assert_eq!(ids(&answer(&mut batch, req(&prompt[..8], 2))).len(), 2);
}

#[test]
fn over_budget_recovers() {
    let peer = tessera_engine::Error::Run(tessera_run::Error::OverBudget {
        planned: 0,
        budget: 0,
    });
    let peer_msg = tessera_engine::over_budget_msg(&peer).unwrap();
    assert!(peer_msg.contains("peer") && !peer_msg.contains("0 bytes"));
    let open = |s: &Settings| open_sized(19, [2, 64], Steps::Plain, Recipe::default(), s).2;
    let measure = |prompt: &[u32], chunk: Option<usize>| {
        let mut eng = open(&Settings::default());
        let mut b = Batch::new(&mut eng, Box::new(Fair));
        if let Some(c) = chunk {
            b.budget(c);
        }
        b.submit(req(prompt, 1), Box::new(|_| true));
        while b.step().unwrap() {}
        eng.bytes()
    };
    let short = [1u32, 2, 3];
    let mut long = short.to_vec();
    long.extend((4..=48).map(|i| (i % 15 + 1) as u32));
    let (small_b, big_b) = (measure(&short, None), measure(&long, Some(8)));
    assert!(big_b > small_b, "{big_b} <= {small_b}");
    let cfg = Settings {
        memory: tessera_engine::Memory::Bytes(small_b),
        ..Settings::default()
    };
    let mut eng = open(&cfg);
    let mut batch = reusing(&mut eng, 8);
    let collect = |b: &mut Batch<'_, Engine>, prompt: &[u32]| answer(b, req(prompt, 2));
    // Seed cached prefix, reject multi-chunk over-budget prompt, confirm prefix kept.
    let first = collect(&mut batch, &short);
    assert_eq!(ids(&first).len(), 2);
    let errs = collect(&mut batch, &long);
    assert!(
        matches!(
            errs.as_slice(),
            [Event::Error {
                message: m,
                retryable: false,
            }] if m.contains(&small_b.to_string())
        ),
        "{errs:?}"
    );
    let second = collect(&mut batch, &short);
    assert_eq!(ids(&second), ids(&first));
    assert!(
        second
            .iter()
            .any(|e| matches!(e, Event::Kept(k) if *k >= 2))
    );
    // Runtime contention fails the heavier request while survivor matches greedy.
    let mid: Vec<u32> = (1..=16).map(|i| i % 15 + 1).collect();
    let mid_b = measure(&mid, None);
    let mut eng2 = open(&Settings {
        memory: tessera_engine::Memory::Bytes(mid_b),
        ..Settings::default()
    });
    let mut b2 = Batch::new(&mut eng2, Box::new(Fair));
    let (got, _) = events_of(&mut b2, [req(&short, 2), req(&mid, 2)]);
    assert_eq!(ids(&got[0]), ids(&first));
    let m_evs = &got[1];
    assert!(
        matches!(
            m_evs.as_slice(),
            [Event::Error {
                retryable: true,
                ..
            }]
        ),
        "{m_evs:?}"
    );
}

#[test]
fn inflight_batch_coalesce() {
    let (g, w) = toy_decoder(4, 128, 41);
    let make = |rows: usize, extra: Option<&str>| {
        let mut shape = Knobs::default();
        shape.parse("batch:prefill_rows=32").unwrap();
        shape.parse("coalesce:min_prefix=32").unwrap();
        if let Some(f) = extra {
            shape.parse(f).unwrap();
        }
        Recipe {
            kept: &kept::PAGED16,
            kept_rows: Some(rows),
            shape,
            ..Recipe::default()
        }
    };
    let (recipe, s) = (make(256, None), Settings::default());
    let shared: Vec<u32> = (0..52).map(|i| (i % 15) as u32 + 1).collect();
    let p0 = [shared.as_slice(), &[3u32; 12]].concat();
    let p1 = [shared.as_slice(), &[9u32; 12]].concat();
    let short = vec![2u32, 4, 6, 8];
    let cold: Vec<Vec<u32>> = [&p0, &p1, &short]
        .iter()
        .map(|p| gen_ids(&mut open_engine(&g, &w, 128, &recipe, &s), req(p, 3)))
        .collect();
    let record = |b: &mut Batch<'_, Engine>, tok: &[u32], max: usize| {
        let (tx, rx) = std::sync::mpsc::channel();
        b.submit(req(tok, max), Box::new(move |e| tx.send(e).is_ok()));
        rx
    };
    let done = |v: &[Event]| v.iter().any(|e| matches!(e, Event::Done(_)));
    // Simultaneous cold burst with unrelated short request behind follower.
    let mut eng = open_engine(&g, &w, 128, &recipe, &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let rxs: Vec<_> = [&p0, &p1, &short]
        .iter()
        .map(|p| record(&mut batch, p, 3))
        .collect();
    // Step 1 admits leader and short, holding follower.
    assert!(batch.step().unwrap());
    let mut evs: Vec<Vec<Event>> = rxs.iter().map(|r| r.try_iter().collect()).collect();
    assert!(!collect_ids(&evs[2]).is_empty() && kept_k(&evs[1]).is_none());
    while batch.step().unwrap() {}
    for (ev, rx) in evs.iter_mut().zip(&rxs) {
        ev.extend(rx.try_iter());
    }
    assert_eq!(kept_k(&evs[1]), Some(48));
    assert_eq!(evs.iter().map(|e| collect_ids(e)).collect::<Vec<_>>(), cold);
    // Pre-cut leader preemption unblocks held follower cleanly.
    let mut eng = open_engine(&g, &w, 128, &make(128, Some("batch:rows=80")), &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let dec = record(&mut batch, &[7u32; 64], 2);
    batch.submit(req(&p0, 3), Box::new(|_| true));
    let fol = record(&mut batch, &p1, 3);
    // Step 2 preempts p0 before the cut.
    assert!(batch.step().unwrap() && batch.step().unwrap());
    let mut fol_evs: Vec<Event> = fol.try_iter().collect();
    assert!(done(&dec.try_iter().collect::<Vec<_>>()));
    assert_eq!(
        (
            batch.running(),
            batch.totals().unwrap().pool.live_runs,
            kept_k(&fol_evs)
        ),
        (1, 0, None)
    );
    while batch.step().unwrap() {}
    fol_evs.extend(fol.try_iter());
    assert_eq!(collect_ids(&fol_evs), cold[1]);
    // Context retirement re-admits a queued follower.
    let mut eng = open_engine(&g, &w, 128, &make(128, Some("batch:rows=32")), &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let full0: Vec<u32> = (0..128).map(|i| (i % 15) as u32 + 1).collect();
    let mut full1 = full0.clone();
    full1[100] = 16;
    batch.submit(req(&full0, 2), Box::new(|_| true));
    let ctx_rx = record(&mut batch, &full1, 2);
    while batch.step().unwrap() {}
    assert!(done(&ctx_rx.try_iter().collect::<Vec<_>>()));
    // Leader abort unblocks held follower cleanly.
    let mut eng = open_engine(&g, &w, 128, &recipe, &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    batch.submit(req(&p0, 4), Box::new(|e| !matches!(e, Event::Token(_))));
    let abort_rx = record(&mut batch, &p1, 3);
    while batch.step().unwrap() {}
    assert_eq!(
        collect_ids(&abort_rx.try_iter().collect::<Vec<_>>()),
        cold[1]
    );
}
