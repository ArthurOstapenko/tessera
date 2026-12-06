//! Two engines as ranks against one engine alone.

use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{
    collect_ids, float_weights, host_settings, loopback_links, req, row, two_place,
};
use tessera_engine::{Asks, Batch, Engine, Event, Fair, PleConfig, PleRowFormat, PleStore, Sink};
use tessera_graph::Graph;
use tessera_lower::{Recipe, Settings, kept};
use tessera_models::decoder::{Config, stepper};
use tessera_models::mla;
use tessera_models::shared::Swiglu;
use tessera_run::Profile;
use tessera_trace::Norm;

/// A faux-weight engine, a rank over `links` if any.
fn opened_with(
    graph: fn() -> Graph,
    links: Option<[Sockets; 2]>,
    cfg: (&Recipe, &Settings),
    context: usize,
    moe_tp: bool,
) -> Engine {
    let g = graph();
    let stored = float_weights(&g, 3);
    let mut engine = match links {
        Some([sums, control]) => {
            let control: Box<dyn Transport> = Box::new(control);
            Engine::open_ranked(g, context, cfg, two_place(moe_tp), sums, control).unwrap()
        }
        None => Engine::open(g, context, cfg.0, cfg.1).unwrap(),
    };
    engine.load(&stored).unwrap();
    engine
}

fn opened(
    graph: fn() -> Graph,
    links: Option<[Sockets; 2]>,
    recipe: &Recipe,
    context: usize,
    moe_tp: bool,
) -> Engine {
    let settings = Settings {
        profile: Some(1),
        ..host_settings()
    };
    opened_with(graph, links, (recipe, &settings), context, moe_tp)
}

/// Runs `body` on a two-rank leader and matching single engine.
fn with_ranks(
    graph: fn() -> Graph,
    recipe: &Recipe,
    context: usize,
    moe_tp: bool,
    tune: impl Fn(&mut Engine) + Send + Clone + 'static,
    body: impl FnOnce(&mut Engine, &mut Engine),
) -> Engine {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let theirs = recipe.clone();
    let tune_f = tune.clone();
    let follower = std::thread::spawn(move || {
        let mut e = opened(graph, Some([s1, c1]), &theirs, context, moe_tp);
        tune_f(&mut e);
        e.follow().unwrap();
    });
    let mut lead = opened(graph, Some([s0, c0]), recipe, context, moe_tp);
    tune(&mut lead);
    let mut alone = opened(graph, None, recipe, context, false);
    body(&mut lead, &mut alone);
    lead.dismiss().unwrap();
    follower.join().unwrap();
    lead
}

fn qwen3() -> Graph {
    stepper::<Norm, Swiglu>(&Config::qwen3_small())
}

fn glm53() -> Graph {
    mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small())
}

fn wide_glm53_cfg() -> mla::Config {
    let mut c = mla::Config::glm53_small();
    c.stack.ffn = 512;
    c
}

fn wide_glm53() -> Graph {
    mla::stepper::<mla::RotatedMoe>(&wide_glm53_cfg())
}

fn wide_glm53_ple() -> Graph {
    mla::stepper_host_embed::<mla::RotatedMoe>(&wide_glm53_cfg())
}

const MODELS: [(fn() -> Graph, bool); 3] = [(qwen3, false), (glm53, false), (wide_glm53, true)];

/// Rank 0 leads, rank 1 follows on a thread.
fn agree(graph: fn() -> Graph, moe_tp: bool) {
    let lead = with_ranks(
        graph,
        &Recipe::default(),
        16,
        moe_tp,
        |_| {},
        |lead, alone| {
            for rows in [
                vec![row(1, 5, 0), row(1, 7, 1), row(0, 9, 0)],
                vec![row(0, 4, 1), row(1, 3, 2)],
            ] {
                assert_eq!(lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
                assert_eq!(lead.last(&rows).unwrap(), alone.last(&rows).unwrap());
            }
            assert!(lead.kernels().contains_key("all_reduce"));
        },
    );
    let ranks = lead.ranks().unwrap();
    let reduced = |p: &Option<Profile>| {
        p.as_ref()
            .is_some_and(|p| p.spent.contains_key("all_reduce: wait"))
    };
    assert!(ranks.profiles.len() == 2 && ranks.profiles.iter().all(reduced));
}

#[test]
fn ranks_match_one() {
    for (graph, moe_tp) in MODELS {
        agree(graph, moe_tp);
    }
}

/// Answers to a prompt, then two that continue it.
fn continued(engine: &mut Engine) -> Vec<Vec<u32>> {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    batch.budget(1);
    let base: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % 32).collect();
    let later = [
        [&base[..18], &[1, 2]].concat(),
        [&base[..17], &[5]].concat(),
    ];
    let mut answers = Vec::new();
    for round in [vec![base.clone()], later.to_vec()] {
        let taken: Vec<_> = round
            .into_iter()
            .map(|tokens| {
                let (tx, rx) = std::sync::mpsc::channel();
                batch.submit(req(&tokens, 3), Box::new(move |e| tx.send(e).is_ok()));
                rx
            })
            .collect();
        while batch.step().unwrap() {}
        answers.extend(
            taken
                .into_iter()
                .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>())),
        );
    }
    answers
}

#[test]
fn ranks_share_pages() {
    let recipe = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let graph = || stepper::<Norm, Swiglu>(&Config::toy(2, 64));
    with_ranks(
        graph,
        &recipe,
        64,
        false,
        |_| {},
        |lead, alone| {
            assert_eq!(continued(lead), continued(alone));
        },
    );
}

/// Runs two-rank prefill (`split`, `own`, or both) against one rank.
fn agree_mode(graph: fn() -> Graph, moe_tp: bool, split: Option<usize>, own: Option<usize>) {
    let tune = move |e: &mut Engine| {
        if let Some(n) = split {
            e.set_split_rows(n);
        }
        if let Some(n) = own {
            e.set_own_rows(n);
        }
    };
    with_ranks(
        graph,
        &Recipe::default(),
        16,
        moe_tp,
        tune,
        |lead, alone| {
            let first = vec![row(0, 5, 0), row(0, 7, 1), row(0, 9, 2), row(0, 2, 3)];
            let second = vec![row(1, 3, 0), row(1, 8, 1), row(0, 4, 4), row(0, 6, 5)];
            if split.is_some() && own.is_some() {
                assert_eq!(lead.step(&first).unwrap(), alone.step(&first).unwrap());
            } else {
                for rows in [&first, &second] {
                    assert_eq!(lead.step(rows).unwrap(), alone.step(rows).unwrap());
                    assert_eq!(lead.last(rows).unwrap(), alone.last(rows).unwrap());
                }
            }
            let kernels = lead.kernels();
            if split.is_some() {
                assert!(
                    kernels.get("slice_u32").copied().unwrap_or(0) >= 2,
                    "got: {kernels:?}"
                );
                if own.is_none() {
                    assert!(kernels.contains_key("all_reduce"), "missing all_reduce");
                }
            }
            if own.is_some() {
                assert!(
                    kernels.contains_key("reduce_scatter"),
                    "missing RS: {kernels:?}"
                );
                assert!(
                    kernels.contains_key("gather_rows"),
                    "missing GR: {kernels:?}"
                );
                if split.is_none() {
                    // Odd batches and 1-row decode use all_reduce.
                    let odd = [
                        row(0, 1, 6),
                        row(0, 2, 7),
                        row(0, 3, 8),
                        row(0, 4, 9),
                        row(0, 5, 10),
                    ];
                    assert_eq!(lead.step(&odd).unwrap(), alone.step(&odd).unwrap());
                    assert!(lead.kernels().contains_key("all_reduce"));
                }
                let decode = [row(0, 1, if split.is_some() { 4 } else { 11 })];
                assert_eq!(lead.step(&decode).unwrap(), alone.step(&decode).unwrap());
                assert!(lead.kernels().contains_key("all_reduce"));
            }
        },
    );
}

#[test]
fn split_batch_matches_one() {
    for (graph, moe_tp) in MODELS {
        agree_mode(graph, moe_tp, Some(4), None);
    }
}

#[test]
fn split_owned_matches_one() {
    for (graph, moe_tp) in MODELS {
        agree_mode(graph, moe_tp, Some(4), Some(2));
    }
}

#[test]
fn zigzag_matches_one() {
    let raw: Vec<u8> = (0..64 * 128)
        .flat_map(|i| (((i as f32) * 0.013).sin() * 0.25).to_le_bytes())
        .collect();
    let path = tessera_testkit::stage("zigzag-ple.f32", &raw);
    let ple = PleConfig::direct(path, 0, PleRowFormat::F32, 64, 128, 16);
    for (graph, host) in [(wide_glm53 as fn() -> _, None), (wide_glm53_ple, Some(ple))] {
        let cfg = host.clone();
        let tune = move |e: &mut Engine| {
            e.set_split_rows(8);
            e.set_own_rows(4);
            if let Some(c) = &cfg {
                e.set_ple(PleStore::open(c.clone()).unwrap());
            }
        };
        with_ranks(graph, &Recipe::default(), 16, true, tune, |lead, alone| {
            if let Some(c) = &host {
                alone.set_ple(PleStore::open(c.clone()).unwrap());
            }
            // 8 rows activate zigzag across both halves and ranks.
            let first: Vec<_> = (0..8).map(|i| row(0, (i * 3 + 1) % 32, i)).collect();
            lead.fill(&first).unwrap();
            alone.fill(&first).unwrap();
            // 13 rows pad to 16 and remap every pick.
            let next: Vec<_> = (0..13).map(|i| row(1, (i * 5 + 2) % 32, i)).collect();
            assert_eq!(lead.step(&next).unwrap(), alone.step(&next).unwrap());
            let decode = [row(0, 7, 8)];
            assert_eq!(lead.last(&decode).unwrap(), alone.last(&decode).unwrap());
        });
    }
}

#[test]
fn own_rows_matches_one() {
    for (graph, moe_tp) in MODELS {
        agree_mode(graph, moe_tp, None, Some(4));
    }
    agree_mode(
        || {
            let mut c = tessera_models::qwen4_exp::Config::tiny();
            c.ple = None;
            tessera_models::qwen4_exp::stepper::<tessera_models::qwen4_exp::Moe>(&c)
        },
        false,
        None,
        Some(4),
    );
    agree_mode(
        || {
            let mut c = tessera_models::ergo::Config::ergo_small();
            c.stack.ffn = 512;
            tessera_models::ergo::stepper(&c)
        },
        true,
        None,
        Some(4),
    );
}

#[test]
fn ready_waits_for_ranks() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    let recipe = Recipe::default();
    let graph = || stepper::<Norm, Swiglu>(&Config::toy(2, 16));
    let [[sums, others], [control, told]] = loopback_links();
    let done = Arc::new(AtomicBool::new(false));
    let theirs = Arc::clone(&done);
    let r = recipe.clone();
    let follower = std::thread::spawn(move || {
        let mut eng = opened(graph, Some([others, told]), &r, 16, false);
        std::thread::sleep(Duration::from_millis(80));
        theirs.store(true, Ordering::Release);
        eng.ready().unwrap();
        eng.follow().unwrap();
    });
    let mut lead = opened(graph, Some([sums, control]), &recipe, 16, false);
    lead.ready().unwrap();
    assert!(done.load(Ordering::Acquire));
    lead.dismiss().unwrap();
    follower.join().unwrap();

    // Follower drop fails the ready barrier instead of hanging.
    let [[s2, _], [c2, t2]] = loopback_links();
    drop(t2);
    let mut lead = opened(graph, Some([s2, c2]), &recipe, 16, false);
    assert!(lead.ready().is_err());
}

fn open_ranked_pair(settings: Settings) -> (Engine, std::thread::JoinHandle<()>) {
    let graph = || stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let [[s0, s1], [c0, c1]] = loopback_links();
    let f_settings = settings.clone();
    let follower = std::thread::spawn(move || {
        opened_with(
            graph,
            Some([s1, c1]),
            (&Recipe::default(), &f_settings),
            16,
            false,
        )
        .follow()
        .unwrap();
    });
    let lead = opened_with(
        graph,
        Some([s0, c0]),
        (&Recipe::default(), &settings),
        16,
        false,
    );
    (lead, follower)
}

#[test]
fn ranked_profile_survives_park() {
    let asks = Asks::default();
    let (send, got) = std::sync::mpsc::channel();
    let noop = || -> Sink { Box::new(|_| true) };
    let close = |mut eng: Engine, f: std::thread::JoinHandle<()>| {
        eng.dismiss().unwrap();
        f.join().unwrap();
    };
    let (mut eng1, f1) = open_ranked_pair(host_settings());
    eng1.profile_into(asks.clone(), Box::new(move |r| send.send(r).unwrap()));
    let check_seg = |launches| {
        let seg = got.try_recv().unwrap();
        assert_eq!((seg.launches, seg.profiles.len()), (launches, 2));
        assert!(seg.profiles.iter().all(Option::is_some));
    };
    let mut b1 = Batch::new(&mut eng1, Box::new(Fair));
    let ask = asks.hold();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    b1.submit(
        req(&[3, 9, 4], 4),
        Box::new(move |ev| {
            if matches!(ev, Event::Done(_)) {
                let _ = done_tx.send(());
            }
            true
        }),
    );
    assert!(b1.step().unwrap() && b1.busy() && got.try_recv().is_err());
    let parked = b1.park().unwrap();
    // Ranked park flushes pre-park segment across all ranks.
    check_seg(1);
    close(eng1, f1);

    // Resuming onto default-settings ranked engine keeps asks and sink.
    let (mut eng2, f2) = open_ranked_pair(host_settings());
    let mut b2 = Batch::resumed(&mut eng2, Box::new(Fair), parked);
    while b2.step().unwrap() {}
    done_rx.try_recv().unwrap();
    assert!(got.try_recv().is_err());
    drop(ask);
    assert!(!b2.step().unwrap());
    check_seg(3);

    // Resuming onto asks-configured ranked engine still restores original sink.
    let ask2 = asks.hold();
    b2.submit(req(&[3, 9, 4], 4), noop());
    assert!(b2.step().unwrap());
    let parked2 = b2.park().unwrap();
    assert_eq!(got.try_recv().unwrap().launches, 1);
    close(eng2, f2);

    let with_asks = Settings {
        asks: Some(asks.clone()),
        ..host_settings()
    };
    let (mut eng3, f3) = open_ranked_pair(with_asks);
    let mut b3 = Batch::resumed(&mut eng3, Box::new(Fair), parked2);
    while b3.step().unwrap() {}
    assert!(got.try_recv().is_err());
    drop(ask2);
    assert!(!b3.step().unwrap());
    check_seg(3);
    close(eng3, f3);
}

#[test]
fn stage_owned_budget() {
    use tessera_engine::{Memory, sizer};
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.layers = 2;
    cfg.stack.max_context = 4096;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let mut r = Recipe::default();
    r.shape.set("ranks:own_rows", 4).unwrap();
    // Sequential single-thread open of two ranks must not block.
    let open = |context, memory| {
        let guard = sizer::sizing();
        let [[s0, s1], [c0, c1]] = loopback_links();
        let s_cfg = Settings {
            memory,
            ..host_settings()
        };
        let _e0 = Engine::open_ranked(
            g.clone(),
            context,
            (&r, &s_cfg),
            two_place(false),
            s0,
            Box::new(c0),
        )
        .unwrap();
        let _e1 = Engine::open_ranked(
            g.clone(),
            context,
            (&r, &s_cfg),
            two_place(false),
            s1,
            Box::new(c1),
        )
        .unwrap();
        let s = guard.sized();
        (
            s.weights / 2,
            s.weights / 2 + s.kept / 2 + s.scratch / 2 + s.largest,
        )
    };
    let (staged, need_16) = open(16, Memory::Off);
    let (skipped, _) = open(16, Memory::Bytes(1));
    assert!(staged > skipped);
    // Exact 16-token threshold rejects 4096-token growth.
    let (mut lo, mut hi) = (0u64, need_16 + 64 * 1024 * 1024);
    assert_eq!(open(16, Memory::Bytes(hi)).0, staged);
    while hi - lo > 32 * 1024 {
        let mid = lo + (hi - lo) / 2;
        if open(16, Memory::Bytes(mid)).0 == staged {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    assert_eq!(open(16, Memory::Bytes(hi)).0, staged);
    assert_eq!(open(4096, Memory::Bytes(hi)).0, skipped);
    let tight = lo;
    assert_eq!(open(16, Memory::Bytes(tight)).0, skipped);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let stored = float_weights(&g, 5);
    let g1 = g.clone();
    let r1 = r.clone();
    let peer = std::thread::spawn(move || {
        let cfg = Settings {
            memory: Memory::Bytes(tight),
            ..host_settings()
        };
        let w1 = float_weights(&g1, 5);
        let mut e1 =
            Engine::open_ranked(g1, 16, (&r1, &cfg), two_place(false), s1, Box::new(c1)).unwrap();
        e1.ready().unwrap();
        e1.load(&w1).unwrap();
        e1.follow().unwrap();
    });
    let cfg0 = Settings {
        memory: Memory::Off,
        ..host_settings()
    };
    let mut e0 =
        Engine::open_ranked(g, 16, (&r, &cfg0), two_place(false), s0, Box::new(c0)).unwrap();
    e0.ready().unwrap();
    e0.load(&stored).unwrap();
    let rows: Vec<_> = (0..4u32).map(|p| row(0, p + 1, p)).collect();
    assert!(!e0.last_logits(&rows).unwrap().0.is_empty());
    e0.dismiss().unwrap();
    peer.join().unwrap();
}
