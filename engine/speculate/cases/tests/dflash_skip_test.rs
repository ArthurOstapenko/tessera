//! Integration tests for DFlash skip-drafting, tap alignment, and TP lockstep.

use tessera_engine::Prefix;
use tessera_engine::testing::{
    collect_ids, gen_ids, host_settings, loopback_links, open_target, req,
};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate::{BatchDFlash, Speculate};
use tessera_speculate_cases::testing::d2d::fast_skip_policy;
use tessera_speculate_cases::testing::{
    dflash2_cfg, open_dflash as open_dr, open_tp_pair, spec_events, target_spec,
};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;
#[test]
fn dflash_skip_resume() {
    let settings = host_settings();
    let mut t_cfg = Config::toy(1, 48);
    t_cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&t_cfg);
    let t_w = weights(&t_graph, &mut Noise(101));
    let s = &t_cfg.stack;
    let spec = target_spec(s.vocab, s.hidden, s.layers, t_cfg.tied);
    let mut win_cfg = dflash2_cfg(&spec, 48);
    win_cfg.sliding_window = Some(8);
    let long_p = [3u32, 9, 4, 11, 2, 7, 1, 5, 6, 8, 10, 3];
    let plain_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 48));
    let (plain_w, win_g) = (
        weights(&plain_g, &mut Noise(103)),
        dflash::stepper::<Norm>(&win_cfg),
    );
    let win_w = weights(&win_g, &mut Noise(107));
    for (dg, dw, prompt, exact_rows) in [
        (&plain_g, &plain_w, &[3u32, 9, 4, 11][..], true),
        (&win_g, &win_w, &long_p[..], false),
    ] {
        let mut ref_t = open_target(&t_graph, &t_w, 48, &settings);
        let want = gen_ids(&mut ref_t, req(prompt, 24));
        let mut target = open_target(&t_graph, &t_w, 48, &settings);
        let mut dr = open_dr(dg, dw, 48, &settings);
        let sl = fast_skip_policy(3, true);
        let (got, _) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr)
                .unwrap()
                .with_spec_len(sl)
                .generate(req(prompt, 24), e)
        });
        assert_eq!(collect_ids(&got), want);
        assert!((2..=11).contains(&dr.launches()), "{}", dr.launches());
        if exact_rows {
            let (tap_rows, max_end) = dr.tap_stats();
            assert!(tap_rows == max_end as u64 && max_end > prompt.len() + 4);
        }
    }
    let guided = || {
        let mut r = req(&[3u32, 9, 4, 11], 20);
        r.guide = Some(Box::new(Prefix(vec![1; 10])));
        r
    };
    let want_g = gen_ids(&mut open_target(&t_graph, &t_w, 48, &settings), guided());
    let (mut target, mut dr) = (
        open_target(&t_graph, &t_w, 48, &settings),
        open_dr(&plain_g, &plain_w, 48, &settings),
    );
    let sl = fast_skip_policy(3, true);
    let (got_g, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr)
            .unwrap()
            .with_spec_len(sl)
            .generate(guided(), e)
    });
    assert_eq!(collect_ids(&got_g), want_g);
}

#[test]
fn dflash_batch_skip() {
    let settings = host_settings();
    let mut cfg = Config::toy(2, 48);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec2 = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, 48));
    let (t_w, d_w) = (
        weights(&t_graph, &mut Noise(109)),
        weights(&d_graph, &mut Noise(113)),
    );
    let prompts: [(&[u32], usize); 2] = [(&[2, 6, 1, 4], 20), (&[7, 3, 5], 20)];
    let mut base = open_target(&t_graph, &t_w, 48, &settings);
    let wants: Vec<Vec<u32>> = prompts
        .iter()
        .map(|&(p, m)| gen_ids(&mut base, req(p, m)))
        .collect();
    let run_checked = |batch: &mut BatchDFlash<'_>, ps: &[(&[u32], usize)], ws: &[Vec<u32>]| {
        let rxs: Vec<_> = ps
            .iter()
            .map(|&(p, m)| {
                let (tx, rx) = std::sync::mpsc::channel();
                batch.submit(req(p, m), Box::new(move |e| tx.send(e).is_ok()));
                rx
            })
            .collect();
        while batch.step().unwrap() {}
        for (rx, want) in rxs.into_iter().zip(ws) {
            assert_eq!(&collect_ids(&rx.try_iter().collect::<Vec<_>>()), want);
        }
    };
    let mut base_c2 = 0u64;
    for (count, d_ctx) in [(1usize, 48usize), (2, 48), (1, 16)] {
        let d_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, d_ctx as u64));
        let d_w_cur = if d_ctx == 48 {
            d_w.clone()
        } else {
            weights(&d_g, &mut Noise(113))
        };
        let run_one = |allow_zero: bool| {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_dr(&d_g, &d_w_cur, d_ctx, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, allow_zero))
                .with_prefill_chunk(3);
            run_checked(&mut batch, &prompts[..count], &wants[..count]);
            dr.launches()
        };
        let (skip_n, base_n) = (run_one(true), run_one(false));
        if count == 2 {
            base_c2 = base_n;
        }
        let margin = if count == 1 { 4 } else { 2 };
        assert!(
            skip_n + margin <= base_n,
            "C={count} ctx={d_ctx}: {skip_n} vs {base_n}"
        );
    }
    let tp_run = |batched: bool| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (tg_f, dg_f, s_f) = (t_graph.clone(), d_graph.clone(), settings.clone());
        let h = std::thread::spawn(move || {
            let (mut te, mut dr) =
                open_tp_pair((&tg_f, 109), (&dg_f, 113), &s_f, (Box::new(s1), c1));
            if batched {
                BatchDFlash::new(&mut te, &mut dr)
                    .unwrap()
                    .with_spec_len(fast_skip_policy(3, true))
                    .follow()
                    .unwrap();
            } else {
                Speculate::new(&mut te, &mut dr).unwrap().follow().unwrap();
            }
        });
        let (mut te, mut dr) = open_tp_pair(
            (&t_graph, 109),
            (&d_graph, 113),
            &settings,
            (Box::new(s0), c0),
        );
        if batched {
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true));
            run_checked(&mut batch, &prompts, &wants);
            assert!(
                dr.launches() + 2 <= base_c2,
                "TP: {} vs {base_c2}",
                dr.launches()
            );
        } else {
            let mut spec = Speculate::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true));
            for ((p, m), want) in prompts.iter().zip(&wants) {
                let (got, _) = spec_events(|e| spec.generate(req(p, *m), e));
                assert_eq!(&collect_ids(&got), want);
            }
        }
        te.dismiss().unwrap();
        h.join().unwrap();
    };
    tp_run(true);
    tp_run(false);
}

#[test]
fn dflash_gumbel_coupled() {
    tessera_speculate_cases::testing::run_gumbel_checks();
}

#[test]
fn dflash_staged_d2d_parity() {
    tessera_speculate_cases::testing::d2d::dflash_staged_d2d_parity();
}

#[test]
fn dflash_online_ttt() {
    tessera_speculate_cases::testing::run_ttt_checks();
}

#[test]
fn dflash_adaptive_no_drift() {
    tessera_speculate_cases::testing::drift::kimi_prose_calibration();
    tessera_speculate_cases::testing::drift::kimi_concave_no_drift();
}

#[test]
fn sampling_think_phase() {
    tessera_speculate_cases::testing::sampling::run_sampling_checks();
}

#[test]
fn dflash_beam_tree() {
    tessera_speculate_cases::testing::run_beam_checks();
}

#[test]
fn spec_len_dual() {
    tessera_speculate_cases::testing::run_spec_len_checks();
}

/// Speculative commits count emitted tokens on rank 0 only.
#[test]
fn dflash_commit_metrics() {
    use tessera_engine_hooks::sample::commit_tokens;
    use tessera_engine_hooks::{Reason, Request, Sink};
    use tessera_engine_settings::metrics::MADE;
    let r = Request {
        tokens: vec![1, 2],
        max_tokens: 10,
        stop: vec![99],
        ..Request::default()
    };
    let before = MADE.get();
    let (mut emitted, mut cancelled) = (0, false);
    let mut follower: Option<Sink> = None;
    let _ = commit_tokens(
        &r,
        &mut emitted,
        &mut cancelled,
        &mut follower,
        &[10, 11],
        &[None, None],
        (4, 16),
    );
    assert_eq!(MADE.get(), before);

    let (mut emitted, mut cancelled) = (0, false);
    let mut lead: Option<Sink> = Some(Box::new(|_| true));
    let (done, sent) = commit_tokens(
        &r,
        &mut emitted,
        &mut cancelled,
        &mut lead,
        &[10, 11, 99, 12],
        &[None, None, None, None],
        (6, 16),
    );
    assert_eq!((done, sent), (Some(Reason::Stop), 2));
    assert_eq!(MADE.get(), before + 2);
}

/// `BatchDFlash` updates request token and slot metrics.
#[test]
fn dflash_request_metrics() {
    use tessera_engine_settings::metrics::{MADE, PROMPT, RUNNING, WAITING};
    let settings = host_settings();
    let mut cfg = Config::toy(1, 32);
    cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let t_w = weights(&t_graph, &mut Noise(307));
    let s = &cfg.stack;
    let spec = target_spec(s.vocab, s.hidden, s.layers, cfg.tied);
    let d_cfg = dflash2_cfg(&spec, 32);
    let d_graph = dflash::stepper::<Norm>(&d_cfg);
    let d_w = weights(&d_graph, &mut Noise(311));
    let mut te = open_target(&t_graph, &t_w, 32, &settings);
    let mut dr = open_dr(&d_graph, &d_w, 32, &settings);
    let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
    let (prompt_before, made_before) = (PROMPT.get(), MADE.get());
    let (p0, p1) = ([1u32, 2, 3, 4], [5u32, 6, 7]);
    let (tx0, rx0) = std::sync::mpsc::channel();
    let (tx1, rx1) = std::sync::mpsc::channel();
    batch.submit(req(&p0, 6), Box::new(move |e| tx0.send(e).is_ok()));
    batch.submit(req(&p1, 4), Box::new(move |e| tx1.send(e).is_ok()));
    assert!(batch.step().unwrap());
    assert_eq!((RUNNING.get(), WAITING.get()), (1, 1));
    while batch.step().unwrap() {}
    let got0 = collect_ids(&rx0.try_iter().collect::<Vec<_>>());
    let got1 = collect_ids(&rx1.try_iter().collect::<Vec<_>>());
    assert_eq!((got0.len(), got1.len()), (6, 4));
    assert_eq!(PROMPT.get() - prompt_before, (p0.len() + p1.len()) as u64);
    assert_eq!(MADE.get() - made_before, (got0.len() + got1.len()) as u64);
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 0));
}

/// Single-slot `Speculate` counts accepted prompts and running gauge.
#[test]
fn dflash_single_metrics() {
    use tessera_engine::Event;
    use tessera_engine_settings::metrics::{MADE, PROMPT, RUNNING, WAITING};
    let settings = host_settings();
    let mut cfg = Config::toy(1, 32);
    cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let t_w = weights(&t_graph, &mut Noise(331));
    let s = &cfg.stack;
    let spec_t = target_spec(s.vocab, s.hidden, s.layers, cfg.tied);
    let d_graph = dflash::stepper::<Norm>(&dflash2_cfg(&spec_t, 32));
    let d_w = weights(&d_graph, &mut Noise(337));
    let mut te = open_target(&t_graph, &t_w, 32, &settings);
    let mut dr = open_dr(&d_graph, &d_w, 32, &settings);
    let mut spec = Speculate::new(&mut te, &mut dr).unwrap();
    let (p0, m0) = (PROMPT.get(), MADE.get());
    let mut seen_gauges = Vec::new();
    let mut emit = |ev| {
        if matches!(ev, Event::Token(_)) {
            seen_gauges.push((RUNNING.get(), WAITING.get()));
        }
        true
    };
    let stats = spec.generate(req(&[1, 2, 3, 4], 6), &mut emit).unwrap();
    assert_eq!(stats.emitted, 6);
    assert_eq!(seen_gauges, vec![(1, 0); 6]);
    assert_eq!((PROMPT.get() - p0, MADE.get() - m0), (4, 6));
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 0));

    // Rejected requests leave request metrics untouched.
    let (p1, m1) = (PROMPT.get(), MADE.get());
    let _ = spec.generate(req(&[], 4), &mut |_| true).unwrap();
    let _ = spec.generate(req(&[1, 2], 0), &mut |_| true).unwrap();
    assert_eq!((PROMPT.get(), MADE.get(), RUNNING.get()), (p1, m1, 0));
}

/// Plain `Batch` preemption keeps paused requests counted in `WAITING`.
#[test]
fn dflash_preempt_metrics() {
    use tessera_engine::{Batch, Engine, Event, Fair, Recipe, Settings, Weight};
    use tessera_engine_settings::metrics::{RUNNING, WAITING};
    use tessera_lower::kept;
    use tessera_models::mla;
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.max_context = 32;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let ws: Vec<_> = weights(&g, &mut Noise(11))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let recipe = Recipe {
        kept: &kept::PAGED16,
        kept_rows: Some(32),
        ..Recipe::default()
    };
    let mut eng = Engine::open(g, 32, &recipe, &Settings::default()).unwrap();
    eng.load(&ws).unwrap();
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    let prompts: [&[u32]; 4] = [
        &[1, 4, 7, 2, 5, 8, 3, 6, 9, 10],
        &[11, 2, 6, 10, 3, 7, 1, 5, 9, 4],
        &[8, 12, 3, 5, 1, 9, 4, 6, 2, 7],
        &[6, 3, 13, 4, 8, 2, 10, 1, 7, 5],
    ];
    let done = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for p in prompts {
        let d = done.clone();
        batch.submit(
            req(p, 8),
            Box::new(move |ev| {
                if matches!(ev, Event::Done(_)) {
                    d.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                true
            }),
        );
    }
    let mut saw_preempt_wait = false;
    while batch.step().unwrap() {
        let unfinished = prompts.len() - done.load(std::sync::atomic::Ordering::Relaxed);
        let (r, w) = (RUNNING.get() as usize, WAITING.get() as usize);
        assert_eq!(r + w, unfinished, "lost or double-counted request");
        if r > 0 && w > 0 {
            saw_preempt_wait = true;
        }
    }
    assert!(saw_preempt_wait, "expected preemption into waiting gauge");
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 0));
}

/// Concurrent plain `Batch` and single-slot `Speculate` isolate request gauges.
#[test]
fn dflash_overlap_metrics() {
    use tessera_engine::{Batch, Event, Fair};
    use tessera_engine_settings::metrics::{RUNNING, WAITING};
    let settings = host_settings();
    let mut cfg = Config::toy(1, 32);
    cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let t_w = weights(&t_graph, &mut Noise(307));
    let s = &cfg.stack;
    let spec_t = target_spec(s.vocab, s.hidden, s.layers, cfg.tied);
    let d_graph = dflash::stepper::<Norm>(&dflash2_cfg(&spec_t, 32));
    let d_w = weights(&d_graph, &mut Noise(311));
    let mut te = open_target(&t_graph, &t_w, 32, &settings);
    let mut dr = open_dr(&d_graph, &d_w, 32, &settings);
    let mut spec = Speculate::new(&mut te, &mut dr).unwrap();
    let mut other = open_target(&t_graph, &weights(&t_graph, &mut Noise(317)), 32, &settings);
    let mut batch = Batch::new(&mut other, Box::new(Fair));
    let mut samples = Vec::new();
    let mut emit = |ev| {
        if matches!(ev, Event::Token(_)) {
            if samples.is_empty() {
                assert!(!batch.step().unwrap());
            }
            samples.push((RUNNING.get(), WAITING.get()));
        }
        true
    };
    let stats = spec.generate(req(&[1, 2, 3, 4], 6), &mut emit).unwrap();
    assert_eq!(stats.emitted, 6);
    assert_eq!(samples, vec![(1, 0); 6]);
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 0));

    // Parking keeps queued requests counted until the parked batch drops.
    batch.submit(req(&[1, 2], 4), Box::new(|_| true));
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 1));
    let parked = batch.park().unwrap();
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 1));
    drop(parked);
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 0));
}

#[test]
fn host_embed_tp_dual() {
    tessera_speculate_cases::testing::ple::host_embed_tp_dual();
}

#[test]
fn host_embed_gpu_variants() {
    tessera_speculate_cases::testing::ple::host_embed_gpu_variants();
}
