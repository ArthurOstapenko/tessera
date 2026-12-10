//! Multi-slot DFlash batching, prefix reuse, and sampling tests.

use super::*;

#[test]
fn dflash_sampling_seeded() {
    let toy = Toy::new(toy_pair(2, 24, None), 24, (113, 127));
    let prompt = [2u32, 5, 1, 4, 3];
    let greedy = toy.solo(&[(&prompt, 8)]).pop().unwrap();
    let solo_events = |r| {
        let (mut te, mut dr) = (toy.target(), toy.drafter());
        spec_events(|e| {
            tessera_speculate::Speculate::new(&mut te, &mut dr)
                .unwrap()
                .generate(r, e)
        })
        .0
    };
    let ask = |sampling| Request {
        sampling,
        ..req(&prompt, 8)
    };
    let top1 = tessera_engine::Sampling {
        temperature: 0.9,
        top_k: 1,
        seed: Some(7),
        ..Default::default()
    };
    assert_eq!(collect_ids(&solo_events(ask(top1))), greedy);
    let sampled = tessera_engine::Sampling {
        temperature: 1.5,
        top_p: 0.95,
        seed: Some(42),
        ..Default::default()
    };
    let a = collect_ids(&solo_events(ask(sampled)));
    assert_eq!(a, collect_ids(&solo_events(ask(sampled))));
    assert_eq!(a.len(), 8);
    // BatchDFlash with 2-rank TP agrees with single-rank sampled output.
    let evs = solo_events(Request {
        logprobs: Some(3),
        ..req(&prompt, 4)
    });
    assert_eq!(
        evs.iter()
            .filter(|e| matches!(e, tessera_engine::Event::Logprob(lp) if lp.top.len() == 3))
            .count(),
        4
    );
    let lead = |batch: &mut BatchDFlash<'_>| ids_of(&run_all(batch, vec![ask(sampled)]));
    assert_eq!(with_tp_batch(&toy, None, lead), [a]);
}

/// Batched DFlash forces close at the budget, then bans stops.
#[test]
fn dflash_holds_think_limit() {
    let toy = Toy::new(toy_pair(2, 24, None), 24, (131, 137));
    let ask = |think, stop: &[u32]| Request {
        think,
        stop: stop.to_vec(),
        ..req(&[2, 5, 1, 4, 3], 8)
    };
    let mut base = toy.target();
    let plain = gen_ids(&mut base, ask(None, &[]));
    let close = u32::from(plain[2] == 0);
    let think = Some(ThinkLimit {
        open: tessera_engine::TokenSeq::one(plain[0]),
        close: tessera_engine::TokenSeq::one(close),
        budget: 2,
        inside: true,
    });
    let stop = [gen_ids(&mut base, ask(think, &[]))[3]];
    let want = gen_ids(&mut base, ask(think, &stop));
    assert_eq!(want[..3], [plain[0], plain[1], close]);
    assert!(
        want[3] != stop[0] && !want[3..].contains(&plain[0]),
        "{want:?}"
    );
    let got = toy.run(toy.target(), None, vec![ask(think, &stop), ask(None, &[])]);
    assert_eq!(got, [want, plain]);
}

#[test]
fn batch_dflash_packs_prefill() {
    let toy = Toy::new(toy_pair(2, 32, None), 32, (131, 137));
    let p_long: Vec<u32> = (0..18).map(|i| (i % 7) + 1).collect();
    let p_short: Vec<u32> = vec![3, 5, 2];
    let p_mid: Vec<u32> = vec![4, 1, 6, 2, 7];

    let step_once = |items| {
        toy.with_batch(toy.target(), Some(10), |b| stepped(b, items))
            .0
    };

    // Two short prompts pack into one prefill step.
    let pair: &[(&[u32], usize)] = &[(&p_mid, 4), (&p_short, 4)];
    let (steps, first, got) = step_once(pair);
    assert!(steps > 1 && !first[0].is_empty() && !first[1].is_empty());
    assert_eq!(got, toy.solo(pair));

    // Short prompt finishes prefill ahead of a queued long prompt.
    let mixed: &[(&[u32], usize)] = &[(&p_long, 4), (&p_short, 4)];
    let (steps, first, got) = step_once(mixed);
    assert!(steps > 1 && first[0].is_empty() && !first[1].is_empty());
    assert_eq!(got, toy.solo(mixed));

    // Sampled multi-lane prefill packs cleanly and matches 2-rank TP.
    let sampled = tessera_engine::Sampling {
        temperature: 1.2,
        top_p: 0.9,
        seed: Some(99),
        ..Default::default()
    };
    let reqs = || {
        let reqs = asks(pair).into_iter().map(|r| Request {
            sampling: sampled,
            ..r
        });
        reqs.collect::<Vec<_>>()
    };
    let want_sampled = toy.run(toy.target(), Some(10), reqs());
    let got_tp = with_tp_batch(&toy, Some(10), |b| ids_of(&run_all(b, reqs())));
    assert_eq!(got_tp, want_sampled);
}

#[test]
fn batch_dflash2_and_kfly() {
    let mut cfg = Config::toy(2, 32);
    cfg.stack.taps = vec![1, 2];
    let spec = target_spec(
        cfg.stack.vocab,
        cfg.stack.hidden,
        cfg.stack.layers,
        cfg.tied,
    );
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let prompts: &[(&[u32], usize)] = &[(&[2, 5, 1, 7], 8), (&[4, 2, 6, 3], 8)];
    let conv = Some(dflash::ConvConfig {
        taps: 2,
        group_size: 4,
    });

    let mut d2 = dflash::Config::toy(&spec, 4, 0, 2, 32);
    d2.conv = conv;
    d2.selector = Some(dflash::SelectorConfig {
        rank: 4,
        top_k: 3,
        svd_rank: None,
    });
    let mut d3 = dflash::Config::toy(&spec, 4, 0, 2, 32);
    d3.conv = conv;
    d3.bridge = Some(dflash::BridgeConfig {
        code_size: 4,
        rank: 4,
        top_k: 3,
        eps: 1e-6,
    });

    let mut d4 = dflash::Config::toy(&spec, 4, 0, 2, 32);
    d4.sample_from_anchor = true;
    d4.markov = Some(dflash::MarkovConfig {
        rank: 4,
        confidence: Some(true),
    });

    for (label, d_cfg, seed) in [("dflash2", d2, 163), ("kfly", d3, 167), ("dspark", d4, 173)] {
        let graphs = (t_graph.clone(), dflash::stepper::<Norm>(&d_cfg));
        let mut toy = Toy::new(graphs, 32, (157, seed));
        for settings in runs() {
            toy.s = settings;
            let mut solo_launches = 0u64;
            let mut want = Vec::with_capacity(prompts.len());
            for &(p, max) in prompts {
                let (mut te, mut dr) = (toy.target(), toy.drafter());
                let (ev, _) = spec_events(|e| {
                    Speculate::new(&mut te, &mut dr)
                        .unwrap()
                        .generate(req(p, max), e)
                });
                solo_launches += dr.launches();
                want.push(collect_ids(&ev));
            }
            let run = |b: &mut BatchDFlash<'_>| ids_of(&run_all(b, asks(prompts)));
            let (got, dr) = toy.with_batch(toy.target(), None, run);
            assert_eq!(got, want, "{label}");
            assert!(
                dr.launches() < solo_launches,
                "{label}: batched launches {} should be fewer than solo sum {solo_launches}",
                dr.launches()
            );
        }
    }
}

/// Stateful target and DFlash drafter graphs without PLE.
fn stateful_pair(seqs: u64, ctx: u64) -> (tessera_graph::Graph, tessera_graph::Graph) {
    use tessera_engine::qwen4_exp::{self, Moe};
    let mut cfg = qwen4_exp::Config::tiny();
    cfg.ple = None;
    (cfg.stack.max_seqs, cfg.stack.max_context) = (seqs, ctx);
    let spec = target_spec(
        cfg.stack.vocab,
        cfg.stack.hidden,
        cfg.stack.layers,
        cfg.tied,
    );
    let d_cfg = dflash::Config::toy(&spec, 4, 0, seqs, ctx);
    cfg.stack.taps = d_cfg.tap_layers();
    (
        qwen4_exp::stepper::<Moe>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    )
}

/// Stateful `BatchDFlash` without PLE matches greedy and exact-tail reuse.
#[test]
fn stateful_exact_reuse() {
    use tessera_engine::{Batch, Fair};

    let toy = Toy::new(stateful_pair(4, 32), 32, (173, 179));
    let plain_one = |p: &[u32], max: usize| {
        let mut e = toy.target();
        let mut b = Batch::new(&mut e, Box::new(Fair));
        let (tx, rx) = sink();
        b.submit(req(p, max), tx);
        while b.step().unwrap() {}
        collect_ids(&rx.try_iter().collect::<Vec<_>>())
    };
    let prompts: &[(&[u32], usize)] = &[(&[1, 3, 5, 2], 7), (&[4, 9, 2, 6, 1], 9), (&[7, 2, 8], 6)];
    let want: Vec<Vec<u32>> = prompts.iter().map(|&(p, m)| plain_one(p, m)).collect();
    for paged in [false, true] {
        let recipe = paged_recipe(paged);
        for slice in [&prompts[..1], prompts] {
            let got = toy.run(toy.engine(&recipe), Some(3), asks(slice));
            assert_eq!(got, want[..slice.len()]);
        }
        let te = toy.engine(&recipe);
        assert!(te.stateful() && te.exact_tail_reusable());
        toy.with_batch(te, Some(6), |batch| {
            batch.reuse();
            let base = [1u32, 3, 5, 2, 7];
            let (ids1, kept1) = run_reuse_seq(batch, &[(&base, 4)]);
            let longer = [&base[..], &ids1[0][..], &[9]].concat();
            let diverged = [1, 3, 11, 2, 7];
            let (ids2, kept2) = run_reuse_seq(batch, &[(&longer, 4), (&diverged, 4)]);
            assert_eq!((kept1[0], kept2[1]), (0, 0));
            assert!(kept2[0] >= base.len() + ids1[0].len() - 1);
            assert_eq!(ids1[0], plain_one(&base, 4));
            assert_eq!(ids2[0], plain_one(&longer, 4));
            assert_eq!(ids2[1], plain_one(&diverged, 4));

            // Multi-chunk prefill saves rolling boundaries preserved across queries.
            let doc: Vec<u32> = (0..13).map(|i| (i % 7) + 1).collect();
            let queries = [
                ([&doc[..], &[4, 5]].concat(), 0),
                ([&doc[..], &[6, 7]].concat(), 12),
                ([&doc[..], &[8, 2]].concat(), 12),
                ([&doc[..7], &[9, 8, 7]].concat(), 6),
            ];
            for (q, kept) in queries {
                let (r, k) = run_reuse_seq(batch, &[(&q, 4)]);
                assert_eq!((k[0], &r[0]), (kept, &plain_one(&q, 4)));
            }
        });
    }
}

/// Sampled stateful `BatchDFlash` preserves the 64-token tail split.
#[test]
fn sampled_tail_split() {
    let toy = Toy::new(stateful_pair(2, 600), 600, (181, 191));
    let base: Vec<u32> = (0..520).map(|i| ((i % 7) + 1) as u32).collect();
    let mut q2 = base.clone();
    q2[480] = 9;
    let mut q3 = base.clone();
    q3[470] = 10;
    let got = toy.with_batch(toy.target(), Some(512), |batch| {
        batch.reuse();
        let mut kept = |toks: &[u32]| {
            let mut r = req(toks, 2);
            (r.sampling.temperature, r.sampling.seed) = (0.8, Some(11));
            kept_steps(batch, r).0
        };
        [kept(&base), kept(&q2), kept(&q3)]
    });
    assert_eq!(got.0, [0, 456, 456]);
}

/// Short continuations skip the tail split in one pass.
#[test]
fn warm_skips_tail_split() {
    let toy = Toy::new(stateful_pair(2, 1400), 1400, (183, 193));
    let runs = toy.with_batch(toy.target(), Some(1024), |batch| {
        batch.reuse();
        let mut run = |n: usize| {
            let toks: Vec<u32> = (0..n).map(|i| ((i % 7) + 1) as u32).collect();
            kept_steps(batch, req(&toks, 1))
        };
        [run(600), run(700), run(780), run(1300)]
    });
    let [(k1, s1), (k2, s2), (k3, s3), (k4, s4)] = runs.0;
    assert_eq!((k1, k2, k3, k4), (0, 600, 700, 780));
    assert_eq!((s2 + 1, s3, s4), (s1, s2, s1));
}

/// A follower whose kept pool picks another slot fails.
#[test]
fn dflash_follower_slot_err() {
    use tessera_speculate::dfly_host::SlotDraft;
    let toy = Toy::new(toy_pair(2, 24, None), 24, (71, 73));
    let (res, _) = toy.with_batch(toy.target(), None, |batch| {
        batch.reuse();
        batch.submit(req(&[1, 3, 5], 4), Box::new(|_| true));
        // Rank 0 holds one slot. The follower picks the other.
        let admitted = SlotDraft::admit_local(batch, false);
        SlotDraft::admit(batch, admitted, true)
    });
    assert!(
        matches!(res, Err(tessera_engine::Error::RowPlace)),
        "{res:?}"
    );
}

/// A cold follower under a warm rank 0 fails.
#[test]
fn dflash_follower_skip_err() {
    use tessera_speculate::dfly_host::SlotDraft;
    let toy = Toy::new(toy_pair(2, 24, None), 24, (71, 73));
    let (mut te, mut dr) = (toy.target(), toy.drafter());
    let mut follower = BatchDFlash::new(&mut te, &mut dr).unwrap();
    follower.reuse();
    let (res, _) = toy.with_batch(toy.target(), None, |lead| {
        lead.reuse();
        kept_steps(lead, req(&[1, 3, 5, 2, 4, 6, 1, 2], 2));
        lead.submit(req(&[1, 3, 5, 2, 4, 6, 1, 2, 7, 3], 2), Box::new(|_| true));
        let admitted = SlotDraft::admit_local(lead, false);
        SlotDraft::admit(&mut follower, admitted, true)
    });
    assert!(
        matches!(res, Err(tessera_engine::Error::RowPlace)),
        "{res:?}"
    );
}

#[test]
fn batch_dflash_knobs() {
    let mut toy = Toy::new(toy_pair(2, 32, None), 32, (83, 89));
    toy.s = Settings::default();
    let prompts: &[(&[u32], usize)] = &[(&[2, 5, 1, 7, 3, 4, 6], 6), (&[4, 2, 6], 5)];
    let run = |shape: &[&str], chunk: Option<usize>| {
        let mut recipe = paged_recipe(true);
        for flag in shape {
            recipe.shape.parse(flag).unwrap();
        }
        let (mut te, mut dr) = (toy.engine(&recipe), toy.drafter());
        let knob = te.knob_reader();
        let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap().with_knobs(knob);
        if let Some(rows) = chunk {
            batch = batch.with_prefill_chunk(rows);
        }
        let (steps, _, ids) = stepped(&mut batch, prompts);
        (steps, ids)
    };
    let (steps, want) = run(&[], None);
    // Two prompt rows a step: more steps, the same tokens.
    let (chunked, got) = run(&["batch:rows=2"], None);
    assert!(chunked > steps && got == want, "{chunked} vs {steps}");
    // `--max-batch-rows` goes after the knobs and wins.
    assert_eq!(run(&["batch:rows=2"], Some(2048)), (steps, want.clone()));
    let pool = [
        "kv:grow_percent=150",
        "kv:keep_percent=1000",
        "spec:headroom_rows=0",
    ];
    assert_eq!(run(&pool, None).1, want);
}

#[test]
fn sliding_window_matches_solo() {
    let toy = Toy::new(toy_pair(2, 48, Some(6)), 48, (157, 163));
    let p1: Vec<u32> = (0..22).map(|i| (i % 7) + 1).collect();
    let p2: Vec<u32> = (0..17).map(|i| ((i * 3) % 7) + 1).collect();
    let mut p3 = p1.clone();
    p3.extend_from_slice(&[5, 2, 4, 1, 6, 3, 2, 7]);
    let prompts: &[(&[u32], usize)] = &[(&p1, 10), (&p2, 8)];
    let want = toy.solo(prompts);
    for chunk in [3usize, 10] {
        let (got, dr) = toy.with_batch(toy.target(), Some(chunk), |b| {
            ids_of(&run_all(b, asks(prompts)))
        });
        assert_eq!(dr.sliding_window(), Some(6));
        assert_eq!(got, want, "chunk={chunk}");
        let (tap_rows, max_tap_end) = dr.tap_stats();
        assert!(
            tap_rows <= 12 + 18 && max_tap_end <= 6 + 10,
            "chunk={chunk}: expected windowed taps <= 30 / end <= 16, got {tap_rows} / {max_tap_end}"
        );
    }
    let reuse_prompts: &[(&[u32], usize)] = &[(&p1, 6), (&p3, 6)];
    let ((got_reuse, kept), dr) = toy.with_batch(toy.target(), Some(6), |batch| {
        batch.reuse();
        run_reuse_seq(batch, reuse_prompts)
    });
    assert_eq!(got_reuse, toy.solo(reuse_prompts));
    assert_eq!(kept, vec![0, 22]);
    let (tap_rows, max_tap_end) = dr.tap_stats();
    assert!(
        tap_rows <= 12 + 12 && max_tap_end <= 6 + 6,
        "reuse: expected windowed taps <= 24 / end <= 12, got {tap_rows} / {max_tap_end}"
    );
}

/// DFlash2 sampling with pre-QSA taps populates final `block_cache`.
#[test]
fn dflash_qsa_sampling() {
    use tessera_engine::qwen4_exp::{self, DenseMlp};

    let mut cfg = qwen4_exp::Config::dense_tiny();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (2, 24);
    let spec = target_spec(
        cfg.stack.vocab,
        cfg.stack.hidden,
        cfg.stack.layers,
        cfg.tied,
    );
    let mut d_cfg = dflash2_cfg(&spec, 24);
    d_cfg.stack.max_seqs = 2;
    d_cfg.target_layers = vec![0];
    cfg.stack.taps = d_cfg.tap_layers();
    let graphs = (
        qwen4_exp::stepper::<DenseMlp>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let toy = Toy::new(graphs, 24, (29, 31));
    let prompt = [1u32, 17, 5, 22, 7, 41, 9, 6, 33, 2, 58, 13];
    let want = gen_ids(&mut toy.target(), req(&prompt, 6));
    let ask = || Request {
        sampling: tessera_engine::Sampling {
            temperature: 0.9,
            top_k: 1,
            seed: Some(7),
            ..Default::default()
        },
        ..req(&prompt, 6)
    };
    assert!(!ask().fast_greedy());
    let (mut te, mut dr) = (toy.target(), toy.drafter());
    let solo = collect_ids(
        &spec_events(|e| Speculate::new(&mut te, &mut dr).unwrap().generate(ask(), e)).0,
    );
    assert_eq!(solo, want);
    assert_eq!(toy.run(toy.target(), None, vec![ask()]), vec![want]);
}
