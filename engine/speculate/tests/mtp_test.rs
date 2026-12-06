//! Native MTP speculative decoding tests (single-rank and TP).

mod common;

use common::{
    check_sharded_head, collect_ids, dim_max, gen_ids, greedy_answers, host_settings, kept_count,
    mla_cfg, open_mtp, open_target, plan_gathers, req, spec_events, zero_last,
};
use tessera_engine::{Event, Request};
use tessera_graph::DimName::{Context, Hidden, Picks, Rows, Segments, Seqs, Vocab};
use tessera_graph::{DType, Graph, Parts, Role, shard_mode, trim};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cache, Cluster, Device, Limits, Pins, Platform, Wants, ZoneKind};
use tessera_models::{mla, mtp};
use tessera_run_device::testing::runs;
use tessera_speculate::{BatchMtp, MtpSpeculate};
use tessera_testkit::{Noise, weights};

fn verify_local_argmax(g: &Graph, seed: u64, moe_tp: bool) {
    let parts = Parts::even(2);
    let sharded = mtp::shard(g, &parts, &|_, _, _, _| true, moe_tp)
        .unwrap()
        .graph
        .wired(tessera_graph::DType::F32);
    let (vocab, hidden) = (dim_max(g, Vocab), dim_max(g, Hidden));
    let w = weights(g, &mut Noise(seed));
    for rows in [1usize, 3] {
        let feeds = vec![
            Tensor::u32(vec![rows], (0..rows as u32).map(|i| i + 1).collect()),
            Tensor::u32(vec![rows], (0..rows as u32).collect()),
            Tensor::u32(vec![rows], vec![0; rows]),
            Tensor::f32(vec![rows, hidden], vec![0.25; rows * hidden]),
            Tensor::f32(vec![rows, 1], vec![1.0; rows]),
        ];
        check_sharded_head(g, &sharded, &w, &feeds);
    }
    for rows in [1u64, 4] {
        let expect = vec![rows as usize * hidden, 2 * rows as usize * 2];
        for wants in [
            Wants::role(&sharded, 0, Role::Tokens),
            Wants::roles(&sharded, 0, &[Role::Tokens, Role::Taps]),
        ] {
            let gathers = plan_gathers(&sharded, &parts, rows, wants);
            assert_eq!(gathers, expect, "rows={rows}");
            assert!(!gathers.contains(&(rows as usize * vocab)), "rows={rows}");
        }
        let logits_gathers = plan_gathers(
            &sharded,
            &parts,
            rows,
            Wants::role(&sharded, 0, Role::Logits),
        );
        assert!(logits_gathers.contains(&(rows as usize * vocab)));
    }
}

#[test]
fn mtp_tp_local_argmax() {
    let mut t_cfg = mla_cfg(true, 512);
    t_cfg.stack.vocab = 128;
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    verify_local_argmax(&m_graph, 67, false);
    verify_local_argmax(&m_graph, 73, true);
}

/// Active decode steps interleave with a new prompt's prefill chunks.
#[test]
fn chunked_prefill_interleaves() {
    let settings = host_settings();
    let mut t_cfg = mla_cfg(false, 16);
    t_cfg.stack.max_seqs = 2;
    t_cfg.stack.max_context = 32;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, false));
    let t_weights = weights(&t_graph, &mut Noise(131));
    let m_weights = weights(&m_graph, &mut Noise(137));
    let mut baseline = open_target(&t_graph, &t_weights, 32, &settings);
    let short = [2u32, 5];
    let long = [1u32, 3, 4, 6, 7, 8, 9, 10, 11];
    let want_short = gen_ids(&mut baseline, req(&short, 10));
    let want_long = gen_ids(&mut baseline, req(&long, 5));
    let mut target = open_target(&t_graph, &t_weights, 32, &settings);
    let mut drafter = open_mtp(&m_graph, &m_weights, 32, &settings);
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(3);
    batch.reuse();
    let (tx0, rx0) = std::sync::mpsc::channel();
    batch.submit(req(&short, 10), Box::new(move |e| tx0.send(e).is_ok()));
    assert!(batch.step().unwrap());
    let before: Vec<_> = rx0.try_iter().collect();
    let (tx1, rx1) = std::sync::mpsc::channel();
    batch.submit(req(&long, 5), Box::new(move |e| tx1.send(e).is_ok()));
    // One step runs one chunk plus active decode.
    assert!(batch.step().unwrap());
    let mid0: Vec<_> = rx0.try_iter().collect();
    let mid1: Vec<_> = rx1.try_iter().collect();
    assert!(!mid0.is_empty(), "active decode stalled during prefill");
    assert!(mid1.is_empty(), "long prompt finished in one chunk");
    while batch.step().unwrap() {}
    let mut all0 = before;
    all0.extend(mid0);
    all0.extend(rx0.try_iter());
    assert_eq!(collect_ids(&all0), want_short);
    assert_eq!(collect_ids(&rx1.try_iter().collect::<Vec<_>>()), want_long);

    // Follow-up prompts reuse full and partial prefixes identically to baseline.
    for (prompt, min_kept) in [
        (&[1u32, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13][..], 8usize),
        (&[1u32, 3, 4, 6, 14, 15][..], 3usize),
    ] {
        let want = gen_ids(&mut baseline, req(prompt, 5));
        let (tx, rx) = std::sync::mpsc::channel();
        batch.submit(req(prompt, 5), Box::new(move |e| tx.send(e).is_ok()));
        while batch.step().unwrap() {}
        let got: Vec<_> = rx.try_iter().collect();
        assert!(kept_count(&got) >= min_kept, "got={got:?}");
        assert_eq!(collect_ids(&got), want);
    }
}

fn run_batch_seq(
    batch: &mut BatchMtp<'_>,
    prompts: &[(Vec<u32>, usize)],
    want: &[Vec<u32>],
) -> bool {
    let mut kept_hit = false;
    for ((toks, max_tokens), expected) in prompts.iter().zip(want) {
        let (tx, rx) = std::sync::mpsc::channel();
        batch.submit(
            req(toks, *max_tokens),
            Box::new(move |e| tx.send(e).is_ok()),
        );
        while batch.step().unwrap() {}
        let evs: Vec<_> = rx.try_iter().collect();
        kept_hit |= kept_count(&evs) > 0;
        assert_eq!(&collect_ids(&evs), expected);
    }
    kept_hit
}

#[test]
fn taps_only_skips_head() {
    let mut cfg = mla_cfg(true, 512);
    cfg.stack.vocab = 600;
    let tg = mla::stepper::<mla::Moe>(&cfg);
    let mg = mtp::stepper::<mla::Moe>(&mtp::config(&cfg, true));
    let parts = Parts::even(2);
    let sh = mtp::shard(&mg, &parts, &|_, _, _, _| true, true)
        .unwrap()
        .graph;
    let sharded = sh.wired(DType::F32);
    let rows = 4u64;
    let g = plan_gathers(&sharded, &parts, rows, Wants::role(&sharded, 0, Role::Taps));
    assert!(!g.contains(&(2 * rows as usize * 2)) && !g.contains(&(rows as usize * 600)));
    let dev = Device::guess(&host_settings());
    let dims = [(Seqs, 1), (Rows, rows), (Context, rows), (Segments, 1)];
    let mut cache = Cache::default();
    let mut count = |w| {
        let p = cache
            .wanting(&tg, 0, w, &dims, &[Context, Segments], &dev)
            .unwrap()
            .0;
        (
            p.steps.len(),
            p.steps.iter().any(|s| s.write.len == rows as usize * 600),
        )
    };
    let (ts, tv) = count(Wants::role(&tg, 0, Role::Taps));
    let (bs, bv) = count(Wants::roles(&tg, 0, &[Role::Tokens, Role::Taps]));
    assert!(ts < bs && bv && !tv);
    // Multi-chunk prefill with max_tokens=1 and max_tokens=6 matches baseline.
    let mut c1 = mla_cfg(false, 16);
    c1.stack.max_seqs = 2;
    let g1 = mla::stepper::<mla::Moe>(&c1);
    let m1 = mtp::stepper::<mla::Moe>(&mtp::config(&c1, false));
    let (tw, mw, s) = (
        weights(&g1, &mut Noise(173)),
        weights(&m1, &mut Noise(179)),
        host_settings(),
    );
    let mut base = open_target(&g1, &tw, 24, &s);
    let mut target = open_target(&g1, &tw, 24, &s);
    let mut drafter = open_mtp(&m1, &mw, 24, &s);
    let prompt = [2u32, 5, 1, 8, 3, 6, 4];
    let mut sp = MtpSpeculate::new(&mut target, &mut drafter, 2).unwrap();
    sp = sp.with_prefill_chunk(2);
    for max_tokens in [1, 6] {
        let (got, _) = spec_events(|e| sp.generate(req(&prompt, max_tokens), e));
        assert_eq!(
            collect_ids(&got),
            gen_ids(&mut base, req(&prompt, max_tokens))
        );
    }
}

#[test]
fn glm53_tp4_skips_head() {
    // Full 78-layer GLM-5.3 TP=4 32K prefill on GB10 CUDA platform.
    let mut cfg = mla::Config::glm53(4, 32_768);
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    let vocab = cfg.stack.vocab as usize;
    let tg = mla::stepper::<mla::RotatedMoe>(&cfg);
    let mut gpu = Platform::assumed(Limits::assumed());
    (gpu.backend, gpu.name, gpu.units, gpu.bandwidth) =
        ("cuda".into(), "NVIDIA GB10".into(), 48, 273e9);
    gpu.row.as_mut().unwrap().bf16_tile = Some([16, 8, 16]);
    let bf16 = "embed head *.norm *.q_norm *.kv_norm *.k_norm *.k_bias *.mlp_norm.* norm *.router *.router_bias *.weights";
    let mxfp8 = named("mxfp8").unwrap();
    let pins = bf16
        .split_whitespace()
        .fold(Pins::all(mxfp8), |p, k| p.pin(k, BF16_FORM));
    let (parts, trimmed) = (Parts::even(4), trim(&tg, 0).unwrap());
    let has_picks = trimmed.entries[0]
        .inputs
        .iter()
        .any(|i| i.role == Role::Picks);
    assert!(has_picks);
    let sh = shard_mode(&trimmed, &parts, &pins.shares(&trimmed), false)
        .unwrap()
        .graph;
    let sharded = sh.wired(DType::F32);
    let dev = Device::default()
        .on(gpu)
        .pinned(pins)
        .zoned(Cluster::mesh(4, ZoneKind::Gpu));
    let dev = dev.ranked(vec![0, 1, 2, 3]).uneven(parts.0).as_rank(0);
    let dims = [
        (Seqs, 4),
        (Rows, 1024),
        (Context, 32_768),
        (Segments, 1),
        (Picks, 1),
    ];
    let mut cache = Cache::default();
    let mut stats = |w| {
        let p = cache
            .wanting(&sharded, 0, w, &dims, &[Context, Segments], &dev)
            .unwrap()
            .0;
        assert_eq!(p.ranks, 4);
        let h = p
            .steps
            .iter()
            .filter(|s| s.kernel.name() != "all_gather" && s.write.len == vocab / 4)
            .count();
        let g: Vec<_> = p
            .steps
            .iter()
            .filter(|s| s.kernel.name() == "all_gather")
            .map(|s| s.write.len)
            .collect();
        (p.steps.len(), h, g)
    };
    let (ts, th, tg_g) = stats(Wants::role(&sharded, 0, Role::Taps));
    let (bs, bh, bg_g) = stats(Wants::roles(&sharded, 0, &[Role::Tokens, Role::Taps]));
    // Proves spec_loop whole-step fallback (taps > both) never triggers.
    assert!(ts < bs && th == 0 && bh >= 1 && !tg_g.contains(&vocab) && bg_g.contains(&vocab));
    // BatchMtp multi-chunk prefill invokes head once (final chunk only).
    let mut c1 = mla_cfg(false, 16);
    (c1.stack.vocab, c1.stack.max_seqs) = (80, 2);
    let g1 = mla::stepper::<mla::Moe>(&c1);
    let m1 = mtp::stepper::<mla::Moe>(&mtp::config(&c1, false));
    let (tw, mw, hs) = (
        weights(&g1, &mut Noise(181)),
        weights(&m1, &mut Noise(191)),
        host_settings(),
    );
    let mut ps = host_settings();
    ps.profile = Some(u64::MAX);
    let mut base = open_target(&g1, &tw, 24, &hs);
    let mut target = open_target(&g1, &tw, 24, &ps);
    let mut drafter = open_mtp(&m1, &mw, 24, &hs);
    let prompt = vec![1u32, 3, 5, 7, 2, 4, 6, 8];
    let expected = greedy_answers(&mut base, &[(prompt.clone(), 1)]);
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2).unwrap();
    batch = batch.with_prefill_chunk(2);
    run_batch_seq(&mut batch, &[(prompt, 1)], &expected);
    drop(batch);
    let prof = target.take_profile().expect("profile active");
    let cnt = |f: fn(&str) -> bool| -> u64 {
        prof.spent
            .iter()
            .filter(|(k, _)| f(k))
            .map(|(_, v)| v.count)
            .sum()
    };
    assert_eq!(prof.spent.get("engine: launch").map_or(0, |v| v.count), 4);
    assert_eq!(
        (
            cnt(|k| k.contains("x80x64")),
            cnt(|k| k.starts_with("argmax "))
        ),
        (1, 1)
    );
}

#[test]
fn mtp_prefill_skips_head() {
    let mut c1 = mla_cfg(false, 16);
    c1.stack.vocab = 80;
    c1.stack.max_seqs = 2;
    let g1 = mla::stepper::<mla::Moe>(&c1);
    let m1 = mtp::stepper::<mla::Moe>(&mtp::config(&c1, false));
    // Plan check: Wants::NONE drops the vocab-sized head write.
    let dev = Device::guess(&host_settings());
    let dims = [(Seqs, 1), (Rows, 4), (Context, 4), (Segments, 1)];
    let mut cache = Cache::default();
    let mut has_head = |w| {
        let p = cache
            .wanting(&m1, 0, w, &dims, &[Context, Segments], &dev)
            .unwrap()
            .0;
        (p.steps.len(), p.steps.iter().any(|s| s.write.len == 4 * 80))
    };
    let (ns, nv) = has_head(Wants::NONE);
    let (bs, bv) = has_head(Wants::roles(&m1, 0, &[Role::Tokens, Role::Taps]));
    assert!(ns < bs && bv && !nv);

    // Non-final prefill chunks run zero head or argmax ops.
    let (tw, mw, hs) = (
        weights(&g1, &mut Noise(193)),
        weights(&m1, &mut Noise(197)),
        host_settings(),
    );
    let mut ps = host_settings();
    ps.profile = Some(u64::MAX);
    let prompt = vec![1u32, 3, 5, 7, 2, 4, 6, 8];
    let prompt2 = vec![8u32, 6, 4, 2, 7, 5, 3, 1];
    let mut base = open_target(&g1, &tw, 24, &hs);
    let exp1 = greedy_answers(&mut base, &[(prompt.clone(), 1)]);
    let exp6 = greedy_answers(&mut base, &[(prompt.clone(), 6)]);
    let exp2_2 = greedy_answers(&mut base, &[(prompt2.clone(), 2)]);
    let exp2_6 = greedy_answers(&mut base, &[(prompt2.clone(), 6)]);

    let head_counts = |prof: tessera_run::Profile| {
        let cnt = |f: fn(&str) -> bool| -> u64 {
            prof.spent
                .iter()
                .filter(|(k, _)| f(k))
                .map(|(_, v)| v.count)
                .sum()
        };
        let total: u64 = prof.spent.values().map(|v| v.count).sum();
        assert!(total > 0, "expected drafter prefill kernels");
        (
            cnt(|k| k.contains("x80x64")),
            cnt(|k| k.starts_with("argmax ")),
        )
    };

    let mut target = open_target(&g1, &tw, 24, &hs);
    let mut drafter = open_mtp(&m1, &mw, 24, &ps);
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(2);
    run_batch_seq(&mut batch, &[(prompt.clone(), 1)], &exp1);
    drop(batch);
    assert_eq!(head_counts(drafter.take_profile().unwrap()), (0, 0));

    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(2);
    run_batch_seq(&mut batch, &[(prompt.clone(), 6)], &exp6);
    drop(batch);
    let _ = drafter.take_profile();

    let mut target2 = open_target(&g1, &tw, 24, &hs);
    let mut drafter2 = open_mtp(&m1, &mw, 24, &ps);
    let mut sp = MtpSpeculate::new(&mut target2, &mut drafter2, 2)
        .unwrap()
        .with_prefill_chunk(2);
    let (got2, _) = spec_events(|e| sp.generate(req(&prompt2, 2), e));
    assert_eq!(collect_ids(&got2), exp2_2[0]);
    drop(sp);
    // Non-final prefill chunks run KV fill only.
    assert_eq!(head_counts(drafter2.take_profile().unwrap()), (0, 0));

    let mut sp = MtpSpeculate::new(&mut target2, &mut drafter2, 2)
        .unwrap()
        .with_prefill_chunk(2);
    let (got6, _) = spec_events(|e| sp.generate(req(&prompt2, 6), e));
    assert_eq!(collect_ids(&got6), exp2_6[0]);
}

/// Runs one answer. The sink refuses event number `cut`.
fn cut_turn(b: &mut BatchMtp<'_>, r: Request, cut: usize) -> (Vec<u32>, usize) {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut n = 0;
    let sink = move |e: Event| (n += 1, tx.send(e).is_ok() && n != cut).1;
    b.submit(r, Box::new(sink));
    while b.step().unwrap() {}
    let evs: Vec<_> = rx.try_iter().collect();
    (collect_ids(&evs), kept_count(&evs))
}

/// An answer's exact tail ends at its last delivered token.
#[test]
fn mtp_keeps_delivered_tail() {
    use tessera_engine::qwen35;
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (2, 48);
    c.stack.taps = vec![qwen35::mtp_tap_layer(&c)];
    let g = qwen35::stepper(&c);
    let mg = qwen35::mtp_stepper(&qwen35::mtp_config(&c));
    let (mut tw, mut mw) = (weights(&g, &mut Noise(211)), weights(&mg, &mut Noise(223)));
    zero_last(&mut tw);
    zero_last(&mut mw);
    let (hs, p) = (host_settings(), vec![1u32, 3, 5, 2, 7, 4]);
    let (mut lps, mut stop, mut late) = (req(&p, 10), req(&p, 10), req(&p, 5));
    (lps.logprobs, stop.stop, stop.min_tokens) = (Some(1), vec![0], 4);
    (late.stop, late.min_tokens) = (vec![0], 4);
    // Token cancel, logprob cancel, and stops that send nothing.
    for (first, cut) in [(req(&p, 10), 2), (lps, 5), (stop, 0), (late, 0)] {
        let (mut t, mut d) = (open_target(&g, &tw, 48, &hs), open_mtp(&mg, &mw, 48, &hs));
        let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap();
        b.reuse();
        let (got, _) = cut_turn(&mut b, first, cut);
        let (_, kept) = cut_turn(&mut b, req(&[&p[..], &got, &[5]].concat(), 2), 0);
        assert_eq!(kept, p.len() + got.len() - 1);
    }
}

/// Mixed verify keeps host logits and the device top 1.
#[test]
fn verify_rows_mixed() {
    use tessera_engine_hooks::{Hooks, Pick, Row, VerifyOut};
    let mut t_cfg = mla_cfg(true, 16);
    t_cfg.stack.max_seqs = 3;
    let t_graph = mla::stepper::<mla::Moe>(&t_cfg);
    let t_weights = weights(&t_graph, &mut Noise(83));
    let mut rows = Vec::new();
    for (slot, n) in [(0u32, 4u32), (1, 3), (2, 2)] {
        rows.extend((0..n).map(|p| Row {
            slot,
            token: p + 3 + slot,
            position: p,
        }));
    }
    // Host blocks apart, with greedy rows between.
    let host = [false, true, false, false, true, true, true, false, false];
    let picks = host.map(|h| if h { Pick::Host } else { Pick::Top });
    for settings in runs() {
        let mut target = open_target(&t_graph, &t_weights, 24, &settings);
        let (VerifyOut::Logits(all, vocab), _) = target.step_verify_local(&rows, true).unwrap()
        else {
            panic!("host logits")
        };
        let (
            VerifyOut::Mixed {
                ids,
                logits: part,
                lo,
                ..
            },
            _,
        ) = target.step_verify_rows(&rows, &picks).unwrap()
        else {
            panic!("mixed rows")
        };
        assert_eq!((lo, &part[..]), (1, &all[vocab..7 * vocab]));
        let top = |r: &[f32]| (0..r.len()).fold(0, |b, i| if r[i] > r[b] { i } else { b });
        let want: Vec<u32> = all.chunks(vocab).map(|r| top(r) as u32).collect();
        assert_eq!(ids, want);
    }
}
