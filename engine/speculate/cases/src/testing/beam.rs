//! End-to-end two-pass causal DSpark cached-KV beam-tree verification harness.

use super::drive::{asks, ids_of, run_all};
use super::helpers::{open_dflash_on, open_tp_dflash_on};
use super::ranks;
use super::tp_kv_grow::open_rejects;
use crate::testing::{spec_events, stored, toy_tapped};
use tessera_engine::comm::Sockets;
use tessera_engine::testing::{collect_ids, gen_ids, host_settings, open_engine, open_target, req};
use tessera_engine::{Knobs, Recipe, Sampling, Settings};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_models::decoder::stepper;
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_speculate::{Drafter, SpecLen, Speculate};
use tessera_speculate_flash::BatchDFlash;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn beam_recipe(passes: usize, width: usize, chain_conf: usize, paged: bool) -> Recipe {
    let mut r = Recipe::default();
    if passes > 1 {
        r.shape
            .parse(&format!("spec:beam_passes={passes}"))
            .unwrap();
        r.shape.parse(&format!("spec:beam_width={width}")).unwrap();
        r.shape
            .parse(&format!("spec:beam_chain_conf={chain_conf}"))
            .unwrap();
        r.shape.parse("spec:beam_fork_gap=1000").unwrap();
    }
    if paged {
        r.kept = &tessera_lower::kept::PAGED16;
    }
    r
}

fn open_dr(g: &Graph, w: &[Tensor], ctx: usize, recipe: &Recipe, s: &Settings) -> Drafter {
    let mut dr = open_dflash_on(g, w, ctx, recipe, s);
    dr.set_causal(true);
    dr
}

pub(super) fn sample_req(
    prompt: &[u32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
) -> tessera_engine::Request {
    let mut r = req(prompt, 20);
    r.sampling = Sampling {
        temperature,
        top_k,
        top_p,
        seed: Some(seed),
        ..Sampling::default()
    };
    r
}

/// Runs solo, sampling, chain, batched paged-KV, CUDA-plan, and TP=2 checks.
pub fn run_beam_checks() {
    let settings = host_settings();
    let (t_cfg, spec) = toy_tapped(1, 48);
    let t_graph = stepper::<Norm, Swiglu>(&t_cfg);
    let t_w = weights(&t_graph, &mut Noise(301));

    let mk_d = |slots: u64| {
        let mut c = dflash::Config::toy(&spec, 4, 0, slots, 48);
        (c.causal, c.sample_from_anchor, c.markov_shortlist) = (true, true, 16);
        c.markov = crate::testing::markov(8);
        c
    };
    let d1_graph = dflash::stepper::<Norm>(&mk_d(1));
    let d2_graph = dflash::stepper::<Norm>(&mk_d(2));
    assert_eq!(d1_graph.entries.len(), 3);
    let d_w = weights(&d1_graph, &mut Noise(303));

    let prompt = [3u32, 9, 4, 11];
    let want_greedy = gen_ids(
        &mut open_target(&t_graph, &t_w, 48, &settings),
        req(&prompt, 24),
    );
    let top1_req = || sample_req(&prompt, 0.9, 1, 1.0, 7);
    let sampled_req = || sample_req(&prompt, 0.7, 0, 0.9, 42);
    let want_top1 = gen_ids(&mut open_target(&t_graph, &t_w, 48, &settings), top1_req());

    // Verify Entry 1 skips `fc` and fuses CUDA shortlist walk.
    let fc_idx = d1_graph
        .weights
        .iter()
        .position(|w| matches!(w.path.as_slice(), [tessera_graph::PathSeg::Field(f)] if f == "fc"))
        .unwrap() as u32;
    let cuda_dev = tessera_lower::Device::default()
        .on(tessera_lower::Platform::preset("cuda", "sm_121").unwrap())
        .pinned(tessera_lower::Pins::default().activations(tessera_lower::form::BF16_FORM))
        .with_compute(tessera_lower::Compute::Bf16);
    let p1_plan = tessera_lower::lower(
        &d1_graph,
        1,
        &tessera_speculate_core::dflash_beam::cached_sizes(1, 16, 1),
        &cuda_dev,
    )
    .unwrap();
    assert!(!p1_plan.weights.iter().any(|w| w.weight == fc_idx));
    assert!(
        p1_plan
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_dspark_shortlist_walk")
    );

    // Default, opt-in solo, batched paged-KV, and chain checks across backends.
    for s in runs() {
        let mut target = open_target(&t_graph, &t_w, 48, &s);
        let mut dr_off = open_dr(&d1_graph, &d_w, 48, &Recipe::default(), &s);
        assert!(!dr_off.beam_enabled() && dr_off.beam_stats() == (0, 0, 0));
        let (got_off, _) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr_off)
                .unwrap()
                .generate(req(&prompt, 24), e)
        });
        assert_eq!(collect_ids(&got_off), want_greedy);

        let r_seq = beam_recipe(2, 2, 99, false);
        let mut target = open_target(&t_graph, &t_w, 48, &s);
        let mut dr_seq = open_dr(&d1_graph, &d_w, 48, &r_seq, &s);
        assert!(dr_seq.beam_enabled());
        let (got_seq, stats_seq) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr_seq)
                .unwrap()
                .generate(req(&prompt, 24), e)
        });
        assert_eq!(collect_ids(&got_seq), want_greedy);
        assert!(dr_seq.beam_stats().0 > 0);
        let (got_t1, _) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr_seq)
                .unwrap()
                .generate(top1_req(), e)
        });
        assert_eq!(collect_ids(&got_t1), want_top1);
        let (s1, _) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr_seq)
                .unwrap()
                .generate(sampled_req(), e)
        });
        let (s2, _) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr_seq)
                .unwrap()
                .generate(sampled_req(), e)
        });
        assert_eq!(collect_ids(&s1), collect_ids(&s2));

        // Batched paged KV (`slots = 2`, `PAGED16`) matches sequential slot-0 steps.
        let r_bat = beam_recipe(2, 2, 99, true);
        let mut target = open_target(&t_graph, &t_w, 48, &s);
        let mut dr_bat = open_dr(&d2_graph, &d_w, 48, &r_bat, &s);
        dr_bat.warm(8).unwrap();
        let (got_bat, stats_bat) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr_bat)
                .unwrap()
                .generate(req(&prompt, 24), e)
        });
        assert_eq!(collect_ids(&got_bat), want_greedy);
        assert_eq!(stats_bat.counts(), stats_seq.counts());
        assert!(
            dr_bat.beam_stats().1 > 0,
            "expected batched Pass-2 launches"
        );

        // High-confidence chain extension (`chain_conf = 1`) executes losslessly.
        let r_chain = beam_recipe(2, 2, 1, false);
        let mut target = open_target(&t_graph, &t_w, 48, &s);
        let mut dr_ch = open_dr(&d1_graph, &d_w, 48, &r_chain, &s);
        let (got_ch, _) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr_ch)
                .unwrap()
                .generate(req(&prompt, 24), e)
        });
        assert_eq!(collect_ids(&got_ch), want_greedy);
        assert!(dr_ch.beam_stats().0 > 0);
    }

    // `block = 2` (`draft_k = 1`): chain reaches verifier.
    let mut b2_cfg = dflash::Config::toy(&spec, 2, 0, 1, 48);
    b2_cfg.causal = true;
    b2_cfg.markov_shortlist = 16;
    b2_cfg.markov = crate::testing::markov(8);
    let b2_g = dflash::stepper::<Norm>(&b2_cfg);
    let b2_w = weights(&b2_g, &mut Noise(305));
    let mut dr_b2 = Drafter::open(b2_g, 48, 2, 0, &beam_recipe(2, 2, 1, false), &settings).unwrap();
    dr_b2.set_causal(true);
    dr_b2.load(&stored(&b2_w)).unwrap();
    let mut target = open_target(&t_graph, &t_w, 48, &settings);
    let (got_b2, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr_b2)
            .unwrap()
            .generate(req(&prompt, 20), e)
    });
    assert_eq!(collect_ids(&got_b2), want_greedy[..20]);
    assert!(dr_b2.beam_stats().2 > 0, "expected accepted chain");
    assert!(got_b2.iter().any(|ev| matches!(
        ev,
        tessera_engine::Event::Spec { drafted, .. } if *drafted == dr_b2.draft_k() + 1
    )));

    // Causal no-conf drafter + TTT + beam coexistence and KFly guard.
    let mut nc_cfg = mk_d(1);
    nc_cfg.markov = None;
    let nc_g = dflash::stepper::<Norm>(&nc_cfg);
    let nc_w = weights(&nc_g, &mut Noise(307));
    let mut r_ttt = beam_recipe(2, 2, 1, false);
    r_ttt.shape.parse("spec:ttt_lr=50").unwrap();
    let mut dr_nc = open_dr(&nc_g, &nc_w, 48, &r_ttt, &settings);
    let mut target = open_target(&t_graph, &t_w, 48, &settings);
    let (got_nc, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr_nc)
            .unwrap()
            .generate(req(&prompt, 20), e)
    });
    assert_eq!(collect_ids(&got_nc), want_greedy[..20]);
    assert!(dr_nc.beam_stats().0 > 0, "beam must run alongside TTT");
    assert_eq!(dr_nc.beam_stats().2, 0, "no-conf must not chain on logits");
    assert!(got_nc.iter().all(|ev| !matches!(
        ev,
        tessera_engine::Event::Spec { drafted, .. } if *drafted > dr_nc.draft_k()
    )));
    assert!(dr_nc.ttt_stats(0).0 > 0, "TTT must still track jobs");
    let kf_g = dflash::stepper::<Norm>(&crate::testing::kfly_cfg(&spec, 48));
    let kf_w = weights(&kf_g, &mut Noise(309));
    let dr_kf = open_dr(&kf_g, &kf_w, 48, &beam_recipe(2, 2, 99, false), &settings);
    assert!(!dr_kf.beam_enabled(), "bridge drafter must stay disabled");

    // TP=2 sharded two-pass beam-tree decode and mismatch rejection.
    let r_seq = beam_recipe(2, 2, 99, false);
    let open = |_, s: Sockets, c| {
        let links = (Box::new(s) as _, c);
        open_tp_dflash_on(
            (&t_graph, 301),
            (&d1_graph, 303),
            48,
            true,
            (&r_seq, &settings),
            links,
        )
    };
    let (got_tp, ()) = ranks(
        open,
        |(te, dr)| {
            let (got, _) = spec_events(|e| {
                Speculate::new(te, dr)
                    .unwrap()
                    .generate(req(&prompt, 20), e)
            });
            te.dismiss().unwrap();
            assert!(dr.beam_stats().0 > 0);
            got
        },
        |(te, dr)| Speculate::new(te, dr).unwrap().follow().unwrap(),
    );
    assert_eq!(collect_ids(&got_tp), want_greedy[..20]);

    // TP=2 ranks with mismatched `beam_passes` fail fast on open.
    open_rejects(&d1_graph, [&r_seq, &Recipe::default()], &settings);
    run_batch_chain(&settings);
}

fn run_batch_chain(settings: &Settings) {
    let (t_cfg, spec) = toy_tapped(2, 64);
    let tg = stepper::<Norm, Swiglu>(&t_cfg);
    let tw = weights(&tg, &mut Noise(331));
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 2, 64);
    (
        d_cfg.causal,
        d_cfg.sample_from_anchor,
        d_cfg.markov_shortlist,
    ) = (true, true, 16);
    d_cfg.markov = crate::testing::markov(8);
    let dg = dflash::stepper::<Norm>(&d_cfg);
    let dw = weights(&dg, &mut Noise(337));
    let prompts: &[(&[u32], usize)] = &[(&[1, 3, 2, 4, 1], 14), (&[4, 2, 1, 3, 2], 12)];
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|&(p, n)| gen_ids(&mut open_target(&tg, &tw, 64, settings), req(p, n)))
        .collect();
    for (causal, refill) in [(false, 0usize), (false, 1), (true, 0), (true, 1)] {
        let mut r = Recipe::default();
        r.shape.parse("spec:draft_chain=3").unwrap();
        r.shape.parse("spec:chain_conf=0").unwrap();
        r.shape
            .parse(&format!("spec:chain_refill={refill}"))
            .unwrap();
        let mut te = open_engine(&tg, &tw, 64, &r, settings);
        let mut dr = open_dflash_on(&dg, &dw, 64, &Recipe::default(), settings);
        dr.set_causal(causal);
        dr.warm_chain(2, refill != 0).unwrap();
        let mut batch = BatchDFlash::new(&mut te, &mut dr)
            .unwrap()
            .with_spec_len(SpecLen::fixed(12))
            .with_knobs(|k, n| r.shape.get(k, n));
        let ev = run_all(&mut batch, asks(prompts));
        assert_eq!(ids_of(&ev), want, "causal={causal} refill={refill}");
        let hi = crate::testing::peak_drafted(ev.iter().flatten());
        assert!(hi > dr.draft_k(), "chained draft {hi} <= {}", dr.draft_k());
    }
    // Live knob toggle and TP=2 sync keep greedy output exact.
    let mut k_on = Knobs::default();
    k_on.parse("spec:draft_chain=2").unwrap();
    k_on.parse("spec:chain_conf=0").unwrap();
    k_on.parse("spec:chain_refill=1").unwrap();
    let k_off = Knobs::default();
    let dense = Recipe::default();
    let open = |_, s: Sockets, c| {
        let links = (Box::new(s) as _, c);
        open_tp_dflash_on((&tg, 331), (&dg, 337), 64, false, (&dense, settings), links)
    };
    let fixed = || SpecLen::fixed(12);
    let got = ranks(
        open,
        |(te, dr)| {
            let mut b = BatchDFlash::new(te, dr).unwrap().with_spec_len(fixed());
            b.apply_knobs(&k_on, None);
            let ev_on = run_all(&mut b, asks(prompts));
            b.apply_knobs(&k_off, None);
            let ev_off = run_all(&mut b, asks(prompts));
            drop(b);
            te.dismiss().unwrap();
            (ids_of(&ev_on), ids_of(&ev_off))
        },
        |(te, dr)| {
            let b = BatchDFlash::new(te, dr).unwrap();
            b.with_spec_len(fixed()).follow().unwrap();
        },
    );
    assert_eq!(got, ((want.clone(), want.clone()), ()));

    // Selector DFlash2 chains solo, skips batch, keeps Gumbel exact.
    let mut s_cfg = dflash::Config::toy(&spec, 4, 0, 2, 64);
    s_cfg.causal = true;
    s_cfg.conv = Some(dflash::ConvConfig {
        taps: 2,
        group_size: 4,
    });
    s_cfg.selector = Some(dflash::SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    let sg = dflash::stepper::<Norm>(&s_cfg);
    let sw = weights(&sg, &mut Noise(349));
    let mut r_sel = Recipe::default();
    r_sel.shape.parse("spec:draft_chain=2").unwrap();
    r_sel.shape.parse("spec:chain_conf=0").unwrap();
    r_sel.shape.parse("spec:chain_refill=1").unwrap();
    r_sel.shape.parse("spec:chain_max_batch=1").unwrap();
    let mut te = open_engine(&tg, &tw, 64, &r_sel, settings);
    let mut dr = open_dflash_on(&sg, &sw, 64, &Recipe::default(), settings);
    dr.set_causal(true);
    assert!(dr.has_cached(), "selector_k DFlash2 must support chaining");
    assert!(!dr.beam_enabled(), "selector_k must keep beam disabled");
    dr.warm_chain(2, true).unwrap();
    let dk = dr.draft_k();
    let mut batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_spec_len(SpecLen::fixed(12))
        .with_knobs(|k, n| r_sel.shape.get(k, n));
    let ev_solo = run_all(&mut batch, asks(&prompts[..1]));
    assert_eq!(ids_of(&ev_solo), vec![want[0].clone()]);
    assert!(
        crate::testing::peak_drafted(ev_solo.iter().flatten()) > dk,
        "solo selector_k DFlash2 should chain"
    );
    let ev_pair = run_all(&mut batch, asks(&[prompts[0], prompts[0]]));
    assert_eq!(ids_of(&ev_pair), vec![want[0].clone(), want[0].clone()]);
    assert!(
        crate::testing::peak_drafted(ev_pair.iter().flatten()) <= dk,
        "chain_max_batch=1 must skip chaining when 2 slots are live"
    );

    // Gumbel-coupled chaining on selector_k DFlash2 matches `SpecLen::fixed(1)` bit-for-bit.
    let mk_sreq = || sample_req(prompts[0].0, 0.85, 0, 0.95, 91);
    let mut te_ref = open_engine(&tg, &tw, 64, &Recipe::default(), settings);
    let mut dr_ref = open_dflash_on(&sg, &sw, 64, &Recipe::default(), settings);
    dr_ref.set_causal(true);
    let (ev_ref, _) = spec_events(|e| {
        Speculate::new(&mut te_ref, &mut dr_ref)
            .unwrap()
            .with_spec_len(SpecLen::fixed(1))
            .with_knobs(|_, k| (k == "gumbel_coupled").then_some(1))
            .generate(mk_sreq(), e)
    });
    let mut r_g = r_sel.clone();
    r_g.shape.parse("spec:gumbel_coupled=1").unwrap();
    let mut te_g = open_engine(&tg, &tw, 64, &r_g, settings);
    let mut dr_g = open_dflash_on(&sg, &sw, 64, &Recipe::default(), settings);
    dr_g.set_causal(true);
    let dk_g = dr_g.draft_k();
    let mut batch_g = BatchDFlash::new(&mut te_g, &mut dr_g)
        .unwrap()
        .with_spec_len(SpecLen::fixed(12))
        .with_knobs(|k, n| r_g.shape.get(k, n));
    let ev_g = run_all(&mut batch_g, vec![mk_sreq()]);
    assert_eq!(ids_of(&ev_g), vec![collect_ids(&ev_ref)]);
    assert!(
        crate::testing::peak_drafted(ev_g.iter().flatten()) > dk_g,
        "Gumbel-coupled selector_k DFlash2 should chain"
    );
    run_dspark_refill_chain(settings);
}

fn run_dspark_refill_chain(settings: &Settings) {
    use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
    use tessera_graph::{DType, Parts, PathSeg, verify};
    use tessera_interp::{Tensor, run, run_ranks};
    use tessera_lower::form::{BF16_FORM, named as form_named};
    use tessera_lower::{Cache, Cluster, Compute, Device, Pins, Platform, Wants, Weight, ZoneKind};
    use tessera_models::ds41::{self, Moe, dspark};
    use tessera_models::shared::dflash_shard::shard as shard_dflash;
    use tessera_speculate::Drafter;
    use tessera_speculate_core::dflash_beam::cached_sizes;
    use tessera_speculate_core::dflash_ttt::refill_chain_entry;
    use tessera_testkit::max_abs_diff;

    let mut tcfg = ds41::Config::ds41_small();
    (tcfg.stack.max_seqs, tcfg.stack.max_context) = (2, 32);
    let mut dcfg = dspark::Config::small(&tcfg);
    (
        dcfg.wide_block_size,
        dcfg.markov_shortlist,
        dcfg.markov_rank,
    ) = (None, 0, 32);
    let g = dspark::stepper::<Moe>(&dcfg);
    verify(&g).unwrap();
    let blk = dcfg.block_size as usize;
    assert_eq!(
        (g.entries.len(), refill_chain_entry(&g, blk, blk)),
        (4, Some((3, blk)))
    );
    let sh = shard_dflash(&g, &Parts::even(2), &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(DType::F32);
    verify(&sh).unwrap();
    let [pc, ps] = dcfg.plain_rope();
    let mut ws = weights(&g, &mut Noise(53));
    for (w, t) in g.weights.iter().zip(&mut ws) {
        let n = PathSeg::dotted(&w.path);
        if n == "plain_cos" || n == "plain_sin" {
            let src = if n == "plain_cos" { &pc } else { &ps };
            *t = Tensor::f32(t.shape.clone(), src.clone());
        } else if n.ends_with(".scale") {
            *t = Tensor::f32(t.shape.clone(), vec![0.1; t.len()]);
        }
    }
    let u = |v: Vec<u32>| Tensor::u32(vec![v.len()], v);
    let (picks, span) = (2usize, blk * 2);
    let mut toks = vec![dcfg.noise_token; picks * span];
    (
        toks[0],
        toks[1],
        toks[2],
        toks[blk],
        toks[span],
        toks[span + blk],
    ) = (5, 7, 9, 11, 4, 8);
    let [mut pos, mut slots, mut att]: [Vec<u32>; 3] = Default::default();
    for s in 0..picks as u32 {
        pos.extend(0..span as u32);
        slots.extend(std::iter::repeat_n(s, span));
        att.extend((0..span).map(|i| if i < blk { blk - 1 } else { span - 1 } as u32));
    }
    let ins = vec![
        u(toks),
        u(pos.clone()),
        u(slots.clone()),
        u(att),
        u(pos),
        u(slots),
    ];
    let (w3, g3) = (
        run(&g, &ws, 3, &ins).unwrap(),
        run_ranks(&sh, &ws, 3, &ins, 2).unwrap(),
    );
    assert_eq!(g3[0].indices().unwrap(), w3[0].indices().unwrap());
    assert!(max_abs_diff(g3[1].floats().unwrap(), w3[1].floats().unwrap()) < 1e-4);
    let dw: Vec<_> = ws.into_iter().map(Weight::Floats).collect();
    let open = || {
        let mut d = Drafter::open(
            g.clone(),
            32,
            blk,
            dcfg.noise_token,
            &Recipe::default(),
            settings,
        )
        .unwrap();
        d.set_causal(false);
        d.load(&dw).unwrap();
        d
    };
    let (mut da, mut db) = (open(), open());
    assert_eq!(db.refill_chain(), Some((3, blk)));
    db.warm_chain(2, true).unwrap();
    let (init, rbuf, seed) = ([3, 4], [5, 7, 9], [11]);
    let _ = da
        .run_cached_blocks(&[(0, 0, &init)], Wants::NONE, &[])
        .unwrap();
    let _ = db
        .run_cached_blocks(&[(0, 0, &init)], Wants::NONE, &[])
        .unwrap();
    let _ = da
        .run_cached_blocks(&[(0, 2, &rbuf)], Wants::NONE, &[])
        .unwrap();
    let w1 = da.cached_wants_for(false, true);
    let two = da
        .run_cached_blocks(&[(0, 2 + blk, &seed)], w1, &[None])
        .unwrap();
    let w3f = db.draft_wants_for_entry(3, false, true);
    let fused = db
        .run_refill_chain(&[(0, 2, &rbuf, &seed)], w3f, &[None])
        .unwrap();
    assert_eq!(fused[0].0, two[0].0);
    assert!(max_abs_diff(fused[0].1.as_ref().unwrap(), two[0].1.as_ref().unwrap()) < 1e-4);
    dcfg.stack.vocab = 2048;
    let shl = shard_dflash(
        &dspark::stepper::<Moe>(&dcfg),
        &Parts::even(2),
        &|_, _, _, _| true,
    )
    .unwrap()
    .graph
    .wired(DType::F32);
    let int4 = form_named("int4_g32").unwrap();
    let pins = Pins::default()
        .activations(BF16_FORM)
        .kept(BF16_FORM)
        .pin("head", int4)
        .pin("markov_head.markov_w2", int4);
    let dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(pins)
        .with_compute(Compute::Bf16)
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .ranked(vec![0, 1])
        .as_rank(0);
    let (mut cache, s0, s3) = (
        Cache::default(),
        [
            (Seqs, 2),
            (Rows, 2),
            (Context, 16),
            (Segments, 1),
            (Picks, 1),
        ],
        cached_sizes(2, 16, 1),
    );
    for (ei, sz) in [(0usize, &s0[..]), (3usize, &s3[..])] {
        let w = db.draft_wants_for_entry(ei, false, true);
        let (plan, _) = cache
            .wanting(&shl, ei, w, sz, &[Context, Segments], &dev)
            .unwrap();
        let names: Vec<_> = plan.steps.iter().map(|st| st.kernel.name()).collect();
        assert!(
            names.contains(&"cuda_dspark_step_peaks") && names.contains(&"cuda_dspark_conf"),
            "entry {ei}: {names:?}"
        );
    }
    // Check BF16 shifted shortlist lowering on entries 0, 1, 3.
    (dcfg.markov_shortlist, dcfg.markov_shift) = (64, true);
    let shs = shard_dflash(
        &dspark::stepper::<Moe>(&dcfg),
        &Parts::even(2),
        &|_, _, _, _| true,
    )
    .unwrap()
    .graph
    .wired(DType::F32);
    let sl_pins = Pins::default()
        .activations(BF16_FORM)
        .kept(BF16_FORM)
        .pin("head", int4)
        .pin("markov_head.markov_w2", int4);
    let sl_dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(sl_pins)
        .with_compute(Compute::Bf16)
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .ranked(vec![0, 1])
        .as_rank(0);
    let mut sl_cache = Cache::default();
    for (ei, sz) in [(0usize, &s0[..]), (1usize, &s3[..]), (3usize, &s3[..])] {
        let w = db.draft_wants_for_entry(ei, false, true);
        let (plan, _) = sl_cache
            .wanting(&shs, ei, w, sz, &[Context, Segments], &sl_dev)
            .unwrap();
        let names: Vec<_> = plan.steps.iter().map(|st| st.kernel.name()).collect();
        assert!(
            names.contains(&"cuda_dspark_shortlist_walk")
                && names.contains(&"cuda_dspark_shortlist_conf")
                && !names.iter().any(|n| n.contains("widen_int4")),
            "shortlist entry {ei}: {names:?}"
        );
    }
}
