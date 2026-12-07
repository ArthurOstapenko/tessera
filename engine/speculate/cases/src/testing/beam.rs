//! End-to-end two-pass causal DSpark cached-KV beam-tree verification harness.

use crate::testing::{spec_events, target_spec};
use tessera_engine::comm::Transport;
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, loopback_links, open_ranked_target,
    open_target, req, two_place,
};
use tessera_engine::{Engine, Recipe, Sampling, Settings, Weight};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_speculate::{Drafter, Speculate};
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
    let mut dr = Drafter::open(g.clone(), ctx, 4, 0, recipe, s).unwrap();
    dr.set_causal(true);
    let ws: Vec<Weight> = w.iter().cloned().map(Weight::Floats).collect();
    dr.load(&ws).unwrap();
    dr
}

fn open_tp<C: Transport + 'static>(
    (tg, ts): (&Graph, u64),
    (dg, ds): (&Graph, u64),
    recipe: &Recipe,
    s: &Settings,
    (sums, ctl): (Box<dyn Transport>, C),
) -> (Engine, Drafter) {
    let [t_sum, d_sum] = Drafter::share_transport(sums);
    let p = || two_place(false);
    let te = open_ranked_target(tg.clone(), 48, s, p(), (t_sum, ctl), &float_weights(tg, ts));
    let mut dr = Drafter::open_ranked(dg.clone(), 48, 4, 0, (recipe, s), p(), d_sum, None).unwrap();
    dr.set_causal(true);
    dr.load(&float_weights(dg, ds)).unwrap();
    (te, dr)
}

fn sample_req(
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
    let mut t_cfg = Config::toy(1, 48);
    (t_cfg.tied, t_cfg.stack.taps) = (false, vec![1, 2]);
    let t_graph = stepper::<Norm, Swiglu>(&t_cfg);
    let t_w = weights(&t_graph, &mut Noise(301));
    let s = &t_cfg.stack;
    let spec = target_spec(s.vocab, s.hidden, s.layers, false);

    let mk_d = |slots: u64| {
        let mut c = dflash::Config::toy(&spec, 4, 0, slots, 48);
        (c.causal, c.sample_from_anchor, c.markov_shortlist) = (true, true, 16);
        c.markov = Some(dflash::MarkovConfig {
            rank: 8,
            confidence: Some(true),
        });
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
        &tessera_models::dflash_beam::cached_sizes(1, 16, 1),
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
    b2_cfg.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let b2_g = dflash::stepper::<Norm>(&b2_cfg);
    let b2_w = weights(&b2_g, &mut Noise(305));
    let mut dr_b2 = Drafter::open(b2_g, 48, 2, 0, &beam_recipe(2, 2, 1, false), &settings).unwrap();
    dr_b2.set_causal(true);
    let b2_ws: Vec<Weight> = b2_w.into_iter().map(Weight::Floats).collect();
    dr_b2.load(&b2_ws).unwrap();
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
    let [[sum0, sum1], [ctl0, ctl1]] = loopback_links();
    let (tg1, dg1, r1, s1) = (
        t_graph.clone(),
        d1_graph.clone(),
        r_seq.clone(),
        settings.clone(),
    );
    let worker = std::thread::spawn(move || {
        let (mut te, mut dr) = open_tp((&tg1, 301), (&dg1, 303), &r1, &s1, (Box::new(sum1), ctl1));
        Speculate::new(&mut te, &mut dr).unwrap().follow().unwrap();
    });
    let (mut te0, mut dr0) = open_tp(
        (&t_graph, 301),
        (&d1_graph, 303),
        &r_seq,
        &settings,
        (Box::new(sum0), ctl0),
    );
    let (got_tp, _) = spec_events(|e| {
        Speculate::new(&mut te0, &mut dr0)
            .unwrap()
            .generate(req(&prompt, 20), e)
    });
    te0.dismiss().unwrap();
    worker.join().unwrap();
    assert_eq!(collect_ids(&got_tp), want_greedy[..20]);
    assert!(dr0.beam_stats().0 > 0);

    // TP=2 ranks with mismatched `beam_passes` fail fast on open.
    let [[m0, m1], [_, _]] = loopback_links();
    let (dg_m, s_m) = (d1_graph.clone(), settings.clone());
    let h_m = std::thread::spawn(move || {
        let p = two_place(false);
        Drafter::open_ranked(
            dg_m,
            48,
            4,
            0,
            (&Recipe::default(), &s_m),
            p,
            Box::new(m1),
            None,
        )
        .is_err()
    });
    let r0_err = Drafter::open_ranked(
        d1_graph,
        48,
        4,
        0,
        (&r_seq, &settings),
        two_place(false),
        Box::new(m0),
        None,
    )
    .is_err();
    assert!(r0_err && h_m.join().unwrap());
}
