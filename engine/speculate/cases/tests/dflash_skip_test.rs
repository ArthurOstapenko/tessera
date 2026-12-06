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
