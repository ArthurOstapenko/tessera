//! Tests for deterministic SpecLen and dual-drafter decoding.

use crate::testing::{asks, ids_of, open_drafter, open_mtp, run_all, target_spec};
use tessera_engine::qwen4_exp;
use tessera_engine::testing::{
    collect_ids, gen_ids, host_settings, open_target, ple_table, req, row, step_feeds,
};
use tessera_engine::{Event, PleStore, Reason, Request, Sampling};
use tessera_interp::{Store, run_kept};
use tessera_models::decoder::{Config as DecConfig, stepper as dec_stepper};
use tessera_models::dflash;
use tessera_models::mla;
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_speculate::{BatchMtp, CostModel, DualSelector, SpecLen};
use tessera_speculate_flash::BatchDFlash;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// Runs SpecLen policy and dual-drafter streaming checks.
pub fn run_spec_len_checks() {
    spec_len_policy();
    dual_selector_switching();
    batch_dual_prefill();
    stateful_batch_sampled();
    tapped_step_matches();
}

fn spec_len_policy() {
    assert_eq!(SpecLen::bucket(f32::NAN), 0);
    assert_eq!(SpecLen::bucket(f32::NEG_INFINITY), 0);
    assert_eq!(SpecLen::bucket(0.0), 7);
    assert_eq!(SpecLen::bucket((0.5f64).ln() as f32), 2);
    let mut high = SpecLen::adaptive(7, CostModel::dflash());
    assert_eq!(high.levels(), &[1, 2, 3, 5, 7]);
    assert_eq!(
        SpecLen::adaptive(15, CostModel::dflash()).levels(),
        &[1, 2, 3, 5, 7, 11, 15]
    );
    let (mut low, mut rank_b) = (
        SpecLen::adaptive(7, CostModel::dflash()),
        SpecLen::adaptive(7, CostModel::dflash()),
    );
    let lps = [-0.01f32; 7];
    for _ in 0..40 {
        high.observe(7, 7, Some(&lps));
        rank_b.observe(7, 7, Some(&lps));
        low.observe(7, 0, None);
    }
    let kh = high.choose(Some(&lps), 7, 7);
    assert_eq!(
        (kh, kh, low.choose(None, 7, 7)),
        (rank_b.choose(Some(&lps), 7, 7), 7, 1)
    );
    let trunc = SpecLen::fixed(3);
    assert_eq!((trunc.choose(None, 7, 7), trunc.choose(None, 2, 7)), (3, 2));
    let mut mtp_low = SpecLen::adaptive(3, CostModel::mtp()).with_mtp_seeds();
    for _ in 0..30 {
        mtp_low.observe(2, 0, None);
    }
    assert!(!mtp_low.more(None, 1));
    let metal = SpecLen::adaptive(5, CostModel::mtp_metal())
        .with_mtp_seeds()
        .with_levels(&[1, 2, 3, 4, 5])
        .with_conf_prior()
        .with_allow_zero();
    assert!(metal.is_adaptive() && metal.levels() == [1, 2, 3, 4, 5]);
    assert_eq!(metal.choose(Some(&[-3.0f32; 5]), 5, 1), 0);
    assert!(metal.choose(Some(&[-0.01f32; 5]), 5, 5) >= 3);
    // Concave fit and marginal-survival-safe block confidence calibration.
    let mut cal = SpecLen::adaptive(15, CostModel::dual_dflash())
        .with_block_size(5)
        .with_fine_levels()
        .with_conf_prior();
    for &(r, ms) in &[
        (1, 20.3),
        (2, 25.3),
        (3, 29.2),
        (4, 32.5),
        (6, 37.4),
        (11, 44.0),
    ] {
        cal.observe_verify(r, ms);
        cal.observe_verify(r, ms);
    }
    cal.observe_draft(1.1);
    cal.observe_draft(1.1);
    let v16 = cal.verify_ms(16);
    assert!(v16 > 46.0 && v16 < 51.5, "v16={v16}");
    let ln = |p: f32| p.ln();
    let mut prose = cal.fresh();
    let prose_lp = [0.735, 0.465, 0.360, 0.259, 0.194].map(ln);
    // Low-conf j=1 misses must not drag down j>=2 marginal confidence.
    for acc in [0, 0, 0, 1, 1, 2, 3, 4, 5, 5] {
        prose.observe(1, 0, Some(&[ln(0.25)]));
        prose.observe(5, acc, Some(&prose_lp));
    }
    assert!(prose.cond(1, Some(ln(0.95))) > 0.85);
    assert!(prose.choose(Some(&prose_lp), 5, 5) >= 4);
    let cliff_lp = [0.85, 0.68, 0.082, 0.008, 0.001].map(ln);
    assert_eq!(prose.choose(Some(&cliff_lp), 5, 5), 2);
    let struct_lp = [0.84, 0.706, 0.593, 0.498, 0.418].map(ln);
    let st = cal.fresh();
    assert_eq!(st.choose(Some(&struct_lp), 5, 5), 5);
    assert!(st.tail_survival(&struct_lp) > 0.35);
    // Block-boundary cond_at resets at j=6, and should_chain guards prose.
    assert!(st.cond_at(6, Some(ln(0.70)), Some(ln(0.50)), None) < 0.78);
    assert!(!prose.should_chain(&prose_lp, 5, 1));
    let hi_lp = [0.95, 0.90, 0.85, 0.80, 0.76].map(ln);
    assert!(st.should_chain(&hi_lp, 5, 1));
    assert!((st.draft_ms(10) - 2.0 * st.draft_ms(5)).abs() < 1e-6);
}

fn dual_selector_switching() {
    let d = SpecLen::adaptive(7, CostModel::dual_dflash());
    let m = SpecLen::adaptive(3, CostModel::dual_mtp()).with_mtp_seeds();
    let mut sel = DualSelector::new(d, m).with_dwell(3).with_probe(2);
    // Prose regime: DFlash rejects, MTP accepts pos 1.
    for _ in 0..8 {
        if !sel.decide_next(true).0 {
            sel.observe_dflash(7, 0, None, Some(9), 9);
        } else {
            sel.observe_mtp(3, 2, None, &[9, 9, 9]);
        }
    }
    assert!(sel.use_mtp(), "expected switch to MTP on prose");
    // Code regime: MTP drops while DFlash probes match all 7.
    let mut probed = false;
    for _ in 0..24 {
        if sel.decide_next(true).0 {
            if sel.should_probe(true) {
                sel.start_probe(vec![7; 7], None);
                probed = true;
            }
            sel.observe_mtp(3, 0, None, &[7]);
        } else {
            sel.observe_dflash(7, 7, None, Some(1), 7);
        }
    }
    assert!(
        probed && !sel.use_mtp(),
        "expected switch back to DFlash on code"
    );
}

fn batch_dual_prefill() {
    let settings = host_settings();
    let (t_graph, d_graph, m_graph) = super::tp_kv_proto::dual_graphs(2, 1, 32);
    let t_w = weights(&t_graph, &mut Noise(67));
    let d_w = weights(&d_graph, &mut Noise(71));
    let m_w = weights(&m_graph, &mut Noise(73));
    let prompt: &[u32] = &[2, 6, 1, 4, 7, 3, 5, 2, 6];
    let want = gen_ids(
        &mut open_target(&t_graph, &t_w, 32, &settings),
        req(prompt, 4),
    );
    let (mut target, mut dr, mut mtp_dr) = (
        open_target(&t_graph, &t_w, 32, &settings),
        open_drafter(&d_graph, &d_w, 32, 4, 0, &settings),
        open_mtp(&m_graph, &m_w, 32, &settings),
    );
    let _rx = {
        let mut batch = BatchMtp::new_dual(
            &mut target,
            &mut dr,
            &mut mtp_dr,
            2,
            super::drive::selector(2),
        )
        .unwrap()
        .with_prefill_chunk(3);
        let rx = super::submit_all(&mut batch, vec![req(prompt, 4)]).remove(0);
        // Non-final chunks stream into DFlash before final prefill.
        assert!(batch.step().unwrap() && batch.step().unwrap());
        rx
    };
    assert_eq!(dr.launches(), 2);
    let (mut target, mut dr, mut mtp_dr) = (
        open_target(&t_graph, &t_w, 32, &settings),
        open_drafter(&d_graph, &d_w, 32, 4, 0, &settings),
        open_mtp(&m_graph, &m_w, 32, &settings),
    );
    let mut batch = BatchMtp::new_dual(
        &mut target,
        &mut dr,
        &mut mtp_dr,
        2,
        super::drive::selector(2),
    )
    .unwrap()
    .with_prefill_chunk(3);
    let evs = run_all(&mut batch, vec![req(prompt, 4)]).remove(0);
    assert_eq!(collect_ids(&evs), want);
    assert_eq!(evs.last(), Some(&Event::Done(Reason::Length)));
}

fn stateful_batch_sampled() {
    let mut c = qwen4_exp::Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, 32);
    let spec = target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, c.tied);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 4, 32);
    c.stack.taps = d_cfg.tap_layers();
    let (g, d_graph, ple) = (
        qwen4_exp::stepper::<qwen4_exp::Moe>(&c),
        dflash::stepper::<()>(&d_cfg),
        ple_table().1,
    );
    let (tw, dw) = (
        weights(&g, &mut Noise(13)),
        weights(&d_graph, &mut Noise(29)),
    );
    let prompts: &[(&[u32], usize)] = &[(&[1, 3, 5, 2], 7), (&[4, 2, 6, 1, 7], 9), (&[7, 5, 3], 6)];
    let sampled = Sampling {
        temperature: 0.7,
        top_k: 4,
        seed: Some(19),
        ..Default::default()
    };
    for settings in runs() {
        let run_sampled = || {
            let mut te = open_target(&g, &tw, 32, &settings);
            te.set_ple(PleStore::open(ple.clone()).unwrap());
            let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
            let reqs = asks(prompts).into_iter().map(|r| Request {
                sampling: sampled,
                ..r
            });
            ids_of(&run_all(&mut batch, reqs.collect()))
        };
        let a = run_sampled();
        assert_eq!(a, run_sampled());
        assert!(a.iter().zip(prompts).all(|(g, &(_, m))| g.len() == m));
    }
}

fn tapped_step_matches() {
    let mut dec_cfg = DecConfig::toy(1, 16);
    dec_cfg.stack.taps = vec![1, 2];
    let mut mla_cfg = mla::Config::deepseek_small();
    mla_cfg.stack.vocab = 600;
    mla_cfg.stack.max_seqs = 1;
    mla_cfg.stack.max_context = 16;
    mla_cfg.stack.taps = vec![1, 2];
    let graphs = [
        dec_stepper::<Norm, Swiglu>(&dec_cfg),
        mla::stepper::<mla::Moe>(&mla_cfg),
    ];
    let launches = [
        vec![row(0, 3, 0), row(0, 9, 1), row(0, 4, 2)],
        vec![row(0, 7, 3), row(0, 2, 4)],
        // Overwrites position 4 to verify KV rewind.
        vec![row(0, 5, 4), row(0, 1, 5)],
    ];
    for settings in runs() {
        for g in &graphs {
            let w = weights(g, &mut Noise(7));
            let mut engine = open_target(g, &w, 16, &settings);
            let mut store = Store::default();
            for rows in &launches {
                let want = run_kept(g, &w, &mut store, 0, &step_feeds(rows)).unwrap();
                let want_ids: Vec<u32> = want[0]
                    .indices()
                    .unwrap()
                    .iter()
                    .map(|&i| i as u32)
                    .collect();
                let want_taps = want[2].floats().unwrap();
                let (got_ids, got_taps) = engine.step_taps(rows).unwrap();
                assert_eq!(got_ids, want_ids);
                assert_eq!(got_taps.len(), want_taps.len());
                for (a, b) in got_taps.iter().zip(want_taps) {
                    assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} vs {b}");
                }
            }
        }
    }
}
