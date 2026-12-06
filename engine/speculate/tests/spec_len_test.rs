//! Tests for deterministic SpecLen and dual-drafter decoding.

mod common;

use common::{
    collect_ids, gen_ids, host_settings, open_drafter, open_mtp, open_target, req, target_spec,
};
use tessera_engine::{Event, Reason};
use tessera_graph::Graph;
use tessera_models::dflash;
use tessera_models::{mla, mtp};
use tessera_speculate::{BatchMtp, CostModel, DualSelector, SpecLen};
use tessera_testkit::{Noise, weights};

fn toy_dual_graphs(seqs: u64, ctx: u64) -> (Graph, Graph, Graph) {
    let mut t_cfg = mla::Config::deepseek_small();
    (t_cfg.stack.max_seqs, t_cfg.stack.max_context) = (seqs, ctx);
    let spec = target_spec(
        t_cfg.stack.vocab,
        t_cfg.stack.hidden,
        t_cfg.stack.layers,
        false,
    );
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 1, ctx);
    t_cfg.stack.taps = d_cfg
        .tap_layers()
        .into_iter()
        .chain([mtp::tap_layer(&t_cfg)])
        .collect();
    (
        mla::stepper::<mla::Moe>(&t_cfg),
        dflash::stepper::<()>(&d_cfg),
        mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, false)),
    )
}

fn dual_sel() -> DualSelector {
    DualSelector::new(
        SpecLen::adaptive(3, CostModel::dual_dflash()),
        SpecLen::adaptive(2, CostModel::dual_mtp()).with_mtp_seeds(),
    )
    .with_dwell(2)
    .with_probe(2)
}

#[test]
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
}

#[test]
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

fn submit_req(batch: &mut BatchMtp<'_>, p: &[u32], max: usize) -> std::sync::mpsc::Receiver<Event> {
    let (tx, rx) = std::sync::mpsc::channel();
    batch.submit(req(p, max), Box::new(move |e| tx.send(e).is_ok()));
    rx
}

fn assert_done_len(rx: std::sync::mpsc::Receiver<Event>, want: &[u32]) {
    let evs: Vec<_> = rx.try_iter().collect();
    assert_eq!(collect_ids(&evs), want);
    assert_eq!(evs.last(), Some(&Event::Done(Reason::Length)));
}

#[test]
fn batch_dual_streams_prefill() {
    let settings = host_settings();
    let (t_graph, d_graph, m_graph) = toy_dual_graphs(2, 32);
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
        let mut batch = BatchMtp::new_dual(&mut target, &mut dr, &mut mtp_dr, 2, dual_sel())
            .unwrap()
            .with_prefill_chunk(3);
        let rx = submit_req(&mut batch, prompt, 4);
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
    let mut batch = BatchMtp::new_dual(&mut target, &mut dr, &mut mtp_dr, 2, dual_sel())
        .unwrap()
        .with_prefill_chunk(3);
    let rx2 = submit_req(&mut batch, prompt, 4);
    while batch.step().unwrap() {}
    assert_done_len(rx2, &want);
}
