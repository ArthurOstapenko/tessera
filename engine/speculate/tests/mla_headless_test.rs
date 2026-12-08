//! Headless host-embed MLA MTP speculative decoding parity (TP=2).

mod common;

use common::{
    asks, collect_ids, gen_ids, greedy_answers, host_settings, loopback_links, mla_cfg, open_mtp,
    open_ranked_target, open_target, ple_file, req, run_all, spec_events, stored, two_place,
};
use tessera_engine::{Event, PleStore, Reason, Recipe, Settings};
use tessera_graph::Graph;
use tessera_models::{mla, mtp};
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter, MtpSpeculate};
use tessera_testkit::{Noise, Scratch, weights};

fn small_mla_cfg() -> mla::Config {
    let mut cfg = mla_cfg(true, 64);
    (cfg.stack.vocab, cfg.stack.max_seqs) = (128, 2);
    cfg
}

fn ranked_mtp(
    g: &Graph,
    seed: u64,
    ctx: usize,
    settings: &Settings,
    sums: Box<dyn tessera_engine::comm::Transport>,
) -> MtpDrafter {
    let mut dr = MtpDrafter::open_ranked(
        g.clone(),
        ctx,
        (&Recipe::default(), settings),
        two_place(true),
        sums,
    )
    .unwrap();
    let ws = stored(&weights(g, &mut Noise(seed)));
    for (i, w) in ws.iter().enumerate() {
        dr.load_weight(i as u32, w).unwrap();
    }
    dr
}

#[test]
fn headless_ple_tp_matches() {
    let cfg = small_mla_cfg();
    let base_g = mla::stepper::<mla::Moe>(&cfg);
    let host_g = mla::stepper_host_embed::<mla::Moe>(&cfg);
    let mtp_g = mtp::headless_host_embed::<mla::Moe>(&mtp::config(&cfg, true));
    let base_t = weights(&base_g, &mut Noise(97));
    let (vocab, hidden) = (cfg.stack.vocab as usize, cfg.stack.hidden as usize);
    let dir = Scratch::new("mla-ple-tp");
    let ple = ple_file(&dir, base_t[0].floats().unwrap(), vocab, hidden);
    let body_t = base_t[1..].to_vec();
    let settings = host_settings();
    let mut baseline = open_target(&base_g, &base_t, 24, &settings);
    let prompts: &[(&[u32], usize)] = &[(&[2, 6, 1, 9], 7), (&[4, 1, 5, 3], 7), (&[8, 3, 7], 6)];
    let expected = greedy_answers(&mut baseline, prompts);

    let [[s0, s1], [c0, c1]] = loopback_links();
    let (bg_f, hg_f, mg_f, ple_f, s_f) = (
        base_g.clone(),
        host_g.clone(),
        mtp_g.clone(),
        ple.clone(),
        settings.clone(),
    );
    let follower = std::thread::spawn(move || {
        let [ts, ms] = Drafter::share_transport(Box::new(s1));
        let bt = weights(&bg_f, &mut Noise(97));
        let bw = stored(&bt[1..]);
        let mut te = open_ranked_target(hg_f, 24, &s_f, two_place(true), (ts, c1), &bw);
        te.set_ple(PleStore::open(ple_f).unwrap());
        let mut dr = ranked_mtp(&mg_f, 101, 24, &s_f, ms);
        BatchMtp::new(&mut te, &mut dr, 2)
            .unwrap()
            .with_prefill_chunk(3)
            .follow()
            .unwrap();
    });

    let [ts, ms] = Drafter::share_transport(Box::new(s0));
    let bw = stored(&body_t);
    let mut target = open_ranked_target(host_g, 24, &settings, two_place(true), (ts, c0), &bw);
    target.set_ple(PleStore::open(ple).unwrap());
    assert!(!target.stateful(), "direct host embed must stay stateless");
    let mut drafter = ranked_mtp(&mtp_g, 101, 24, &settings, ms);
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(3);
    let got = run_all(&mut batch, asks(prompts));
    drop(batch);
    target.dismiss().unwrap();
    follower.join().unwrap();

    for (evs, want) in got.iter().zip(&expected) {
        assert_eq!(&collect_ids(evs), want);
        assert_eq!(evs.last(), Some(&Event::Done(Reason::Length)));
    }
}

#[test]
fn solo_headless_ple() {
    let mut cfg = small_mla_cfg();
    cfg.stack.max_seqs = 1;
    let base_g = mla::stepper::<mla::Moe>(&cfg);
    let host_g = mla::stepper_host_embed::<mla::Moe>(&cfg);
    let mtp_g = mtp::headless_host_embed::<mla::Moe>(&mtp::config(&cfg, true));
    let base_t = weights(&base_g, &mut Noise(71));
    let mtp_t = weights(&mtp_g, &mut Noise(73));
    let (vocab, hidden) = (cfg.stack.vocab as usize, cfg.stack.hidden as usize);
    let dir = Scratch::new("mla-ple-solo");
    let ple = ple_file(&dir, base_t[0].floats().unwrap(), vocab, hidden);
    let settings = host_settings();
    let mut baseline = open_target(&base_g, &base_t, 24, &settings);
    let mut target = open_target(&host_g, &base_t[1..], 24, &settings);
    target.set_ple(PleStore::open(ple).unwrap());
    assert!(!target.stateful(), "direct host embed must stay stateless");
    let mut drafter = open_mtp(&mtp_g, &mtp_t, 24, &settings);
    let prompt = [3u32, 9, 4, 11];
    let mut sp = MtpSpeculate::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(2);
    let (got, _) = spec_events(|e| sp.generate(req(&prompt, 8), e));
    assert_eq!(collect_ids(&got), gen_ids(&mut baseline, req(&prompt, 8)));
}
