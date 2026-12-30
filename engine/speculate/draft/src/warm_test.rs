use crate::speculate::TapJob;
use crate::speculate_test::{loaded, spec};
use tessera_engine::Settings;
use tessera_engine_hooks::TapsIn;
use tessera_models::dflash;

#[test]
fn warm_drafter_deep_sampled() {
    let sp = spec(16, 16, 2, true);
    let g = dflash::stepper::<()>(&dflash::Config::toy(&sp, 4, 0, 2, 32768));
    let mut dr = loaded(&g, 32768, 4, 43, &Settings::default());
    let initial = dr.cached_plans();
    dr.warm_buckets(1024, &[4]).unwrap();
    let partial = dr.cached_plans();
    dr.warm(1024).unwrap();
    let warmed = dr.cached_plans();
    assert!(initial < partial && partial < warmed);
    let w = dr.tap_width();
    let (w_gumbel, w_mixed) = (
        dr.draft_wants_for(true, false),
        dr.draft_wants_for(true, true),
    );
    let (taps4, taps12) = (vec![0.1f32; 4 * w], vec![0.1f32; 12 * w]);

    // Solo sampled draft across shallow and deep contexts.
    dr.run_taps(0, 1, 4, 0, TapsIn::Host(&taps4), w_gumbel)
        .unwrap();
    dr.run_taps(0, 1, 7004, 7000, TapsIn::Host(&taps4), w_gumbel)
        .unwrap();
    dr.run_taps(0, 1, 20004, 20000, TapsIn::Host(&taps4), w_gumbel)
        .unwrap();

    // Mixed batch with suffix-bypass flush at deep context.
    let job = |slot, anchor, start, ctx_pos| TapJob {
        slot,
        anchor,
        start,
        ctx_pos,
        taps: TapsIn::Host(&taps12),
        gumbel: None,
    };
    dr.run_taps_batch(&[job(0, 1, 20012, 20000), job(1, 2, 7012, 7000)], w_mixed)
        .unwrap();
    assert_eq!(dr.cached_plans(), warmed);
    assert!(crate::warm::warm_slot_counts(0).is_empty());
    for n in 1..=8 {
        assert_eq!(
            crate::warm::warm_slot_counts(n),
            (1..=n).collect::<Vec<_>>()
        );
    }
    assert_eq!(
        crate::warm::warm_slot_counts(12),
        [1, 2, 3, 4, 5, 6, 7, 8, 12]
    );
    let s128 = crate::warm::warm_slot_counts(128);
    assert_eq!(
        s128,
        [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    );
}

#[test]
fn warm_mru_order() {
    use crate::mtp_draft::MtpDrafter;
    use crate::speculate::{DraftCore, VARY};
    use crate::warm::mtp_warm_items as mi;
    use tessera_engine::testing::host_settings;
    use tessera_graph::DimName::{Context as C, Picks as P, Rows as R, Segments as S, Seqs as Q};
    use tessera_models::{mla, mtp};

    let none = &[tessera_lower::Wants::NONE];
    let rows = |n| mi(n, 1, false, none, &[]).into_iter().map(|x| x.1);
    assert!(rows(1024).eq([32, 64, 128, 256, 512, 16, 8, 4, 3, 2, 1, 1024]));
    assert!(rows(24).eq([8, 4, 3, 2, 1, 16]));
    let has = |c: &mut DraftCore, r, p, s, ctx, w, vary: &[_]| {
        let b = tessera_engine_hooks::context_bucket(ctx, c.context);
        let sz = [(Q, c.slots as u64), (R, r), (C, b), (S, s), (P, p)];
        let k = c.plans.plan_key(&c.graph, 0, w, &sz, vary, &c.device);
        c.plans.peek_plan(&k).is_some()
    };
    let g = dflash::stepper::<()>(&dflash::Config::toy(&spec(16, 16, 2, true), 4, 0, 2, 32768));
    let mut dr = loaded(&g, 32768, 4, 43, &Settings::default());
    dr.warm(1024).unwrap();
    let n = (dr.cached_plans() / 4).max(16);
    assert!(dr.core.plans.trim_to(n, usize::MAX) > 0);
    let s = dr.draft_wants_for(true, false);
    let m = dr.draft_wants_for(true, true);
    let c = &mut dr.core;
    assert!(has(c, 1024, 1, 1, 1028, s, &VARY) && has(c, 4, 1, 1, 8, s, &VARY));
    assert!(!has(c, 64, 4, 4, 65536, m, &VARY));
    let mut cfg = tessera_speculate_cases::testing::mla_cfg(true, 64);
    (cfg.stack.vocab, cfg.stack.max_seqs) = (128, 4);
    let mg = mtp::stepper::<mla::Moe>(&mtp::config(&cfg, false));
    let mut d = MtpDrafter::open(mg, 64, &Default::default(), &host_settings()).unwrap();
    d.warm(64).unwrap();
    assert!(d.core.plans.trim_to(12, usize::MAX) > 0);
    let (w, dy) = (d.wants(), &[C, S]);
    assert!(has(&mut d.core, 64, 1, 1, 64, w, dy) && has(&mut d.core, 1, 1, 1, 1, w, dy));
    assert!(!has(&mut d.core, 32, 4, 4, 32, w, dy));
}
