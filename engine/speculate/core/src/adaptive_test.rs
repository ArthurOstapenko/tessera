use crate::adaptive::{BatchAdaptive, Mode, ModeTokens, SlotAsk, StepCost};
use std::collections::HashMap;

#[test]
fn adaptive_budget() {
    let mut cost = StepCost::new((44.0, 8.0, 6.0), Some((256, 8)));
    // Cold capture spike before steady observations is ignored.
    cost.observe(4, 1800.0);
    assert_eq!(cost.observations(), 0);
    for step in 0..40 {
        let rows = [2, 4, 8, 12, 16][step % 5];
        let touched = 256.0 * (1.0 - (1.0 - 8.0 / 256.0f64).powf(0.8 * rows as f64));
        let ms = 50.0 + 1.3 * touched + 0.5 * rows as f64;
        cost.observe(rows, ms);
    }
    assert!(cost.observations() >= 38);
    let p4 = cost.cost(4);
    let p16 = cost.cost(16);
    assert!((p4 - 84.0).abs() < 6.0, "p4={p4}");
    assert!((p16 - 168.0).abs() < 12.0, "p16={p16}");
    // Post-warmup outlier spike does not corrupt learned model.
    cost.observe(4, 900.0);
    assert!((cost.cost(4) - p4).abs() < 1e-6);

    // Fast hardware rescales down cleanly after two steady samples.
    let mut fast = StepCost::new((44.0, 8.0, 6.0), None);
    fast.observe(4, 10.0);
    fast.observe(4, 10.2);
    assert!(fast.cost(4) < 15.0);

    // Dense top_k == experts uses dense cost without NaN.
    let mut dense = StepCost::new((44.0, 8.0, 6.0), Some((8, 8)));
    dense.observe(4, 20.0);
    dense.observe(4, 20.2);
    dense.observe(8, 25.0);
    assert!(dense.cost(4).is_finite() && dense.cost(8).is_finite());

    // Heterogeneous batch gives more drafts to easy slot.
    let mut ctl = BatchAdaptive::new(7, (44.0, 8.0, 6.0), Some((256, 8)));
    ctl.set_tokens(ModeTokens {
        backticks: HashMap::from([(10, "``".into()), (11, "`\n".into())]),
        tool_open: vec![20],
        tool_close: vec![21],
    });
    let mut easy = ctl.new_slot();
    let mut hard = ctl.new_slot();
    easy.scan(ctl.tokens(), &[10, 11]);
    assert_eq!(easy.mode(), Mode::Code);
    for _ in 0..12 {
        ctl.observe(&mut easy, 7, 7);
        ctl.observe(&mut hard, 2, 0);
    }
    let ks = ctl.alloc_drafts(
        (0, 0, 0.0),
        &[
            SlotAsk {
                rates: &easy,
                avail: 7,
                cond: None,
            },
            SlotAsk {
                rates: &hard,
                avail: 7,
                cond: None,
            },
        ],
    );
    assert!(ks[0] > ks[1], "expected easy > hard, got {ks:?}");
    assert!(ks[1] >= 1);

    // Tool markers switch mode cleanly.
    hard.scan(ctl.tokens(), &[20]);
    assert_eq!(hard.mode(), Mode::Tool);
    hard.scan(ctl.tokens(), &[21]);
    assert_eq!(hard.mode(), Mode::Prose);
}

#[test]
fn adaptive_c4_alloc() {
    use tessera_engine_hooks::row_bucket;
    let ask = |r, c| SlotAsk {
        rates: r,
        avail: 7,
        cond: Some(c),
    };
    let (low, hi, med) = ([0.30; 7], [0.90; 7], [0.70; 7]);
    // Low-p C=4 with 14ms draft jump picks k=0.
    let mut ctl = BatchAdaptive::new(7, (24.0, 5.0, 14.0), Some((384, 8)));
    let s = ctl.new_slot();
    assert_eq!(
        ctl.alloc_drafts(
            (0, 0, 0.0),
            &[ask(&s, &low), ask(&s, &low), ask(&s, &low), ask(&s, &low)]
        ),
        [0; 4]
    );
    assert!(ctl.step_cost_for(4, false) + 13.0 < ctl.step_cost_for(4, true));
    // Heterogeneous C=4 allocates drafts to high-p slot only.
    let mut ctl_h = BatchAdaptive::new(7, (24.0, 5.0, 6.0), Some((384, 8)));
    let sh = ctl_h.new_slot();
    let ks_h = ctl_h.alloc_drafts(
        (0, 0, 0.0),
        &[
            ask(&sh, &hi),
            ask(&sh, &low),
            ask(&sh, &low),
            ask(&sh, &low),
        ],
    );
    assert!(ks_h[0] >= 4 && ks_h[1..] == [0, 0, 0], "got {ks_h:?}");
    // Moderate C=4 aligns to a compact `row_bucket` at most 16.
    let mut ctl_m = BatchAdaptive::new(7, (24.0, 5.0, 4.0), Some((384, 8)));
    let sm = ctl_m.new_slot();
    let ks_m = ctl_m.alloc_drafts(
        (0, 0, 0.0),
        &[
            ask(&sm, &med),
            ask(&sm, &med),
            ask(&sm, &med),
            ask(&sm, &med),
        ],
    );
    let rows = 4 + ks_m.iter().sum::<usize>();
    assert!(
        rows == row_bucket(rows) && rows > 4 && rows <= 16,
        "rows={rows} ks={ks_m:?}"
    );
    // Mixed C=8 batch does not starve moderate slots.
    let mut ctl_mix = BatchAdaptive::new(15, (7.0, 0.5, 2.5), Some((256, 8)));
    let smix = ctl_mix.new_slot();
    let (fast, slow) = ([0.92; 15], [0.58; 15]);
    let ask15 = |r, c| SlotAsk {
        rates: r,
        avail: 15,
        cond: Some(c),
    };
    let ks_mix = ctl_mix.alloc_drafts(
        (0, 0, 0.0),
        &[
            ask15(&smix, &fast),
            ask15(&smix, &fast),
            ask15(&smix, &fast),
            ask15(&smix, &fast),
            ask15(&smix, &slow),
            ask15(&smix, &slow),
            ask15(&smix, &slow),
            ask15(&smix, &slow),
        ],
    );
    assert!(
        ks_mix[4..].iter().all(|&k| k >= 2),
        "moderate slots starved: {ks_mix:?}"
    );
}

#[test]
fn auction_wide_drift() {
    let (hi, med, lo) = ([0.92; 8], [0.62; 8], [0.18; 8]);
    let ask = |r, c| SlotAsk {
        rates: r,
        avail: 8,
        cond: Some(c),
    };

    // High-confidence slots win C=16 rows, uncertain prose stays zero.
    let mut c16 = BatchAdaptive::new(6, (14.0, 2.5, 2.9), Some((256, 8)));
    let s16 = c16.new_slot();
    let mut asks16 = Vec::with_capacity(16);
    for i in 0..16 {
        asks16.push(SlotAsk {
            rates: &s16,
            avail: 6,
            cond: Some(if i < 8 { &hi[..6] } else { &lo[..6] }),
        });
    }
    let k16 = c16.alloc_drafts((0, 0, 0.0), &asks16);
    assert!(k16[..8].iter().all(|&k| k >= 4), "hi={:?}", &k16[..8]);
    assert!(k16[8..].iter().all(|&k| k == 0), "lo={:?}", &k16[8..]);

    // C=64 mixed: code deep, moderate non-starved, uncertain prose zero.
    let mut c64 = BatchAdaptive::new(8, (14.0, 1.5, 2.9), Some((256, 8)));
    let s64 = c64.new_slot();
    let mut asks64 = Vec::with_capacity(64);
    for i in 0..64 {
        let p = if i < 16 {
            &hi
        } else if i < 32 {
            &med
        } else {
            &lo
        };
        asks64.push(ask(&s64, p));
    }
    let k64 = c64.alloc_drafts((0, 0, 0.0), &asks64);
    assert!(k64[..16].iter().all(|&k| k >= 3), "code={:?}", &k64[..16]);
    assert!(
        k64[16..32].iter().all(|&k| k >= 1),
        "med={:?}",
        &k64[16..32]
    );
    assert!(k64[32..].iter().all(|&k| k == 0), "lo={:?}", &k64[32..]);

    // EKF adapts to higher per-token slope after long short-context warmup.
    let mut cost = StepCost::new((15.0, 2.5, 2.9), Some((256, 8)));
    for _ in 0..200 {
        for r in [4, 8, 12, 16] {
            let e = 256.0 * (1.0 - (1.0 - 8.0 / 256.0f64).powf(r as f64));
            cost.observe(r, 15.0 + 2.9 + 0.25 * e + 0.2 * r as f64);
        }
    }
    for _ in 0..80 {
        for r in [64, 96, 128] {
            let e = 256.0 * (1.0 - (1.0 - 8.0 / 256.0f64).powf(r as f64));
            cost.observe(r, 15.0 + 2.9 + 0.25 * e + 0.8 * r as f64);
        }
    }
    let e128 = 256.0 * (1.0 - (1.0 - 8.0 / 256.0f64).powf(128.0));
    let want = 15.0 + 2.9 + 0.25 * e128 + 0.8 * 128.0;
    assert!(
        (cost.cost(128) - want).abs() < 15.0,
        "got={} want={want}",
        cost.cost(128)
    );
    let mut c = StepCost::new((20.0, 5.0, 12.0), Some((512, 16)));
    (0..10).for_each(|_| c.observe(8, 65.0));
    let n0 = c.observations();
    c.observe(56, 650.0);
    assert_eq!(c.observations(), n0);
    (0..10).for_each(|_| c.observe(56, 620.0));
    assert!(c.observations() > n0 + 5 && (c.cost(56) - 620.0).abs() < 40.0);
    let mut b = BatchAdaptive::new(7, (24.0, 5.0, 14.0), Some((512, 16)));
    let (sr, m5, b0) = (b.new_slot(), [0.50; 8], [0.05; 8]);
    let a4 = [ask(&sr, &m5), ask(&sr, &m5), ask(&sr, &m5), ask(&sr, &b0)];
    assert_eq!(b.alloc_drafts((0, 0, 0.0), &a4), [0; 4]);
    b.set_sunk_draft(true);
    let k = b.alloc_drafts((0, 0, 0.0), &a4);
    assert!(k[..3].iter().all(|&x| x >= 1) && k[3] == 0);
}

#[test]
fn draft_mode_four() {
    use crate::spec_len::{CostModel, DraftAction, SkipEvent, SkipState, SpecLen};
    use tessera_engine_comm::{Reader, Writer};

    let boot = SpecLen::adaptive(7, CostModel::dflash())
        .with_block_draft()
        .with_allow_zero();
    let tune = |mode: usize, cap: Option<usize>| {
        boot.tuned(&|c, n| match (c, n) {
            ("spec", "draft_mode") => Some(mode),
            ("spec", "max_k") => cap,
            _ => None,
        })
    };
    let cap = tune(4, Some(5));
    assert!(cap.is_adaptive() && !cap.allow_zero() && cap.levels() == [1, 2, 3, 4, 5]);
    assert!(cap.cond(1, Some(0.95_f32.ln())) > cap.cond(1, Some(0.20_f32.ln())));
    // Mode 4 adapts via confidence without k=0 skip or cooldown.
    let (mut m3, mut m4) = (tune(3, None), tune(4, None));
    for r in 1..=8 {
        let ms = 21.0 + 3.0 * (r - 1) as f64;
        assert!(!m3.observe_verify(r, ms) && m3.observe_verify(r, ms));
        assert!(!m4.observe_verify(r, ms) && m4.observe_verify(r, ms));
    }
    assert!(!m3.observe_draft(4.0) && m3.observe_draft(4.0));
    assert!(!m4.observe_draft(4.0) && m4.observe_draft(4.0));
    for i in 0..24 {
        let acc = usize::from(i % 5 == 0);
        m3.observe(4, acc, None);
        m4.observe(4, acc, None);
    }
    assert!(m3.choose(None, 7, 0) == 0 && m4.choose(None, 7, 0) >= 1);
    let (lo, hi) = ([0.15_f32.ln(); 7], [0.95_f32.ln(); 7]);
    let (k_lo, k_hi) = (m4.choose(Some(&lo), 7, 7), m4.choose(Some(&hi), 7, 7));
    assert!(k_lo == 1 && k_hi > k_lo, "k_lo={k_lo} k_hi={k_hi}");
    let mut cd = SkipState::default();
    assert_eq!(cd.step(SkipEvent::Ready(&m3, 7)), DraftAction::Skip);
    assert_eq!(cd.step(SkipEvent::Ready(&m4, 7)), DraftAction::Run);
    let mut w = Writer::default();
    m4.encode(&mut w);
    assert_eq!(SpecLen::decode(&mut Reader(&w.0)), Some(m4.fresh()));
}
