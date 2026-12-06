use crate::adaptive::{BatchAdaptive, Mode, ModeTokens, SlotAsk, StepCost};
use crate::spec_len::{CostModel, SpecLen};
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
fn kimi_prose_calibration() {
    // Live Kimi-K3.1-Pro c1_prose accepted_hist over 91 verify steps.
    let mut rem = [26usize, 24, 17, 12, 2, 3, 2, 5];
    let mut trace = Vec::with_capacity(91);
    while trace.len() < 91 {
        for (a, count) in rem.iter_mut().enumerate() {
            if *count > 0 {
                *count -= 1;
                trace.push(a);
            }
        }
    }
    let step_lps = |step: usize, acc: usize| -> [f32; 7] {
        let noisy = step.is_multiple_of(5);
        std::array::from_fn(|j| {
            let p: f32 = if j < acc {
                if noisy { 0.70 } else { 0.88 - 0.02 * j as f32 }
            } else if j == acc {
                if acc == 0 && !noisy {
                    0.08
                } else if noisy {
                    0.55
                } else {
                    0.24
                }
            } else {
                0.20
            };
            p.ln()
        })
    };
    let sim = |mut spec: SpecLen, use_lp: bool, cal: bool, vf: &dyn Fn(usize) -> f64| {
        let (mut tok, mut ms, mut dr) = (0.0f64, 0.0f64, 0usize);
        for pass in 0..2usize {
            for (i, &acc) in trace.iter().enumerate() {
                let lps = step_lps(pass * 91 + i, acc);
                let lp = use_lp.then_some(lps.as_slice());
                let k = spec.choose(lp, 7, 7);
                let got = acc.min(k);
                let v_ms = vf(k + 1);
                if pass == 1 {
                    (tok, ms, dr) = (tok + (1 + got) as f64, ms + v_ms + 6.0, dr + k);
                }
                if k > 0 {
                    spec.observe(k, got, lp);
                }
                if cal {
                    spec.observe_verify(k + 1, v_ms);
                    spec.observe_draft(6.0);
                }
            }
        }
        (tok / (ms / 1000.0), dr as f64 / 91.0, spec)
    };
    let lin = |rows: usize| 92.0 + 11.0 * (rows - 1) as f64;
    let p2 = |rows: usize| 92.0 + 11.0 * (rows.next_power_of_two() - 1) as f64;
    let fixed = || {
        SpecLen::fixed(7)
            .with_cost(CostModel::dual_dflash())
            .with_block_draft()
    };
    let adp = || {
        SpecLen::adaptive(7, CostModel::dual_dflash())
            .with_block_draft()
            .with_fine_levels()
            .with_conf_prior()
            .with_allow_zero()
    };
    let (fix_tps, _, _) = sim(fixed(), true, false, &lin);
    let (cal_tps, cal_k, cal_s) = sim(adp(), true, true, &lin);
    let (nlp_tps, nlp_k, _) = sim(adp(), false, true, &lin);
    assert!(
        cal_tps > fix_tps + 2.5 && cal_k < 4.5,
        "{cal_tps:.2} vs {fix_tps:.2}"
    );
    assert!(
        nlp_tps > fix_tps + 1.5 && nlp_k < 4.5,
        "{nlp_tps:.2} vs {fix_tps:.2}"
    );
    assert!((cal_s.verify_ms(1) - 92.0).abs() < 3.0 && (cal_s.draft_ms(7) - 6.0).abs() < 0.5);
    let (fix_p2, _, _) = sim(fixed(), true, false, &p2);
    let (unc_p2, _, _) = sim(adp(), true, false, &p2);
    let (cal_p2, _, p2_s) = sim(adp(), true, true, &p2);
    assert!(
        cal_p2 > fix_p2 + 2.0 && cal_p2 >= unc_p2,
        "{cal_p2:.2} {unc_p2:.2} {fix_p2:.2}"
    );
    assert_eq!(p2_s.choose(Some(&[(0.06f32).ln(); 7]), 7, 7), 0);
}
