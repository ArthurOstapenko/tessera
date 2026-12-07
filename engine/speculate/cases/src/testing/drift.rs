//! Regression tests for adaptive DFlash timing calibration and drift immunity.

use tessera_engine::comm::{Reader, Writer};
use tessera_speculate_core::spec_len::{
    CostModel, DFlashTiming, DraftAction, SkipCooldown, SpecLen,
};

fn mk_policy() -> SpecLen {
    SpecLen::adaptive(7, CostModel::dual_dflash())
        .with_block_draft()
        .with_fine_levels()
        .with_conf_prior()
        .with_allow_zero()
}

/// Verifies linear and pow2 Kimi prose calibration from `#2250`.
pub fn kimi_prose_calibration() {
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
    let (fix_tps, _, _) = sim(fixed(), true, false, &lin);
    let (cal_tps, cal_k, cal_s) = sim(mk_policy(), true, true, &lin);
    let (nlp_tps, nlp_k, _) = sim(mk_policy(), false, true, &lin);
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
    let (unc_p2, _, _) = sim(mk_policy(), true, false, &p2);
    let (cal_p2, _, p2_s) = sim(mk_policy(), true, true, &p2);
    assert!(
        cal_p2 > fix_p2 + 2.0 && cal_p2 >= unc_p2,
        "{cal_p2:.2} {unc_p2:.2} {fix_p2:.2}"
    );
    assert_eq!(p2_s.choose(Some(&[(0.06f32).ln(); 7]), 7, 7), 0);
}

/// Verifies concave Kimi calibration has zero drift over 600+ steps.
pub fn kimi_concave_no_drift() {
    // Concave Kimi verify curve and 8 ms draft.
    const V: [f64; 9] = [0.0, 98.0, 118.0, 131.0, 142.0, 152.0, 162.0, 171.0, 180.0];
    const DRAFT: f64 = 8.0;

    // Concave extrapolation from M=1,2 avoids linear +58 ms overestimate.
    let mut two = mk_policy();
    for &(r, ms) in &[(1, 98.0), (1, 98.0), (2, 118.0), (2, 118.0)] {
        two.observe_verify(r, ms);
    }
    assert!(two.verify_ms(4) < 150.0, "m4={}", two.verify_ms(4));
    assert!(two.verify_ms(8) < 192.0, "m8={}", two.verify_ms(8));

    let run_prompt =
        |policy: &mut SpecLen, seed: u64, steps: usize, p: f64, ctx_add: f64, spikes: bool| {
            let mut rng = seed;
            let mut next_u = || -> f64 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((rng >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
            };
            let mut spec = policy.fresh();
            let mut cd = SkipCooldown::default();
            let (mut tok, mut ms, mut dr, mut skips) = (0.0, 0.0, 0usize, 0usize);
            for s in 0..steps {
                // Symmetric step spread matching prose and code variance.
                let spread = (0.96 - p).min(p - 0.20).clamp(0.0, 0.16);
                let step_p = if p < 0.15 {
                    p
                } else if next_u() < 0.5 {
                    p + spread
                } else {
                    p - spread
                };
                let mut ps = [0.0f64; 7];
                let mut lps = [0.0f32; 7];
                for j in 0..7 {
                    let pj = (step_p - 0.015 * j as f64).clamp(0.05, 0.96);
                    ps[j] = pj;
                    lps[j] = (pj as f32).ln();
                }
                let action = cd.decide(&spec, 7);
                let (k, d_ms) = if action == DraftAction::Skip {
                    skips += 1;
                    (0, 0.0)
                } else {
                    spec.observe_draft(DRAFT);
                    (spec.choose_for(action, Some(&lps), 7, 7), DRAFT)
                };
                let jitter = 1.0 + (next_u() - 0.5) * 0.06;
                let spike = if spikes && s % 31 == 17 { 65.0 } else { 0.0 };
                let v_ms = (V[k + 1] + ctx_add) * jitter + spike;
                let mut acc = 0usize;
                for &pj in &ps[..k] {
                    if next_u() < pj {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                if k > 0 {
                    spec.observe(k, acc, Some(&lps));
                }
                spec.observe_verify(k + 1, v_ms);
                cd.on_step_result(&spec, 7, action, k, acc);
                tok += (1 + acc) as f64;
                ms += d_ms + v_ms;
                dr += k;
            }
            policy.absorb_timing(spec.timing());
            (tok / (ms / 1000.0), dr as f64 / steps as f64, skips)
        };

    // Baseline fixed k=3 on the exact same prose prompt.
    let mut fix3 = SpecLen::fixed(3)
        .with_cost(CostModel::dual_dflash())
        .with_block_draft();
    let (fix3_tps, _, _) = run_prompt(&mut fix3, 0x5EED_2250_0001, 120, 0.65, 0.0, true);

    // 600+ prose steps across context shifts and RoCE spikes.
    let mut policy = mk_policy();
    let (p1_tps, p1_k, _) = run_prompt(&mut policy, 0x5EED_2250_0001, 120, 0.65, 0.0, true);
    for (i, &ctx_add) in [5.0, 12.0, 22.0, 30.0].iter().enumerate() {
        let (_, k_mid, sk_mid) = run_prompt(
            &mut policy,
            0x5EED_2250_0010 + i as u64,
            120,
            0.62,
            ctx_add,
            true,
        );
        assert!(
            (2.2..=5.0).contains(&k_mid) && sk_mid == 0,
            "shifted ctx +{ctx_add} collapsed: k={k_mid:.2}, skips={sk_mid}"
        );
    }
    let (p6_tps, p6_k, p6_skips) = run_prompt(&mut policy, 0x5EED_2250_0001, 120, 0.65, 0.0, true);
    assert!(
        p6_tps >= 16.9 && p6_tps >= fix3_tps && p6_tps >= p1_tps * 0.96,
        "prose drift: fix3={fix3_tps:.2}, p1={p1_tps:.2} (k={p1_k:.2}) -> p6={p6_tps:.2} (k={p6_k:.2})"
    );
    assert!(
        (2.4..=5.2).contains(&p6_k) && p6_skips == 0,
        "prose k collapsed: k={p6_k:.2}, skips={p6_skips}"
    );
    for (r, &true_v) in V.iter().enumerate().skip(1) {
        assert!(
            (policy.verify_ms(r) - true_v).abs() < 8.0,
            "bucket {r}: est={:.1} vs true={true_v:.1}",
            policy.verify_ms(r),
        );
    }

    // Adapts UP to k=5..7 on code (>22 tok/s).
    let (code_tps, code_k, code_skips) =
        run_prompt(&mut policy, 0x5EED_2250_0020, 120, 0.88, 0.0, true);
    assert!(
        code_tps > 22.0 && code_k >= 5.0 && code_skips == 0,
        "code upshift failed: {code_tps:.2} tok/s, k={code_k:.2}"
    );

    // Skips cleanly when acceptance collapses (p < 0.10).
    let (zero_tps, zero_k, zero_skips) =
        run_prompt(&mut policy, 0x5EED_2250_0030, 120, 0.05, 0.0, false);
    assert!(
        zero_skips >= 75 && zero_k < 0.5 && zero_tps > 9.0,
        "zero skip failed: {zero_tps:.2} tok/s, k={zero_k:.2}, skips={zero_skips}"
    );

    // Recovers cleanly back to prose after code and skip prompts.
    let (rec_tps, rec_k, rec_skips) =
        run_prompt(&mut policy, 0x5EED_2250_0001, 120, 0.65, 0.0, true);
    assert!(
        rec_tps >= 16.9 && (2.4..=5.2).contains(&rec_k) && rec_skips == 0,
        "post-skip recovery failed: {rec_tps:.2} tok/s, k={rec_k:.2}, skips={rec_skips}"
    );

    // Wire encode/decode keeps identical verify curve across ranks.
    let mut w = Writer::default();
    policy.encode(&mut w);
    let dec = SpecLen::decode(&mut Reader(&w.0)).expect("decode");
    for r in 1..=8 {
        assert!((policy.verify_ms(r) - dec.verify_ms(r)).abs() < 1e-9);
    }

    check_timing_edge_cases();
}

fn check_timing_edge_cases() {
    // Bucket-local reseed and recovery never alter untouched buckets.
    let mut reseed = mk_policy();
    for &(r, ms) in &[(1, 98.0), (1, 98.0), (2, 118.0), (2, 118.0)] {
        reseed.observe_verify(r, ms);
    }
    for _ in 0..3 {
        reseed.observe_verify(2, 200.0);
    }
    for _ in 0..128 {
        reseed.observe_verify(2, 118.0);
    }
    assert!(
        (reseed.verify_ms(1) - 98.0).abs() < 1e-6 && (reseed.verify_ms(2) - 118.0).abs() < 0.5,
        "spike-return corrupted m1: m1={:.1}, m2={:.1}",
        reseed.verify_ms(1),
        reseed.verify_ms(2),
    );

    // Sub-ms buckets stay exact under neighbor updates.
    let mut sub = mk_policy();
    for &(r, ms) in &[(1, 0.04), (1, 0.04), (2, 0.06), (2, 0.06)] {
        sub.observe_verify(r, ms);
    }
    sub.observe_verify(2, 0.061);
    sub.observe_verify(2, 0.061);
    assert!(
        (sub.verify_ms(1) - 0.04).abs() < 1e-9,
        "sub-ms m1 corrupted: {}",
        sub.verify_ms(1),
    );

    // Sparse high-bucket anchors are never overridden by fitted gaps.
    let mut sparse = mk_policy();
    for &(r, ms) in &[(7, 98.0), (7, 98.0), (8, 180.0), (8, 180.0)] {
        sparse.observe_verify(r, ms);
    }
    assert!(
        (sparse.verify_ms(7) - 98.0).abs() < 1e-6 && (sparse.verify_ms(8) - 180.0).abs() < 1e-6,
        "sparse anchors clobbered: m7={:.1}, m8={:.1}",
        sparse.verify_ms(7),
        sparse.verify_ms(8),
    );

    // Leading extrapolation stays monotonic for sub-millisecond anchors.
    let mut tiny = mk_policy();
    tiny.observe_verify(2, 0.04);
    tiny.observe_verify(2, 0.04);
    assert!(
        tiny.verify_ms(1) <= tiny.verify_ms(2),
        "non-monotonic sub-ms: m1={} > m2={}",
        tiny.verify_ms(1),
        tiny.verify_ms(2),
    );

    // Ancient stale buckets cannot outweigh fresh measurements in PAVA.
    let mut stale = mk_policy();
    for r in 1..=8 {
        let ms = 280.0 + 10.0 * r as f64;
        stale.observe_verify(r, ms);
        stale.observe_verify(r, ms);
    }
    for _ in 0..400 {
        stale.observe_verify(8, 125.0);
    }
    assert!(
        (stale.verify_ms(8) - 125.0).abs() < 2.0,
        "stale buckets outweighed fresh m8={:.1}",
        stale.verify_ms(8),
    );

    // Expired stale two-point outlier does not lock policy at k=0.
    let mut exp2 = mk_policy();
    exp2.observe_verify(2, 300.0);
    exp2.observe_verify(2, 300.0);
    for _ in 0..800 {
        exp2.observe_verify(1, 98.0);
    }
    exp2.observe_draft(8.0);
    exp2.observe_draft(8.0);
    assert!(
        exp2.verify_ms(8) < 250.0 && exp2.choose(None, 7, 0) > 0,
        "expired 2-point outlier stuck: m8={:.1}, k={}",
        exp2.verify_ms(8),
        exp2.choose(None, 7, 0),
    );

    // Stationary measured buckets stay exact under repeated single-bucket hits.
    let mut stat = mk_policy();
    for &(r, ms) in &[(1, 98.0), (2, 145.0), (3, 160.0), (4, 170.0)] {
        stat.observe_verify(r, ms);
        stat.observe_verify(r, ms);
    }
    for _ in 0..200 {
        stat.observe_verify(2, 145.0);
    }
    assert!(
        (stat.verify_ms(1) - 98.0).abs() < 1e-6,
        "stationary m1 drifted: {:.2}",
        stat.verify_ms(1),
    );

    // Evicted stale long-context buckets never re-enter past step 65.
    let mut no_reenter = mk_policy();
    for &(r, ms) in &[(3, 161.0), (8, 210.0)] {
        no_reenter.observe_verify(r, ms);
        no_reenter.observe_verify(r, ms);
    }
    for _ in 0..70 {
        no_reenter.observe_verify(2, 118.0);
        no_reenter.observe_verify(4, 142.0);
    }
    let m8_at_64 = no_reenter.verify_ms(8);
    for _ in 0..80 {
        no_reenter.observe_verify(4, 142.0);
    }
    assert!(
        (no_reenter.verify_ms(8) - m8_at_64).abs() < 1.0 && no_reenter.verify_ms(8) < 195.0,
        "stale m8 re-entered: before={m8_at_64:.1}, after={:.1}",
        no_reenter.verify_ms(8),
    );

    // Request-end finish never resurrects an evicted bucket.
    for rank in [None, Some(0)] {
        let mut pol = mk_policy();
        for _ in 0..10 {
            pol.observe_verify(8, 300.0);
        }
        let timing = DFlashTiming::new(rank, false, &pol);
        let mut req = pol.fresh();
        for _ in 0..40 {
            timing.observe_verify(&mut req, 2, 118.0);
            timing.observe_verify(&mut req, 4, 142.0);
        }
        for _ in 0..40 {
            timing.observe_verify(&mut req, 4, 142.0);
        }
        timing.observe_verify(&mut req, 8, 180.0);
        timing.finish(&mut pol);
        assert!(
            pol.timing().verify_ms(8).is_none() && pol.verify_ms(8) < 200.0,
            "finish resurrected evicted m8 for {rank:?}: {:.1}",
            pol.verify_ms(8),
        );
    }

    // Plateau probes re-arm cooldown instead of spinning forever at k=1.
    let mut plat = mk_policy();
    for &(r, ms) in &[(1, 98.0), (1, 98.0), (2, 300.0), (2, 300.0)] {
        plat.observe_verify(r, ms);
    }
    plat.observe_draft(8.0);
    plat.observe_draft(8.0);
    for _ in 0..10 {
        plat.observe(7, 0, None);
    }
    let mut pcd = SkipCooldown::default();
    assert_eq!(pcd.decide(&plat, 7), DraftAction::Skip);
    pcd.on_step_result(&plat, 7, DraftAction::Probe, 1, 1);
    assert_eq!(pcd.decide(&plat, 7), DraftAction::Probe);
    pcd.on_step_result(&plat, 7, DraftAction::Probe, 1, 1);
    assert_eq!(pcd.decide(&plat, 7), DraftAction::Skip);
}
