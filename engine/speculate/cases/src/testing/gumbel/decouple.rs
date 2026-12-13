//! Exact 0-TV tests for Gumbel-coupled proposal temperature decoupling (`draft_temp_cap`).

use crate::testing::helpers::assert_chi2;
use tessera_engine_hooks::gumbel::{GumbelKey, decode_lattice, decode_logits};
use tessera_engine_hooks::sample::{Sampler, Sampling, Target, accept};
use tessera_engine_hooks::{Request, ThinkPhase, TokenSeq};

/// Verifies `draft_temp_cap` bounds, two-phase think transitions, and Gumbel 0-TV coupling.
pub(super) fn run_decouple_checks() {
    check_cap_bounds();
    check_gumbel_chi2();
}

fn check_cap_bounds() {
    let cfg = Sampling {
        temperature: 0.6,
        think_temperature: Some(1.0),
        ..Sampling::default()
    };
    assert_eq!(cfg.draft_temp_for(true, None), 1.0);
    assert_eq!(cfg.draft_temp_for(false, None), 0.6);
    assert_eq!(cfg.draft_temp_for(true, Some(0.5)), 0.5);
    assert_eq!(cfg.draft_temp_for(false, Some(0.5)), 0.5);
    assert_eq!(cfg.draft_temp_for(true, Some(0.8)), 0.8);
    assert_eq!(cfg.draft_temp_for(false, Some(0.8)), 0.6);
    let greedy = Sampling {
        temperature: 0.0,
        think_temperature: Some(0.0),
        ..Sampling::default()
    };
    assert_eq!(greedy.draft_temp_for(true, Some(0.5)), 0.0);
    assert_eq!(greedy.draft_temp_for(false, Some(0.5)), 0.0);
    assert_eq!(cfg.draft_temp_for(true, Some(-0.1)), 1.0);
    assert_eq!(cfg.draft_temp_for(true, Some(f32::NAN)), 1.0);
    assert_eq!(cfg.draft_temp_for(true, Some(f32::INFINITY)), 1.0);
    assert_eq!(
        Sampler::new(cfg)
            .with_draft_temp_cap(Some(-1.0))
            .draft_temp_cap,
        None
    );
    assert_eq!(
        Sampler::new(cfg)
            .with_draft_temp_cap(Some(0.5))
            .draft_temp_cap,
        Some(0.5)
    );
}

fn check_gumbel_chi2() {
    let target_logits = [2.1f32, 1.7, 1.3, 0.8, 0.2, -0.4, -1.1, -2.0];
    let flat_draft: [f32; 8] = target_logits.map(|x| x * 0.5);
    let n = 100_000usize;
    for &(t_target, cap, seed) in &[(1.0f32, 0.5f32, 4101u64), (0.6f32, 0.5f32, 4202u64)] {
        let cfg = Sampling {
            temperature: t_target,
            top_p: 0.95,
            top_k: 8,
            min_p: 0.0,
            seed: Some(seed),
            ..Sampling::default()
        };
        let w_target = Sampler::new(cfg).weights(&mut target_logits.clone(), None, &[]);
        let mut counts = vec![0usize; 8];
        let (mut acc_cap, mut acc_none) = (0usize, 0usize);
        let rows = [w_target.clone(), w_target.clone()];
        for pos in 0..n as u64 {
            let key_cap = GumbelKey {
                sampling: cfg,
                think_phase: None,
                seed,
                pos,
                draft_temp_cap: Some(cap),
            };
            let key_none = GumbelKey {
                draft_temp_cap: None,
                ..key_cap
            };
            let d_cap = decode_logits(&flat_draft, None, None, (1, false), &[Some(key_cap)])
                .unwrap()[0]
                .0[0];
            let d_none = decode_logits(&flat_draft, None, None, (1, false), &[Some(key_none)])
                .unwrap()[0]
                .0[0];
            let expected = w_target.draw_gumbel(seed, pos);
            let (a_cap, b_cap) = accept(&[d_cap], Target::Gumbel(&rows, seed, pos));
            let (a_none, b_none) = accept(&[d_none], Target::Gumbel(&rows, seed, pos));
            let emit_cap = if a_cap == 1 { d_cap } else { b_cap };
            let emit_none = if a_none == 1 { d_none } else { b_none };
            // Exact 0-TV: emitted token matches uncapped target draw.
            assert_eq!(emit_cap, expected);
            assert_eq!(emit_none, expected);
            acc_cap += a_cap;
            acc_none += a_none;
            counts[emit_cap as usize] += 1;
        }
        assert_chi2(
            &format!("gumbel_T{t_target}_cap{cap}"),
            &counts,
            n,
            &w_target,
        );
        assert!(acc_cap > acc_none + 2_000);
    }

    // Two-phase `think_temperature -> temperature` with `draft_temp_cap=0.75`.
    let phase = ThinkPhase {
        open: TokenSeq::one(1),
        close: TokenSeq::one(2),
        inside: true,
    };
    let gs = Sampling {
        temperature: 0.6,
        think_temperature: Some(1.0),
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: Some(777),
    };
    let req = Request {
        sampling: gs,
        think_phase: Some(phase),
        ..Request::default()
    };
    let k_off = Sampler::of(&req).with_gumbel(true).gumbel_key(0).unwrap();
    let k_on = Sampler::of(&req)
        .with_gumbel(true)
        .with_draft_temp_cap(Some(0.75))
        .gumbel_key(0)
        .unwrap();
    assert_eq!(
        (k_off.draft_temp_cap, k_off.active_draft_temp()),
        (None, 1.0)
    );
    assert_eq!((k_on.active_temp(), k_on.active_draft_temp()), (1.0, 0.75));
    assert_eq!(k_on.draft_temp_for(false), 0.6);

    let (r0, r1, r2) = (
        [-10.0f32, -10.0, 20.0, -10.0],
        [1.5f32, 1.8, 0.2, 1.7],
        [0.4f32, 1.1, 1.6, 1.2],
    );
    let drafted = decode_logits(
        &[r0, r1, r2].concat(),
        None,
        None,
        (3, false),
        &[Some(k_on)],
    )
    .unwrap()[0]
        .0
        .clone();
    let (lat, _) = decode_lattice(
        &[0, 1, 2, 3].repeat(3),
        &[[r0; 4], [r1; 4], [r2; 4]].concat().concat(),
        3,
        4,
        &[Some(k_on)],
    )
    .pop()
    .unwrap();
    assert_eq!(lat, drafted);
    assert_eq!(drafted[0], 2);
    let mut ver = Sampler::of(&req)
        .with_gumbel(true)
        .with_draft_temp_cap(Some(0.75));
    let mut seq = Sampler::of(&req).with_gumbel(true);
    let (acc, bonus) = ver.verify(&drafted, &mut [r0, r1, r2, r2].concat(), 4, &[], 0);
    let mut emitted = drafted[..acc].to_vec();
    emitted.push(bonus);
    let rows = [r0, r1, r2, r2];
    for (i, &tok) in emitted.iter().enumerate() {
        let want = seq.draw_row(&mut rows[i].clone(), None, &[]);
        assert_eq!(tok, want, "step {i}");
        seq.saw(&[want]);
    }
}
