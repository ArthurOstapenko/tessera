//! Parity checks for device-side D2D tap staging across skip cooldowns.

use super::{asks, ids_of, ranks, run_all};
use super::{open_dflash as open_dr, open_tp_pair, spec_events, toy_dflash_pair};
use tessera_engine::comm::Sockets;
use tessera_engine::testing::{collect_ids, gen_ids, open_target, req};
use tessera_engine_hooks::{Hooks, Row, TapsIn};
use tessera_speculate::{CostModel, SpecLen, Speculate};
use tessera_speculate_core::spec_len::StagedTaps;
use tessera_speculate_flash::BatchDFlash;
use tessera_testkit::{Noise, weights};

/// Builds an adaptive policy tuned to trigger `k=0` skips.
pub fn fast_skip_policy(max_k: usize, allow_zero: bool) -> SpecLen {
    let cost = CostModel {
        base_ms: 4.5,
        per_row_ms: 0.35,
        draft_round_ms: 4.0,
        draft_each_ms: 0.0,
    };
    let mut sl = SpecLen::adaptive(max_k, cost).with_pow2_levels();
    for _ in 0..2 {
        for &(r, ms) in &[(1, 4.5), (2, 5.3), (4, 6.4)] {
            sl.observe_verify(r, ms);
        }
        sl.observe_draft(4.0);
    }
    if allow_zero { sl.with_allow_zero() } else { sl }
}

fn drain_batch(batch: &mut BatchDFlash<'_>, prompts: &[(&[u32], usize)]) -> Vec<Vec<u32>> {
    ids_of(&run_all(batch, asks(prompts)))
}

/// Checks stage counts for caps 32, 0 and 2.
fn check_stages(tag: &str, gpu: bool, stats: [(u64, u64); 3]) {
    let want = [(gpu, false), (false, gpu), (gpu, gpu)];
    for (got, (dev, host)) in stats.into_iter().zip(want) {
        assert_eq!((got.0 > 0, got.1 > 0), (dev, host), "{tag} {stats:?}");
    }
}

/// Turns overlap off. Overlap ingests taps, so skips stage none.
fn no_overlap(_: &str, name: &str) -> Option<usize> {
    (name == "dflash_overlap").then_some(0)
}

/// Verifies D2D tap staging parity on CPU, GPU, and TP=2.
pub fn dflash_staged_d2d_parity() {
    let (t_graph, d_graph) = toy_dflash_pair(2, 48);
    let (t_w, d_w) = (
        weights(&t_graph, &mut Noise(127)),
        weights(&d_graph, &mut Noise(131)),
    );
    let prompts: [(&[u32], usize); 2] = [(&[2, 6, 1, 4], 20), (&[7, 3, 5], 20)];
    for settings in tessera_run_device::testing::runs() {
        let mut base = open_target(&t_graph, &t_w, 48, &settings);
        let wants: Vec<Vec<u32>> = prompts
            .iter()
            .map(|&(p, m)| gen_ids(&mut base, req(p, m)))
            .collect();
        let is_gpu = settings.gpu().is_some();
        {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_dr(&d_graph, &d_w, 48, &settings);
            let w_taps = te.tap_width().unwrap();
            let mut s_d2d = StagedTaps::new(0, 32);
            let mut s_host = StagedTaps::new(0, 0);
            let mut s_ovf = StagedTaps::new(1, 2);
            for (step, toks) in [[2u32, 6, 1].as_slice(), &[4, 7], &[3, 5]]
                .iter()
                .enumerate()
            {
                let rows: Vec<Row> = toks
                    .iter()
                    .enumerate()
                    .map(|(j, &tok)| Row {
                        slot: 0,
                        position: (step * 3 + j) as u32,
                        token: tok,
                    })
                    .collect();
                let raw = te.step_taps_only(&rows).unwrap();
                let (mut c0, mut c1, mut c2) = (None, None, None);
                let (off, keep) = if step == 0 { (1, 2) } else { (0, toks.len()) };
                let r_mut = dr.runner_mut();
                s_d2d
                    .push_slice(r_mut, te.runner(), &raw, &mut c0, (off, keep, w_taps))
                    .unwrap();
                s_host
                    .push_slice(r_mut, te.runner(), &raw, &mut c1, (off, keep, w_taps))
                    .unwrap();
                s_ovf
                    .push_slice(r_mut, te.runner(), &raw, &mut c2, (off, keep, w_taps))
                    .unwrap();
            }
            assert!(s_d2d.is_device() == is_gpu && !s_host.is_device() && !s_ovf.is_device());
            let r_mut = dr.runner_mut();
            s_d2d.drain_host(r_mut, w_taps).unwrap();
            let (TapsIn::Host(a), TapsIn::Host(b), TapsIn::Host(c)) = (
                s_d2d.as_in().unwrap(),
                s_host.as_in().unwrap(),
                s_ovf.as_in().unwrap(),
            ) else {
                panic!("expected drained host slices");
            };
            assert_eq!(a.len(), 6 * w_taps);
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            assert!(a.iter().zip(c).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        let run_solo = |cap: usize| {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_dr(&d_graph, &d_w, 48, &settings);
            dr.set_stage_cap(cap);
            let sl = fast_skip_policy(3, true);
            let (ev, _) = spec_events(|e| {
                Speculate::new(&mut te, &mut dr)
                    .unwrap()
                    .with_spec_len(sl)
                    .with_knobs(no_overlap)
                    .generate(req(prompts[0].0, prompts[0].1), e)
            });
            (collect_ids(&ev), dr.launches(), dr.stage_stats())
        };
        let (ids_d2d, l_d2d, s_d2d) = run_solo(32);
        let (ids_host, l_host, s_host) = run_solo(0);
        let (ids_ovf, l_ovf, s_ovf) = run_solo(2);
        assert_eq!(ids_d2d, wants[0]);
        assert_eq!(ids_host, wants[0]);
        assert_eq!(ids_ovf, wants[0]);
        assert!(l_d2d < 15 && l_host < 15 && l_ovf < 15);
        check_stages("solo", is_gpu, [s_d2d, s_host, s_ovf]);
        let run_batch = |cap: usize| {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_dr(&d_graph, &d_w, 48, &settings);
            dr.set_stage_cap(cap);
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true))
                .with_knobs(no_overlap)
                .with_prefill_chunk(3);
            let outs = drain_batch(&mut batch, &prompts);
            (outs, dr.launches(), dr.stage_stats())
        };
        let (bo_d2d, bl_d2d, bs_d2d) = run_batch(32);
        let (bo_host, bl_host, bs_host) = run_batch(0);
        let (bo_ovf, bl_ovf, bs_ovf) = run_batch(2);
        assert_eq!(bo_d2d, wants);
        assert_eq!(bo_host, wants);
        assert_eq!(bo_ovf, wants);
        assert!(bl_d2d < 25 && bl_host < 25 && bl_ovf < 25);
        check_stages("batch", is_gpu, [bs_d2d, bs_host, bs_ovf]);
        if is_gpu {
            let open = |_, s: Sockets, c| {
                open_tp_pair(
                    (&t_graph, 127),
                    (&d_graph, 131),
                    &settings,
                    (Box::new(s), c),
                )
            };
            let skip = || fast_skip_policy(3, true);
            let (l_stats, f_stats) = ranks(
                open,
                |(te, dr)| {
                    let mut batch = BatchDFlash::new(te, dr).unwrap().with_spec_len(skip());
                    assert_eq!(drain_batch(&mut batch, &prompts), wants);
                    te.dismiss().unwrap();
                    dr.stage_stats()
                },
                |(te, dr)| {
                    let b = BatchDFlash::new(te, dr).unwrap();
                    b.with_spec_len(skip()).follow().unwrap();
                    dr.stage_stats()
                },
            );
            assert!(l_stats.0 > 0 && l_stats.1 == 0, "tp0={l_stats:?}");
            assert!(f_stats.0 > 0 && f_stats.1 == 0, "tp1={f_stats:?}");
        }
    }
}
