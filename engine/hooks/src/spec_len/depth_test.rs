use super::{CostModel, LoadDepth, ProbeHold, SpecLen, batch_should_chain, prune_batch_depths};

const SLOTS8: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

fn timed(ranks: &mut [LoadDepth; 2], streams: usize, depth: usize, ms: f64) {
    ranks[0].time(streams, depth, ms);
    let sent = ranks[0].take().expect("timed");
    assert_eq!(ranks[1].take(), None);
    ranks.iter_mut().for_each(|r| r.observe(sent));
}

fn pick(ranks: &mut [LoadDepth; 2], specs: &[&SpecLen]) -> usize {
    let a = ranks[0].pick(specs.iter().copied(), 2);
    assert_eq!(ranks[1].pick(specs.iter().copied(), 2), a);
    a
}

fn spec_rate(max_k: usize, acc: f64) -> SpecLen {
    let mut s = SpecLen::fixed(max_k).with_mtp_seeds();
    s.seed = [acc; SpecLen::MAX_K + 1];
    s.seed[0] = 0.0;
    s
}

fn split(l: &mut LoadDepth, n: usize, vr: usize, vm: f64, ds: &[usize], dm: Option<f64>) {
    l.time_split(n, vr, vm, ds, dm);
    if let Some(m) = l.take() {
        l.observe(m);
    }
}

fn cal_ranks(mid_ds: &[usize], mid_ms: f64, full_ms: f64) -> [LoadDepth; 2] {
    let mut ranks = [LoadDepth::new(64), LoadDepth::new(64)];
    let pts = [
        (8, 34.0, &[0; 8][..], 4.0),
        (12, 38.0, &[1, 1, 1, 1, 0, 0, 0, 0], 9.0),
        (16, 45.0, mid_ds, mid_ms),
        (24, 57.0, &[4, 4, 4, 4, 0, 0, 0, 0], 18.0),
        (32, full_ms, &[4; 8], 26.0),
    ];
    for _ in 0..2 {
        for &(vrows, vms, ds, dms) in &pts {
            ranks[0].time_split(8, vrows, vms, ds, Some(dms));
            let sent = ranks[0].take().expect("split timing");
            assert_eq!(ranks[1].take(), None);
            ranks.iter_mut().for_each(|r| r.observe(sent));
        }
    }
    ranks
}

#[test]
fn depth_follows_cost() {
    let spec = SpecLen::fixed(2).with_mtp_seeds();
    let mut ranks = [LoadDepth::new(4), LoadDepth::new(4)];
    assert_eq!(pick(&mut ranks, &[&spec]), 2);
    for ms in [90.0, 30.0] {
        timed(&mut ranks, 1, 2, ms);
    }
    assert_eq!(pick(&mut ranks, &[&spec]), 1);
    for _ in 0..2 {
        timed(&mut ranks, 1, 1, 24.0);
    }
    for _ in 0..5 {
        assert_eq!(pick(&mut ranks, &[&spec]), 2);
    }
    timed(&mut ranks, 1, 2, 30.0);
    // Depth 1 has no time in the last 4 rounds.
    assert_eq!(pick(&mut ranks, &[&spec]), 1);
    assert_eq!(pick(&mut ranks, &[&spec, &spec]), 2);
    ranks[1].set_probe(0);
    assert_eq!(ranks[1].pick([&spec].into_iter(), 2), 2);
}

#[test]
fn hetero_prefers_high_acc() {
    let (hi, lo) = (spec_rate(4, 0.96), spec_rate(4, 0.15));
    let specs = [&hi, &hi, &hi, &hi, &lo, &lo, &lo, &lo];
    let mut ranks = cal_ranks(&[1; 8], 9.5, 70.0);
    let (a, _) = ranks[0].pick_hetero(&SLOTS8, &specs, &[4; 8], false);
    assert_eq!(a, ranks[1].pick_hetero(&SLOTS8, &specs, &[4; 8], false).0);
    let (hs, ls): (usize, usize) = (a[..4].iter().sum(), a[4..].iter().sum());
    assert!(hs > ls && a[0] >= 2 && a[4] == 0, "unexpected: {a:?}");
    let mut load = LoadDepth::new(0);
    let s4 = &SLOTS8[..4];
    assert_eq!(
        load.pick_hetero(s4, &specs[..4], &[3, 3, 3, 1], false).0,
        [3, 3, 3, 1]
    );
    assert_eq!(
        load.pick_hetero(s4, &specs[..4], &[16; 4], false).0,
        [16; 4]
    );
}

#[test]
fn hetero_reprobes_zero_slot() {
    let (hi, lo) = (spec_rate(4, 0.96), spec_rate(4, 0.05));
    let specs = [&hi, &hi, &hi, &hi, &lo, &lo, &lo, &lo];
    let mut ranks = cal_ranks(&[2, 2, 2, 2, 0, 0, 0, 0], 12.5, 72.0);
    let reprobed = (0..30).any(|_| {
        let (a, _) = ranks[0].pick_hetero(&SLOTS8, &specs, &[4; 8], false);
        assert_eq!(a, ranks[1].pick_hetero(&SLOTS8, &specs, &[4; 8], false).0);
        ranks.iter_mut().for_each(|r| r.record_kept(&SLOTS8, &a));
        a[4..].iter().any(|&d| d >= 1)
    });
    assert!(reprobed, "expected zero-draft slot re-probe");
}

#[test]
fn hetero_reprobes_all_zero() {
    let lo = spec_rate(4, 0.01);
    let (specs, owned, empty) = ([&lo; 8], vec![lo.clone(); 8], vec![Vec::new(); 8]);
    let mut load = LoadDepth::new(64);
    for _ in 0..2 {
        for rec in [
            ((1 << 30) | (8 << 16) | (8 << 1), 30.0),
            ((1 << 30) | (8 << 16) | (12 << 1) | 1, 40.0),
            ((1 << 30) | (8 << 16) | (16 << 1) | 1, 50.0),
            ((1 << 31) | (8 << 16), 2.0),
            ((1 << 31) | (((1 << 8) | 8) << 16) | 8, 12.0),
        ] {
            load.observe(rec);
        }
    }
    let saw = (0..30).any(|_| {
        let (got, forced) = load.pick_hetero(&SLOTS8, &specs, &[4; 8], false);
        let kept = prune_batch_depths(&owned, &got, &empty, Some(&load), forced);
        load.record_kept(&SLOTS8, &kept);
        kept.iter().any(|&d| d >= 1)
    });
    assert!(saw, "expected forced re-probe kept past pruning");
}

#[test]
fn chain_and_verify_probes() {
    let mut s = SpecLen::adaptive(15, CostModel::mtp());
    s.seed = [0.40; SpecLen::MAX_K + 1];
    s.seed[0] = 0.0;
    let no = [vec![], vec![]];
    assert!(!batch_should_chain(
        &[s.clone(), s],
        &[1, 1],
        &no,
        &[0, 1],
        None
    ));

    let s = spec_rate(1, 0.95).with_conf_prior();
    let (specs, owned, lps) = ([&s; 4], vec![s.clone(); 4], vec![vec![-10.0f32]; 4]);
    let mut load = LoadDepth::new(64);
    let mut hit_8 = false;
    for _ in 0..10 {
        let (got, hold) = load.pick_hetero(&SLOTS8[..4], &specs, &[1; 4], false);
        let kept = prune_batch_depths(&owned, &got, &lps, Some(&load), hold);
        load.record_kept(&SLOTS8[..4], &kept);
        let rows = 4 + kept.iter().sum::<usize>();
        hit_8 |= rows == 8;
        split(&mut load, 4, rows, 30.0 + rows as f64, &got, Some(5.0));
    }
    assert!(hit_8, "verify probe must reach bucket 8 past pruning");

    let lo = spec_rate(1, 0.05);
    let (owned, mut load, mut d1) = (vec![lo.clone(); 10], LoadDepth::new(64), [0; 10]);
    d1[0] = 1;
    for _ in 0..3 {
        split(&mut load, 10, 10, 30.0, &[0; 10], None);
        split(&mut load, 10, 11, 40.0, &d1, None);
    }
    let e10 = vec![vec![]; 10];
    let kept = prune_batch_depths(&owned, &[1; 10], &e10, Some(&load), ProbeHold::None);
    assert_eq!(kept.iter().sum::<usize>(), 0);
}

#[test]
fn hetero_zero_probe() {
    let lo = spec_rate(1, 0.01);
    let (specs, slots) = ([&lo; 32], (0..32u32).collect::<Vec<_>>());
    let mut load = LoadDepth::new(64);
    let mut zeros_after_50 = 0usize;
    for r in 0..160 {
        let (got, _) = load.pick_hetero(&slots, &specs, &[1; 32], false);
        load.record_kept(&slots, &got);
        let drafted: usize = got.iter().sum();
        zeros_after_50 += usize::from(r >= 50 && drafted == 0);
        let vms = if drafted == 0 { 30.0 } else { 42.0 };
        split(&mut load, 32, 32 + drafted, vms, &got, Some(5.0));
    }
    assert!(zeros_after_50 > 0, "stale zero-draft bucket must refresh");
}
