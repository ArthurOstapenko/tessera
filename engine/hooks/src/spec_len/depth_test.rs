use super::{LoadDepth, SpecLen};

/// Rank 0 times a round. Each rank adds the time.
fn timed(ranks: &mut [LoadDepth; 2], streams: usize, depth: usize, ms: f64) {
    ranks[0].time(streams, depth, ms);
    let sent = ranks[0].take().expect("timed");
    assert_eq!(ranks[1].take(), None);
    for rank in ranks.iter_mut() {
        rank.observe(sent);
    }
}

/// Both ranks pick, and must agree.
fn pick(ranks: &mut [LoadDepth; 2], specs: &[&SpecLen]) -> usize {
    let a = ranks[0].pick(specs.iter().copied(), 2);
    assert_eq!(ranks[1].pick(specs.iter().copied(), 2), a);
    a
}

#[test]
fn depth_follows_cost() {
    let spec = SpecLen::fixed(2).with_mtp_seeds();
    let mut ranks = [LoadDepth::new(4), LoadDepth::new(4)];
    assert_eq!(pick(&mut ranks, &[&spec]), 2);
    timed(&mut ranks, 1, 2, 90.0);
    timed(&mut ranks, 1, 2, 30.0);
    assert_eq!(pick(&mut ranks, &[&spec]), 1);
    timed(&mut ranks, 1, 1, 24.0);
    timed(&mut ranks, 1, 1, 24.0);
    assert_eq!(pick(&mut ranks, &[&spec]), 2);
    for _ in 0..4 {
        assert_eq!(pick(&mut ranks, &[&spec]), 2);
    }
    timed(&mut ranks, 1, 2, 30.0);
    // Depth 1 has no time in the last 4 rounds.
    assert_eq!(pick(&mut ranks, &[&spec]), 1);
    assert_eq!(pick(&mut ranks, &[&spec, &spec]), 2);
    ranks[1].set_probe(0);
    assert_eq!(ranks[1].pick([&spec].into_iter(), 2), 2);
}
