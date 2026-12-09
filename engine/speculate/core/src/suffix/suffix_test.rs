use super::{SuffixCfg, SuffixState};
use crate::spec_len::{CostModel, SpecLen};

#[test]
fn suffix_promotes_direct() {
    let mut hist = vec![
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 10, 20,
    ];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let mut drafts = vec![30, 40];
    assert!(st.extend(&hist, &mut drafts, 15));
    assert_eq!(drafts, vec![30, 40, 50, 60, 70]);
    assert_eq!(st.observe(5, 5), (2, 2));
    assert!(st.is_hot());
    hist.extend_from_slice(&[30, 40, 50, 60, 70, 80]);
    let direct = st.peek_direct(&hist, 15).expect("hot direct match");
    assert_eq!(direct[..5], [90, 100, 110, 120, 130]);
    st.set_direct(direct.len());
    assert_eq!(st.observe(direct.len(), 4), (0, 0));
    assert!(st.is_hot());
}

#[test]
fn suffix_backs_off() {
    let hist = vec![1, 2, 3, 4, 99, 1, 2];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let mut drafts = vec![3, 4];
    assert!(st.extend(&hist, &mut drafts, 15));
    assert_eq!(st.observe(drafts.len(), 2), (2, 2));
    assert!(!st.is_hot());
    let mut next = vec![3, 4];
    assert!(!st.extend(&hist, &mut next, 15));
    assert_eq!(next, vec![3, 4]);
}

#[test]
fn suffix_disabled_noop() {
    let hist = vec![1, 2, 3, 4, 5, 6, 1, 2];
    let mut st = SuffixState::new(SuffixCfg::OFF, &hist);
    let mut drafts = vec![3, 4];
    assert!(!st.extend(&hist, &mut drafts, 15));
    assert_eq!(drafts, vec![3, 4]);
    assert_eq!(st.observe(2, 2), (2, 2));
}

#[test]
fn suffix_self_stricter() {
    let mut hist = vec![99];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    hist.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 1, 2]);
    let mut short = vec![3, 4];
    assert!(!st.extend(&hist, &mut short, 15));
    hist.extend_from_slice(&[3, 4]);
    let mut long = vec![5, 6];
    assert!(st.extend(&hist, &mut long, 15));
    assert_eq!(long[2], 7);
    assert!(st.trim(&mut long));
    assert_eq!(long, vec![5, 6]);
    st.reset_round();
    assert!(!st.is_hot());
}

#[test]
fn suffix_l3_cap() {
    let prompt: Vec<u32> = (1..=60).collect();
    let mut hist = prompt.clone();
    let mut st = SuffixState::new(SuffixCfg::default(), &hist).with_cap(64);
    for t in 100..400u32 {
        hist.push(t);
    }
    let _ = st.peek_direct(&hist, 8);
    assert!(st.table_len() <= 64, "len={}", st.table_len());
    // Prompt prefix remains matchable after deterministic compaction.
    hist.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
    let spec = SpecLen::fixed(6).with_cost(CostModel::dflash());
    let bypass = st
        .peek_bypass(&hist, &[], &spec, 12)
        .expect("prompt match survives compaction");
    assert_eq!(&bypass[..4], &[7, 8, 9, 10]);
}

#[test]
fn suffix_dflash_modes() {
    let mut hist: Vec<u32> = (10..30).collect();
    hist.extend_from_slice(&[10, 11, 12, 13, 14, 15]);
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let flat_cost = CostModel {
        base_ms: 40.0,
        per_row_ms: 0.5,
        draft_round_ms: 6.0,
        draft_each_ms: 0.0,
    };
    let spec_flat = SpecLen::fixed(6).with_cost(flat_cost);
    let bypass = st
        .peek_bypass(&hist, &[], &spec_flat, 15)
        .expect("cold strong match bypasses GPU draft");
    assert!(bypass.len() >= 6);
    assert_eq!(&bypass[..4], &[16, 17, 18, 19]);
    st.set_direct(bypass.len());
    assert_eq!(st.observe(bypass.len(), bypass.len()), (0, 0));
    assert!(st.is_hot());
    // Steep MoE verify slope prevents wasteful over-stitching.
    let steep = CostModel {
        base_ms: 10.0,
        per_row_ms: 25.0,
        draft_round_ms: 6.0,
        draft_each_ms: 0.0,
    };
    let spec_steep = SpecLen::fixed(6).with_cost(steep);
    let mut drafts = vec![16, 17, 18, 19, 20, 21];
    assert!(!st.stitch((&hist, &[]), &mut drafts, (&spec_steep, None, 15)));
    assert_eq!(drafts.len(), 6);
    // Flat verify curve stitches past DSpark block_size=7.
    assert!(st.stitch((&hist, &[]), &mut drafts, (&spec_flat, None, 15)));
    assert!(drafts.len() > 6, "stitched len={}", drafts.len());
    assert_eq!(&drafts[6..9], &[22, 23, 24]);
    assert_eq!(st.observe(drafts.len(), drafts.len()), (6, 6));
}
