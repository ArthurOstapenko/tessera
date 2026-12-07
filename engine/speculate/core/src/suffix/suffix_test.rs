use super::{SuffixCfg, SuffixState};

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
