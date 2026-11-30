use crate::mtp_headless::prune_batch_drafts;
use crate::spec_len::{CostModel, SpecLen};

#[test]
fn prune_favors_confident() {
    let spec = SpecLen::adaptive(4, CostModel::mtp_metal())
        .with_levels(&[1, 2, 3, 4])
        .with_conf_prior()
        .with_allow_zero();
    let specs = [spec.clone(), spec];
    let mut out = vec![vec![10, 11, 12, 13], vec![20, 21, 22, 23]];
    let mut lps = vec![
        vec![-0.01, -0.01, -0.01, -0.01],
        vec![-3.0, -3.0, -3.0, -3.0],
    ];
    prune_batch_drafts(&mut out, &mut lps, &specs, true);
    assert!(out[0].len() > out[1].len());
    assert_eq!(out[0].len(), lps[0].len());
    assert_eq!(out[1].len(), lps[1].len());
}
