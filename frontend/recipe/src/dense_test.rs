use crate::dense::{manifest_dense, spans, subtract};

#[test]
fn spans_skip_unread() {
    let header = br#"{"__metadata__": {"layer": "5"},
        "o.trellis": {"data_offsets": [0, 100]},
        "__pad.0": {"data_offsets": [100, 200000]},
        "q.k2.trellis": {"data_offsets": [200000, 200100]},
        "q.k3.trellis": {"data_offsets": [200100, 200300]},
        "q.k3.suh": {"data_offsets": [200300, 200310]}}"#;
    let base = 8 + header.len() as u64;
    let at = |a: u64, b: u64| (base + a, base + b);
    let widths = manifest_dense(r#"{"dense": {"5": {"q": 3}}, "layers": {}}"#);
    assert_eq!(
        spans(header, &widths).unwrap(),
        [at(0, 100), at(200100, 200310)]
    );
    let other = manifest_dense(r#"{"dense": {"6": {"q": 3}}}"#);
    let all = [at(0, 100), at(200000, 200310)];
    assert_eq!(spans(header, &other).unwrap(), all);
}

#[test]
fn subtract_leaves_gaps() {
    let have = [(10, 20), (30, 40)];
    assert_eq!(subtract(&[(0, 50)], &have), [(0, 10), (20, 30), (40, 50)]);
    assert!(subtract(&[(12, 18)], &have).is_empty());
}
