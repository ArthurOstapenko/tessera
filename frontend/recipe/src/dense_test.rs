use crate::dense::{Widths, plan, spans, subtract};
use tessera_checkpoint::exlr8::Manifest;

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
    let widths = Manifest::parse(r#"{"dense": {"5": {"q": 3}}, "layers": {}}"#).unwrap();
    assert_eq!(
        spans(header, base + 200310, widths.dense()).unwrap(),
        [at(0, 100), at(200100, 200310)]
    );
    let other = Manifest::parse(r#"{"dense": {"6": {"q": 3}}}"#).unwrap();
    let all = [at(0, 100), at(200000, 200310)];
    assert_eq!(spans(header, base + 200310, other.dense()).unwrap(), all);
    assert!(spans(header, base + 200309, other.dense()).is_err());
}

#[test]
fn partial_head_checked() {
    let dir = tessera_testkit::scratch(&format!("{}-dense-head", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("x.safetensors"), (u64::MAX - 4).to_le_bytes()).unwrap();
    std::fs::write(dir.join("x.safetensors.ranges"), b"").unwrap();
    let shards = [("x.safetensors", 100)];
    assert!(plan(("r", "c"), &shards, &dir, &Widths::new(), None).is_err());
}

#[test]
fn subtract_leaves_gaps() {
    let have = [(10, 20), (30, 40)];
    assert_eq!(subtract(&[(0, 50)], &have), [(0, 10), (20, 30), (40, 50)]);
    assert!(subtract(&[(12, 18)], &have).is_empty());
}
