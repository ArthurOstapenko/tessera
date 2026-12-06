use super::{Sink, Trace};

#[test]
fn dedups_warnings_per_rule() {
    let sink = Sink::new(Trace {
        dump: None,
        favor: Some("glm53_moe".into()),
    });
    assert!(sink.first("glm53_moe", "declined site"));
    assert!(!sink.first("glm53_moe", "declined site"));
    assert!(sink.first("glm53_moe", "other error"));
    assert!(sink.first("other_rule", "declined site"));
    assert!(!sink.first("other_rule", "declined site"));
}

#[test]
fn compacts_and_caches_config() {
    let sink = Sink::new(Trace::default());
    let first = sink.compact(r#"{ "hidden": 64, "layers": 78 }"#).unwrap();
    let second = sink.compact(r#"{ "hidden": 64, "layers": 78 }"#).unwrap();
    assert_eq!(first.get(), r#"{"hidden":64,"layers":78}"#);
    assert_eq!(second.get(), first.get());
    assert!(sink.compact("{bad json").is_err());
}
