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
