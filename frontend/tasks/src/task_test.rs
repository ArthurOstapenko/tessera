use crate::api::watch::{End, Run, Running};
use crate::api::{Finish, Step};
use serde_json::json;
use std::sync::Arc;

#[test]
fn tokens_end_drop() {
    let run = Arc::new(Run::new("chatcmpl-1", "/v1/chat/completions", "m", 3));
    let running = Running(run.clone());
    assert!(running.step(&Step::Token {
        id: 1,
        text: "a".into()
    }));
    assert!(running.step(&Step::Token {
        id: 2,
        text: "b".into()
    }));
    assert!(run.tokens() == 2 && run.first().is_some());
    let done = Step::Done {
        text: "ab".into(),
        finish: Finish::Length,
        tokens: 2,
        cached: 1,
    };
    assert!(running.step(&done));
    assert_eq!(
        (run.end().map(|(_, e)| e), run.cached()),
        (Some(End::Length), 1)
    );
    drop(running);
    assert_eq!(run.end().map(|(_, e)| e), Some(End::Length));

    let early = Arc::new(Run::new("chatcmpl-2", "/v1/chat/completions", "m", 3));
    let r = Running(early.clone());
    r.step(&Step::Token {
        id: 1,
        text: "a".into(),
    });
    drop(r);
    assert_eq!(early.end().map(|(_, e)| e), Some(End::Early));

    let stopped = Arc::new(Run::new("chatcmpl-3", "/v1/chat/completions", "m", 3));
    let r = Running(stopped.clone());
    stopped.stop();
    assert!(!r.step(&Step::Text {
        token: 0,
        text: "a".into()
    }));
}

/// Seeds span `u64`, and -1 asks for a fresh one.
#[test]
fn seeds_span_u64() {
    use crate::api::{seed, seed_text};
    assert_eq!(seed_text(" 18446744073709551615"), Ok(u64::MAX));
    assert!(seed_text("-1").is_ok_and(|s| s < 1 << 32) && seed_text("-2").is_err());
    for wrong in [json!(-2), json!(1.5), json!("7")] {
        assert!(seed(Some(&wrong)).unwrap_err().contains("or -1"));
    }
}

/// Each format decodes back. JPEG refuses translucent pixels.
#[test]
fn picture_formats() {
    use crate::png::{Format, encode_as};
    let mut picture = crate::api::Image {
        width: 3,
        height: 2,
        rgba: [200, 100, 50, 255].repeat(6),
    };
    for name in ["png", "jpeg", "webp"] {
        let file = encode_as(&picture, Format::named(name, 100).unwrap()).unwrap();
        assert_eq!(image::load_from_memory(&file).unwrap().width(), 3, "{name}");
    }
    assert_eq!(
        Format::named("webp", 99).unwrap_err().1,
        "output_compression"
    );
    assert!(encode_as(&picture, Format::Jpeg(1)).is_ok());
    picture.rgba[3] = 0;
    assert!(encode_as(&picture, Format::Jpeg(1)).is_err());
}
