use crate::api::watch::{End, Run, Running};
use crate::api::{Finish, Step};
use std::sync::Arc;

#[test]
fn tokens_end_drop() {
    let token = |id| Step::Token {
        id,
        text: "a".into(),
    };
    let run = Arc::new(Run::new("chatcmpl-1", "/v1/chat/completions", "m", 3));
    let running = Running(run.clone());
    assert!(running.step(&token(1)) && running.step(&token(2)));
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
    r.step(&token(1));
    drop(r);
    assert_eq!(early.end().map(|(_, e)| e), Some(End::Early));

    // Buffered text counts by the token it came from.
    let stopped = Arc::new(Run::new("chatcmpl-3", "/v1/chat/completions", "m", 3));
    let (r, text) = (Running(stopped.clone()), |token| Step::Text {
        token,
        text: "a".into(),
    });
    assert!([1, 2, 2, 3].into_iter().all(|t| r.step(&text(t))));
    assert_eq!(stopped.tokens(), 3);
    stopped.stop();
    assert!(!r.step(&text(4)));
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
    for format in [Format::Png, Format::Jpeg(100), Format::Webp] {
        let file = encode_as(&picture, format).unwrap();
        assert_eq!(
            image::load_from_memory(&file).unwrap().width(),
            3,
            "{format:?}"
        );
    }
    assert!(encode_as(&picture, Format::Jpeg(1)).is_ok());
    picture.rgba[3] = 0;
    assert!(encode_as(&picture, Format::Jpeg(1)).is_err());
}
