use crate::api::watch::{End, Run, Running};
use crate::api::{Finish, Step};
use crate::task::{Image, Task, path};
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

/// The `--clip <dir>` pipeline flag.
fn clip(flag: &str) -> Option<bool> {
    (flag == "--clip").then_some(true)
}

#[test]
fn flags_and_words() {
    let loras = r#"--loras [{"name":"ink"}] --lora-mode dynamic --negative-prompt fog"#;
    let given = format!("--n 2 --seed 7 --clip c {loras} -o a.png big pizza");
    let given: Vec<&str> = given.split(' ').collect();
    let got = Image::parse(&args(&given), &clip).ok().unwrap();
    assert_eq!(
        (got.n, got.seed.as_deref(), got.prompt.as_str()),
        (Some(2), Some("7"), "big pizza")
    );
    assert_eq!(got.negative_prompt.as_deref(), Some("fog"));
    assert_eq!(got.loras.as_deref(), Some(r#"[{"name":"ink"}]"#));
    assert_eq!(got.lora_mode.as_deref(), Some("dynamic"));
    assert_eq!(got.load_flags(), ["--clip", "c"]);
    assert!(Image::parse(&args(&["--n", "x", "a"]), &clip).is_err());
    assert!(Image::parse(&args(&["--bad", "1", "a"]), &clip).is_err());
    let usage = "image [--prompt-file <path>] [--n <k>] [--seed <s>] [--image-size <px>] [--width <px>] [--height <px>] [--ref <path>] [--mask <path>] [--change-ref <path>] [--clip <dir>] [--expand-only] [--exact-grid] [--mask-mode <mode>] [--loras <json>] [--lora-mode <mode>] [--times <json>] [--negative-prompt <text>] [--compression <0-100>] [-o <path>] [prompt...]";
    assert_eq!(Image::usage("[--clip <dir>]"), usage);
    assert!(
        Image::parse(&args(&["--help"]), &clip)
            .err()
            .is_some_and(|e| e.is_help())
    );
    assert!(
        Image::parse(&args(&["-h"]), &clip)
            .err()
            .is_some_and(|e| e.is_help())
    );
    assert!(
        Image::parse(&args(&["--help"]), &|_| Some(true))
            .err()
            .is_some_and(|e| e.is_help())
    );
    assert_eq!(
        Image::parse(&args(&["--", "--help"]), &clip)
            .ok()
            .unwrap()
            .prompt,
        "--help"
    );
    let help = Image::help("[--clip <dir>]");
    assert!(help.contains(usage) && help.contains("--n <k>"));
}

#[test]
fn tool_calls() {
    let schema = Image::schema();
    assert_eq!(schema["required"], json!(["prompt"]));
    assert_eq!(schema["properties"]["n"]["maximum"], json!(8));
    assert_eq!(Image::function()["function"]["name"], json!("image"));
    let words = Image::tool_args(&Image::example()).ok();
    assert_eq!(words, Some(args(&["--n", "2", "a red bicycle"])));
    assert!(Image::from_json(&json!({"prompt": "a", "n": 9})).is_err());
    assert!(Image::from_json(&json!({"prompt": "a", "seed": 1})).is_err());
}

#[test]
fn output_paths() {
    use crate::png::Format::{Jpeg, Png, Webp};
    let out = Some(PathBuf::from("d/out.JPG"));
    assert_eq!(path(&out, 1, (0, 1), Jpeg(90)), PathBuf::from("d/out.JPG"));
    assert_eq!(
        path(&out, 1, (1, 3), Jpeg(90)),
        PathBuf::from("d/out-2.JPG")
    );
    assert_eq!(path(&None, 9, (0, 1), Png), PathBuf::from("image-9.png"));
    assert_eq!(
        path(&None, 9, (1, 2), Webp),
        PathBuf::from("image-9-2.webp")
    );
}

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
