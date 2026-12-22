use super::{Image, path};
use serde_json::json;
use std::path::PathBuf;
use tessera_tasks::task::Task;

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
    assert_eq!(schema["properties"]["n"]["minimum"], json!(1));
    assert_eq!(Image::function()["function"]["name"], json!("image"));
    let words = Image::tool_args(&Image::example()).ok();
    assert_eq!(words, Some(args(&["--n", "2", "a red bicycle"])));
    assert!(Image::from_json(&json!({"prompt": "a", "n": 0})).is_err());
    assert!(Image::from_json(&json!({"prompt": "a", "seed": 1})).is_err());
}

#[test]
fn output_paths() {
    use tessera_tasks::png::Format::{Jpeg, Png, Webp};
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
fn magic_weight_flags() {
    use crate::source::{Source, needs_adapter, split};
    let ws = |s: &str| args(&s.split_whitespace().collect::<Vec<_>>());
    let model = "--recipe ideogram-4.6-dev --model local";
    let source = Source::open(split(&ws(model)).unwrap().0, Default::default()).unwrap();
    let local = |flags| needs_adapter(&source.options(&ws(flags)).unwrap());
    assert!(local("") && !local("--magic-prompt off"));
    assert!(!local("--magic-prompt-url http://localhost/v1"));
    let also = ws(&format!("--also {model} --image-upload-mib 8"));
    let probe = source.serve_probe(&also).unwrap();
    assert_eq!(probe.also[0].given("--image-upload-mib"), Some("8"));
}
