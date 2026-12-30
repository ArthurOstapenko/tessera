//! The JSON chat template and response parser cases in `tests/cases`.

mod runner;

use std::path::Path;
use tessera_chat::{ChatSettings, Template};
use tessera_chat_formats as _;
use tessera_chat_kimi as _;

#[test]
fn cases_match() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    runner::check_dir(root, &root.join("tests/cases"));
}

#[test]
fn hf_fixtures_match() {
    let ws = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    runner::fixtures::check_hf(&ws);
}

#[test]
fn compat_template_fallback() {
    let scratch = tessera_testkit::Scratch::new("chat-compat-fallback");
    let compat = scratch.join("tokenizer-compat");
    std::fs::create_dir_all(&compat).unwrap();
    let empty = r#"{"eos_token": "<|im_end|>"}"#;
    assert!(Template::from_config(&scratch, empty).unwrap().is_none());
    let settings = ChatSettings::read(&scratch, empty).unwrap();
    assert_eq!(settings.templated_eos(), None);
    std::fs::write(compat.join("chat_template.jinja"), "compat:{{ eos_token }}").unwrap();
    let from_compat = Template::from_config(&scratch, empty).unwrap().unwrap();
    assert_eq!(from_compat.render(&[], true).unwrap(), "compat:<|im_end|>");
    let settings = ChatSettings::read(&scratch, empty).unwrap();
    assert_eq!(settings.templated_eos(), Some("<|im_end|>"));
    std::fs::write(scratch.join("chat_template.jinja"), "root:{{ eos_token }}").unwrap();
    let from_root = Template::from_config(&scratch, empty).unwrap().unwrap();
    assert_eq!(from_root.render(&[], true).unwrap(), "root:<|im_end|>");
    let inline = r#"{"eos_token": "<|im_end|>", "chat_template": "inline:{{ eos_token }}"}"#;
    let from_inline = Template::from_config(&scratch, inline).unwrap().unwrap();
    assert_eq!(from_inline.render(&[], true).unwrap(), "inline:<|im_end|>");
}
