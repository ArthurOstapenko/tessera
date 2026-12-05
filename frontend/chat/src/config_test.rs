//! Checks reading chat settings from `tokenizer_config.json`.

use serde_json::json;

#[test]
fn named_template_list() {
    let config = json!({
        "chat_template": [{"name": "tool_use", "template": "x"}, {"name": "default", "template": "{{ messages }}"}],
        "eos_token": {"content": "<|im_end|>"},
    });
    let dir = std::path::Path::new("");
    assert!(
        crate::Template::from_config(dir, &config.to_string())
            .unwrap()
            .is_some()
    );
    let settings = crate::ChatSettings::read(dir, &config.to_string()).unwrap();
    assert_eq!(settings.templated_eos(), Some("<|im_end|>"));
}

#[test]
fn compat_template_file() {
    let scratch = tessera_testkit::Scratch::new("chat-compat");
    let file = scratch.join("tokenizer-compat/chat_template.jinja");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let text = r#"{"eos_token": "<|im_end|>"}"#;
    let read = || crate::ChatSettings::read(&scratch, text).unwrap();
    assert_eq!(read().templated_eos(), None);
    std::fs::write(&file, "{{ eos_token }}").unwrap();
    assert_eq!(read().templated_eos(), Some("<|im_end|>"));
}
