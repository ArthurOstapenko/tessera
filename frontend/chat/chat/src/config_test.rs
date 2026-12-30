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
