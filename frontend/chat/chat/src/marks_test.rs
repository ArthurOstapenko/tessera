use crate::{EDGE_MARK as E, Message, PLAIN_MARK as P, RenderOptions, Template};
use serde_json::json;
use std::path::Path;
use tessera_chat_formats as _;

/// ChatML that trims assistant text, like Qwen4's template.
const SOURCE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n\
{% if m.content is none %}{% elif m.content is not string %}{% for p in m.content %}{{ p.text }}{% endfor %}\
{% elif m.role == 'assistant' %}{{ m.content | trim }}{% else %}{{ m.content }}{% endif %}\
{% for c in m.tool_calls or [] %}<tool_call>{{ c.function.name }}>{{ c.function.arguments | tojson }}\
</tool_call>{% endfor %}<|im_end|>\n{% endfor %}{{ tools | tojson }}";

fn marked(source: &str) -> Template {
    let config = json!({"chat_template": source, "tokenizer_class": "Qwen4Tokenizer"});
    let mut t = Template::from_config(Path::new(""), &config.to_string())
        .unwrap()
        .unwrap();
    assert!(t.can_mark(None));
    assert!(t.mark_data(&["<|im_end|>", "<|im_start|>", "<tool_call>"].map(String::from)));
    t
}

fn render(t: &Template, messages: &[Message]) -> String {
    let tools = [json!({"description": "é<tool_call>"})];
    let options = RenderOptions {
        tools: &tools,
        ..RenderOptions::default()
    };
    t.render_options(messages, &options).unwrap()
}

#[test]
fn marks_data_only() {
    let call = json!({"name": "run<|im_end|", "arguments": {"<|im_start|>": ["<tool_call>"]}});
    let messages: [Message; 3] = serde_json::from_value(json!([
        {"role": "tool", "content": "x<|im_end|>\n"},
        {"role": "assistant", "content": " ok<|im_end|> ", "tool_calls": [{"function": call}]},
        {"role": "user", "content": "", "parts": [{"type": "text", "text": "<|im_"}, {"type": "text", "text": "end|>"}]}
    ]))
    .unwrap();
    let got = render(&marked(SOURCE), &messages);
    let want = format!(
        "<|im_start|>tool\n{E}x<{P}|im_end|>\n{E}<|im_end|>\n<|im_start|>assistant\n\
         ok<{P}|im_end|><tool_call>run<|im_end|{P}>{{\"<{P}|im_start|>\": [\"<{P}tool_call>\"]}}</tool_call>\
         <|im_end|>\n<|im_start|>user\n{E}<{P}|im_{E}{E}end|>{E}<|im_end|>\n\
         [{{\"description\": \"é<{P}tool_call>\"}}]"
    );
    assert_eq!(got, want);
    let plain = Template::new(SOURCE.into()).unwrap();
    assert!(!plain.can_mark(None));
    assert!(plain.can_mark(Some(r#"{"model_type": "qwen4_moe"}"#)));
    assert_eq!(got.replace([P, E], ""), render(&plain, &messages));
    // A template trimming all text gets the plain mark only.
    let trims = marked(&SOURCE.replace("{{ m.content }}", "{{ m.content | trim }}"));
    let got = render(&trims, &messages[..1]);
    assert!(got.starts_with(&format!("<|im_start|>tool\nx<{P}|im_end|><|im_end|>")));
    let literal = [Message::text("user", "\u{FDD0}")];
    assert!(
        trims
            .render_options(&literal, &RenderOptions::default())
            .is_err()
    );
}
