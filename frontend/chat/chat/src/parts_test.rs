use crate::{ContentFormat, Message, RenderOptions, ResponseParser, Template};
use serde_json::json;

const BLOCK_TMPL: &str = "{% for m in messages %}{% if m.content is string %}\
<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% else %}\
{% for p in m.content %}<{{ m.role }}>{{ p.text }}</{{ m.role }}>{% endfor %}\
{% endif %}{% endfor %}";

#[test]
fn parts_format_overrides() {
    let mut tmpl = Template::new(BLOCK_TMPL.into()).unwrap();
    assert!(tmpl.accepts_parts("system") && tmpl.accepts_parts("assistant"));
    tmpl.with_tool_prompt("TOOLS:{{ tools | length }}").unwrap();
    let messages: Vec<Message> = serde_json::from_value(json!([
        {"role": "system", "parts": [{"type": "text", "text": "s1"}, {"type": "text", "text": "s2"}]},
        {
            "role": "assistant",
            "parts": [{"type": "text", "text": "a1"}, {"type": "text", "text": "a2"}],
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "go", "arguments": {"x": 1}}}]
        }
    ]))
    .unwrap();
    let cfg = r#"{"response_template":{"fields":{"tool_calls":{"open":"<call>","close":"</call>","content":"json"}}}}"#;
    let parser = ResponseParser::from_config(cfg).unwrap().unwrap();
    let inlined = parser.inline_calls(&messages);
    let tools = [json!({"type": "function", "function": {"name": "go"}})];
    let opts = RenderOptions {
        tools: &tools,
        ..RenderOptions::default()
    };
    let rendered = tmpl.render_options(&inlined, &opts).unwrap();
    assert_eq!(
        rendered,
        "<system>s1</system><system>s2\n\nTOOLS:1</system>\
         <assistant>a1</assistant><assistant>a2<call>{\"name\": \"go\", \"arguments\": {\"x\": 1}}</call></assistant>"
    );
    // Explicit ContentFormat::String flattens even on a parts-capable template.
    let flat = tmpl.with_content_format(ContentFormat::String);
    assert_eq!(flat.content_format(), ContentFormat::String);
    assert!(!flat.accepts_parts("user"));
    let got = flat.render_options(&inlined, &opts).unwrap();
    assert_eq!(
        got,
        "<system>s1s2\n\nTOOLS:1</system>\
         <assistant>a1a2<call>{\"name\": \"go\", \"arguments\": {\"x\": 1}}</call></assistant>"
    );
}
