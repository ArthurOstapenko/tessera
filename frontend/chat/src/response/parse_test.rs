use super::stream_test::collect_calls;
use crate::{ResponseEvent, ResponseParser};
use serde_json::json;

pub(super) const GEMMA4_CFG: &str = r#"{
  "response_template": {
    "fields": {
      "content": {"close": ["<turn|>", "<|tool_response>", "<eos>"], "content": "text"},
      "thinking": {"open": "<|channel>thought\n", "close": "<channel|>", "content": "text"},
      "tool_calls": {
        "open_pattern": "<\\|tool_call>call:(?P<name>\\w+)",
        "close": "<tool_call|>",
        "content": "json",
        "content_args": {"string_delims": [["<|\"|>", "<|\"|>"]], "unquoted_keys": true},
        "repeats": true,
        "transform": {"type": "function", "function": {"name": "{name}", "arguments": "{content}"}}
      }
    }
  }
}"#;

const JSON_CFG: &str = r#"{
  "response_template": {
    "fields": {
      "content": {"close": "<|im_end|>", "content": "text"},
      "thinking": {"open": "<think>\n", "close": "</think>", "content": "text"},
      "tool_calls": {"open": "<tool_call>\n", "close": "</tool_call>", "content": "json"}
    }
  }
}"#;

#[test]
fn parses_delimited_calls() {
    let parser = ResponseParser::from_config(GEMMA4_CFG).unwrap().unwrap();
    assert!(parser.supports_tools());
    let raw = "<|channel>thought\nNeed weather.\n<channel|>\
<|tool_call>call:weather{city:<|\"|>Tokyo, \"JP\"<|\"|>,flags:[true,null,3],opts:{a:1}}<tool_call|>\
<|tool_call>call:ping{}<tool_call|><|tool_response>ignored";
    let parsed = parser.parse(raw, true, false);
    assert_eq!(parsed.reasoning, "Need weather.\n");
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].function.name, "weather");
    assert_eq!(
        parsed.tool_calls[0].function.arguments,
        json!({"city": "Tokyo, \"JP\"", "flags": [true, null, 3], "opts": {"a": 1}})
    );
    assert_eq!(parsed.tool_calls[1].function.name, "ping");
    assert_eq!(parsed.tool_calls[1].function.arguments, json!({}));
    assert!(parser.starts_thinking("...<tool_response|><|channel>thought\n"));
    let cont = parser.parse("done<channel|>15C", true, true);
    assert_eq!(
        (cont.reasoning.as_str(), cont.content.as_str()),
        ("done", "15C")
    );
}

#[test]
fn parses_standard_json_template() {
    let parser = ResponseParser::from_config(JSON_CFG).unwrap().unwrap();
    let raw = "<think>\nok</think><tool_call>\n{\"name\":\"sum\",\"arguments\":{\"x\":2}}</tool_call><|im_end|>";
    let parsed = parser.parse(raw, true, false);
    assert_eq!(parsed.reasoning, "ok");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].function.name, "sum");
    assert_eq!(parsed.tool_calls[0].function.arguments, json!({"x": 2}));
    assert_eq!(
        parser.parse("<think>\n</think>hi", false, false).content,
        "hi"
    );
}

#[test]
fn strips_pattern_thinking_opener() {
    let cfg = r#"{"response_template": {"fields": {
      "thinking": {"open_pattern": "<think(?: \\w+)?>\n", "close": "</think>", "content": "text"}
    }}}"#;
    let parser = ResponseParser::from_config(cfg).unwrap().unwrap();
    let mut stream = parser.stream(false, false);
    let mut events = Vec::new();
    for piece in ["a<thi", "nk deep>", "\n", "plan", "</think>b<think>", "\n"] {
        stream.push(piece, &mut events);
    }
    stream.finish(&mut events);
    let say = |s: &str| ResponseEvent::Content(s.into());
    let plan = ResponseEvent::Reasoning("plan".into());
    assert_eq!(events, [say("a"), plan, say("b")]);
    let odd = parser.parse("<think!</think>x", false, false);
    assert_eq!(
        (odd.reasoning.as_str(), odd.content.as_str()),
        ("", "<think!</think>x")
    );
}

#[test]
fn deepseek_family_default() {
    let chat = "{% for m in messages %}{{ m['content'] or '' }}{% for tool in m['tool_calls'] or [] %}\
{{ '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + tool['function']['arguments'] }}\
{% endfor %}{% endfor %}";
    let mut template = crate::Template::new(chat.into()).unwrap();
    let parser = ResponseParser::builtin(&template).unwrap().unwrap();
    template
        .with_tool_prompt(parser.tool_prompt().unwrap())
        .unwrap();
    let call = crate::ToolCall {
        function: crate::FunctionCall {
            name: "ping".into(),
            arguments: json!({"a": 1}),
        },
        kind: "function".into(),
        id: None,
    };
    let reply = crate::Message {
        role: "assistant".into(),
        tool_calls: Some(vec![call]),
        ..Default::default()
    };
    let tools = [json!({"type": "function", "function": {"name": "ping", "parameters": {}}})];
    let options = crate::RenderOptions {
        tools: &tools,
        ..Default::default()
    };
    let text = template.render_options(&[reply], &options).unwrap();
    assert!(text.starts_with("## Tools\n") && text.contains("\n### ping\n"));
    assert!(text.ends_with("<｜tool▁call▁begin｜>function<｜tool▁sep｜>ping{\"a\":1}"));
    let pieces = [
        "Sure.",
        "<｜tool▁calls▁begin｜>",
        "<｜tool▁call▁begin｜>",
        "function<｜tool▁sep｜>get_",
        "weather\n```json\n{\"city\": \"Paris\"}\n```",
        "<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>ping\n```json\n{}\n```<｜tool▁call▁end｜>",
        "<｜tool▁calls▁end｜>",
    ];
    let mut stream = parser.stream(true, false);
    let mut events = Vec::new();
    for piece in pieces {
        stream.push(piece, &mut events);
    }
    stream.finish(&mut events);
    assert_eq!(
        events.first(),
        Some(&ResponseEvent::Content("Sure.".into()))
    );
    let calls = collect_calls(&events);
    assert_eq!(
        calls,
        [
            ("get_weather".into(), json!({"city": "Paris"})),
            ("ping".into(), json!({})),
        ]
    );
}

#[test]
fn picks_builtin_format() {
    let cases = [
        ("{{ '<|content_invoke_tool_json|>' }}", Some("inkling2")),
        ("{{ '<|tool_call>call:' + name }}", Some("gemma4")),
        ("{{ '<｜tool▁call▁begin｜>' + name }}", Some("deepseek")),
        ("{{ '<|tool_call|>' }}", Some("granite")),
        ("{{ '<tool_call>\\n<function=' + name }}", Some("qwen35")),
        ("{{ '<tool_call>' + name }}<arg_key>", Some("glm53")),
        ("{{ '<tool_call>[' }}", Some("smollm2")),
        ("{{ '<tool_call>\\n{\"name\": ' }}", Some("qwen3")),
        ("no tools", None),
    ];
    for (source, want) in cases {
        let chat = crate::Template::new(source.into()).unwrap();
        let got = super::formats::pick(&chat).unwrap().map(|(name, _)| name);
        assert_eq!(got, want, "{source}");
    }
}

#[test]
fn parses_arg_key_calls() {
    let raw = "<think>plan</think>Checking.<tool_call>f<arg_key>city</arg_key>\
<arg_value>Paris, FR</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
    let cfg = format!(
        r#"{{"response_template": {}}}"#,
        include_str!("../../formats/glm53.json")
    );
    let parser = ResponseParser::from_config(&cfg).unwrap().unwrap();
    let parsed = parser.parse(raw, true, false);
    assert_eq!(
        (parsed.reasoning.as_str(), parsed.content.as_str()),
        ("plan", "Checking.")
    );
    assert_eq!(parsed.tool_calls[0].function.name, "f");
    assert_eq!(
        parsed.tool_calls[0].function.arguments,
        json!({"city": "Paris, FR", "days": 3})
    );
}

#[test]
fn parses_string_schema_args() {
    let cfg = format!(
        r#"{{"response_template": {}}}"#,
        include_str!("../../formats/glm53.json")
    );
    let tools = [json!({
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "properties": {"content": {"type": "string"}, "replicas": {"type": "integer"}}
            }
        }
    })];
    let parser = ResponseParser::from_config(&cfg)
        .unwrap()
        .unwrap()
        .with_tools(&tools);
    let raw = "<tool_call>write_file<arg_key>content</arg_key><arg_value>8443</arg_value>               <arg_key>replicas</arg_key><arg_value>3</arg_value></tool_call>";
    assert_eq!(
        parser.parse(raw, true, false).tool_calls[0]
            .function
            .arguments,
        json!({"content": "8443", "replicas": 3})
    );
    let mut stream = parser.stream(true, false);
    let mut events = Vec::new();
    for ch in raw.as_bytes().chunks(3) {
        stream.push(std::str::from_utf8(ch).unwrap(), &mut events);
    }
    stream.finish(&mut events);
    let joined: String = events
        .into_iter()
        .filter_map(|e| match e {
            super::ResponseEvent::ToolCallArgs(s) => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&joined).unwrap(),
        json!({"content": "8443", "replicas": 3})
    );
}

#[test]
fn parses_tagged_parameter_calls() {
    let cfg = format!(
        r#"{{"response_template": {}}}"#,
        include_str!("../../formats/qwen35.json")
    );
    let parser = ResponseParser::from_config(&cfg).unwrap().unwrap();
    let raw = "Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=note>\nline one\nline two\n</parameter>\n</function>\n</tool_call><|im_end|>";
    let parsed = parser.parse(raw, true, false);
    assert_eq!(parsed.content, "Let me check.\n\n");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
    assert_eq!(
        parsed.tool_calls[0].function.arguments,
        json!({"city": "New York", "days": 3, "note": "line one\nline two"})
    );
}

#[test]
fn parses_open_blocks() {
    let cfg = format!(
        r#"{{"response_template": {}}}"#,
        include_str!("../../formats/granite.json")
    );
    let parser = ResponseParser::from_config(&cfg).unwrap().unwrap();
    let calls = r#"[{"name": "weather", "arguments": {"city": "Paris", "lr": 1e-05}}, {"name": "ping", "arguments": {}}]"#;
    let mut stream = parser.stream(true, false);
    let mut events = Vec::new();
    stream.push("<tool", &mut events);
    stream.push(&format!("_call>{calls}"), &mut events);
    assert!(events.is_empty());
    stream.finish(&mut events);
    let parsed: Vec<_> = events
        .into_iter()
        .filter_map(|e| match e {
            ResponseEvent::ToolCall(tc) => Some(tc),
            _ => None,
        })
        .collect();
    assert_eq!(parsed.len(), 2);
    assert_eq!(
        parsed[0].function.arguments,
        json!({"city": "Paris", "lr": 0.00001})
    );
    let turn = crate::Message {
        role: "assistant".into(),
        tool_calls: Some(parsed),
        ..Default::default()
    };
    let inlined = parser.inline_calls(&[turn]);
    let text = inlined[0].content.as_deref().unwrap();
    assert!(text.contains(r#""lr": 1e-05"#));
    let round = parser.parse(text, true, false);
    assert_eq!(round.tool_calls.len(), 2);
    assert_eq!(round.tool_calls[1].function.name, "ping");
}

#[test]
fn call_prefix_round_trips() {
    let cases = [
        (
            "inkling2",
            "<|content_invoke_tool_json|>",
            "{\"x\":1}}<|end_message|>",
        ),
        (
            "glm53",
            "<tool_call><arg_key>",
            "\n<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>",
        ),
        ("qwen3", "<tool_call>", "{\"x\": 1}}</tool_call>"),
        (
            "qwen35",
            "<tool_call><function=",
            "\n<parameter=x>1</parameter></function></tool_call>",
        ),
        ("gemma4", "<|tool_call>call:", "{x:1}<tool_call|>"),
        (
            "deepseek",
            "<｜tool▁call▁begin｜>",
            "{\"x\": 1}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        ),
        ("granite", "<|tool_call|>", "{\"x\": 1}}"),
        ("smollm2", "<tool_call>[", "{\"x\": 1}}</tool_call>"),
        (
            "hy4",
            "<tool_call:opensource><arg_key:opensource>",
            "<arg_key:opensource>x</arg_key:opensource><arg_value:opensource>1</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        ),
    ];
    for (name, hint, suffix) in cases {
        let tmpl = crate::Template::new(hint.into()).unwrap();
        let parser = ResponseParser::builtin(&tmpl).unwrap().expect(name);
        let req = parser.call_prefix(None).expect(name);
        assert!(!req.is_empty(), "{name} required prefix empty");
        let named = parser.call_prefix(Some("get_weather")).expect(name);
        let raw = format!("{named}{suffix}");
        let parsed = parser.parse(&raw, true, false);
        assert_eq!(parsed.tool_calls.len(), 1, "{name}: raw={raw:?}");
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather", "{name}");
    }
}

#[test]
fn recovers_unclosed_initial_thinking() {
    let cfg = format!(
        r#"{{"response_template": {}}}"#,
        include_str!("../../formats/glm53.json")
    );
    let parser = ResponseParser::from_config(&cfg).unwrap().unwrap();

    // Clean stop with no </think> promotes prompt-opened thinking into content.
    let direct = parser.parse_finished("Red square, blue circle.", true, true, true);
    assert_eq!(
        (direct.reasoning.as_str(), direct.content.as_str()),
        ("", "Red square, blue circle.")
    );

    // Clean stop without </think> also parses tool calls.
    let with_call = parser.parse_finished(
        "Looking.<tool_call>ping<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>",
        true,
        true,
        true,
    );
    assert_eq!(
        (with_call.reasoning.as_str(), with_call.content.as_str()),
        ("", "Looking.")
    );
    assert_eq!(with_call.tool_calls.len(), 1);
    assert_eq!(with_call.tool_calls[0].function.name, "ping");

    // Truncated (stopped=false, e.g. Finish::Length) keeps text in reasoning.
    let truncated = parser.parse_finished("Still thinking...", true, true, false);
    assert_eq!(
        (truncated.reasoning.as_str(), truncated.content.as_str()),
        ("Still thinking...", "")
    );

    // Closed thinking splits normally, even with empty trailing content.
    let closed = parser.parse_finished("plan</think>answer", true, true, true);
    assert_eq!(
        (closed.reasoning.as_str(), closed.content.as_str()),
        ("plan", "answer")
    );
    let closed_empty = parser.parse_finished("plan</think>", true, true, true);
    assert_eq!(
        (
            closed_empty.reasoning.as_str(),
            closed_empty.content.as_str()
        ),
        ("plan", "")
    );

    // Explicit model-emitted <think> without </think> is not rewritten.
    let explicit = parser.parse_finished("preface <think>draft", true, false, true);
    assert_eq!(
        (explicit.reasoning.as_str(), explicit.content.as_str()),
        ("draft", "preface ")
    );
}

/// Inkling-2's built-in format.
fn inkling() -> ResponseParser {
    let format = include_str!("../../formats/inkling2.json");
    let cfg = format!(r#"{{"response_template": {format}}}"#);
    ResponseParser::from_config(&cfg).unwrap().unwrap()
}

type Reply = (String, Vec<(String, serde_json::Value)>);

/// Content and calls of a reply pushed as `pieces`.
fn streamed(parser: &ResponseParser, pieces: &[&str]) -> Reply {
    let mut stream = parser.stream(true, false);
    let mut events = Vec::new();
    for piece in pieces {
        stream.push(piece, &mut events);
    }
    stream.finish(&mut events);
    let mut content = String::new();
    for event in &events {
        if let ResponseEvent::Content(text) = event {
            content.push_str(text);
        }
    }
    (content, collect_calls(&events))
}

/// Checks `raw` whole, cut once anywhere, and char by char.
fn check_reply(parser: &ResponseParser, raw: &str, want: &Reply) {
    assert_eq!(&streamed(parser, &[raw]), want, "{raw}");
    for (cut, _) in raw.char_indices().skip(1) {
        let pieces = [&raw[..cut], &raw[cut..]];
        assert_eq!(&streamed(parser, &pieces), want, "{pieces:?}");
    }
    let chars: Vec<String> = raw.chars().map(String::from).collect();
    let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
    assert_eq!(&streamed(parser, &pieces), want, "{raw} by chars");
}

#[test]
fn parses_inkling_text_calls() {
    let parser = inkling();
    let text = "<|message_model|><|content_text|>";
    let call = "<|content_invoke_tool_json|>";
    let ping = r#"{"name":"ping","args":{}}"#;
    let end = "<|end_message|>";
    let pinged = |content: &str| (content.to_string(), vec![("ping".to_string(), json!({}))]);
    let cases = [
        (
            format!(r#"{text}ChaFod{call}{{"name":"ChaFod","args":{{"TheFod":"PIZZA"}}}}{end}"#),
            (
                "ChaFod".to_string(),
                vec![("ChaFod".to_string(), json!({"TheFod": "PIZZA"}))],
            ),
        ),
        (
            format!("{text}A<|message_model|>ping{call}{ping}{end}"),
            pinged("A"),
        ),
        (
            format!("{text}A<|message_model|>ping\n{call}{ping}{end}"),
            pinged("A"),
        ),
        (
            format!(r#"{text}go {call}{{"name":"ping","args":{{"x":-1.5e+2}}}}{end}"#),
            (
                "go ".to_string(),
                vec![("ping".to_string(), json!({"x": -150.0}))],
            ),
        ),
        (format!("{text}go {call}{ping}\u{a0}{end}"), pinged("go ")),
        (
            format!("{text}go {call}{ping}<|end_mess"),
            (format!("go {call}{ping}<|end_mess"), Vec::new()),
        ),
        (
            format!("{text}Say {call} or {call}{ping}{end}"),
            pinged(&format!("Say {call} or ")),
        ),
        (format!("{text}go {call}{ping}"), pinged("go ")),
        (
            format!("{text}go {call}{ping}{end}{text}done{end}"),
            pinged("go done"),
        ),
        (
            format!("{text}Say {call} now.{end}"),
            (format!("Say {call} now."), Vec::new()),
        ),
        (
            format!("<|message_model|><|content_tool_error|>Failed: {call}{ping}{end}"),
            (format!("Failed: {call}{ping}"), Vec::new()),
        ),
    ];
    for (raw, want) in &cases {
        check_reply(&parser, raw, want);
    }
    // Text after a marker without JSON leaves before the closer.
    for tail in [
        " now",
        "{oops now",
        r#"{"name":oops now"#,
        "{\"name\":\"x\n",
    ] {
        let mut stream = parser.stream(true, false);
        let mut events = Vec::new();
        stream.push(&format!("{text}Say {call}{tail}"), &mut events);
        let sent: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                ResponseEvent::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(sent.concat(), format!("Say {call}{tail}"));
    }
    // Thinking blocks and replies without tools keep the marker.
    let bfcl = format!("{text}A{call}{ping}{end}");
    let think = bfcl.replace("content_text", "content_thinking");
    let reply = parser.parse(&think, true, false);
    assert_eq!(
        (reply.reasoning, reply.tool_calls.len()),
        (format!("A{call}{ping}"), 0)
    );
    let reply = parser.parse(&bfcl, false, false);
    assert_eq!(
        (reply.content, reply.tool_calls.len()),
        (format!("A{call}{ping}"), 0)
    );
}

#[test]
fn rejects_unfit_text_calls() {
    let format = include_str!("../../formats/inkling2.json");
    let wide = r"(?:<\|message_model\|>[^<]*)?<\|content_invoke_tool_json\|>(?:x)?";
    let edits: [fn(&mut serde_json::Value, &str); 6] = [
        |f, _| f["content"]["in_text"] = json!(["<|content_text|>"]),
        |f, _| f["tool_calls"]["close"] = json!("</call>"),
        |f, _| f["tool_calls"]["open_pattern"] = json!(null),
        |f, _| f["tool_calls"]["in_text"] = json!([""]),
        |f, wide| f["tool_calls"]["open_pattern"] = json!(wide),
        |f, _| {
            let same = r"(?:<\|content_invoke_tool_json\|>[^<]*)?<\|content_invoke_tool_json\|>";
            f["tool_calls"]["open_pattern"] = json!(same);
        },
    ];
    for edit in edits {
        let mut cfg: serde_json::Value = serde_json::from_str(format).unwrap();
        edit(&mut cfg["fields"], wide);
        let cfg = json!({"response_template": cfg}).to_string();
        assert!(ResponseParser::from_config(&cfg).is_err(), "{cfg}");
    }
}

#[test]
fn literal_text_calls() {
    let transform = json!({"type": "function", "function": {"name": "{content.name}", "arguments": "{content.args}"}});
    let parser = |text_close: &str, call_open: &str| {
        let cfg = json!({"response_template": {"fields": {
            "content": {"open": "<t>", "close": text_close, "content": "text"},
            "tool_calls": {
                "open": call_open, "close": text_close, "content": "json",
                "in_text": ["<t>"], "transform": transform
            }
        }}});
        ResponseParser::from_config(&cfg.to_string())
            .unwrap()
            .unwrap()
    };
    // Held text stops before a possible closer start.
    check_reply(
        &parser("x<c>!", "<c>"),
        "<t>Ax<c>!B",
        &("AB".to_string(), Vec::new()),
    );
    // After a failed opener, an overlapping later opener still counts.
    let raw = r#"<t>ababa{"name":"ping","args":{}}</t>"#;
    let want = ("ab".to_string(), vec![("ping".to_string(), json!({}))]);
    check_reply(&parser("</t>", "aba"), raw, &want);
    // At the end, a trailing `}` stays in the JSON.
    let raw = r#"<t><c>{"name":"ping","args":{}}"#;
    let want = (String::new(), vec![("ping".to_string(), json!({}))]);
    check_reply(&parser("}!", "<c>"), raw, &want);
}
