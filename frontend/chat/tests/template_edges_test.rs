use serde_json::json;
use std::path::Path;
use tessera_chat::{
    Chat, FunctionCall, Message, RenderOptions, ResponseEvent, ResponseParser, Template, ToolCall,
    choose_effort,
};

#[test]
fn tojson_ascii_escape() {
    let src = "{{ tools[0] | tojson(ensure_ascii=True) }}|\
               {{ tools[1] | tojson(ensure_ascii=True, indent=2) }}|\
               {{ tools[0] | tojson(ensure_ascii=True, indent=36) }}";
    let tmpl = Template::new(src.into()).unwrap();
    let tools = [json!({"ok": "plain"}), json!({"jp": "日本", "em": "🚀"})];
    let opts = RenderOptions {
        tools: &tools,
        ..Default::default()
    };
    let got = tmpl.render_options(&[], &opts).unwrap();
    let parts: Vec<&str> = got.split('|').collect();
    assert_eq!(parts[0], r#"{"ok": "plain"}"#);
    assert_eq!(
        parts[1],
        "{\n  \"jp\": \"\\u65e5\\u672c\",\n  \"em\": \"\\ud83d\\ude80\"\n}"
    );
    let pad = " ".repeat(36);
    assert_eq!(parts[2], format!("{{\n{pad}\"ok\": \"plain\"\n}}"));
}

#[test]
fn generation_and_args() {
    // Plain word "generation" without Jinja tag stays intact.
    let kept = Template::new("next generation: {{ messages[0].content }}".into()).unwrap();
    let msg = [Message::text("user", "ok")];
    assert_eq!(kept.render(&msg, true).unwrap(), "next generation: ok");

    // Template joining arguments as text triggers stringification retry.
    let src = "{% for m in messages %}{% for tc in m.tool_calls %}\
               {{ tc.function.name }}:{{ tc.function.arguments + '!' }}{% endfor %}{% endfor %}";
    let tmpl = Template::new(src.into()).unwrap();
    let call = ToolCall {
        id: None,
        kind: "function".into(),
        function: FunctionCall {
            name: "f".into(),
            arguments: json!({"a": 1}),
        },
    };
    let m = Message {
        role: "assistant".into(),
        tool_calls: Some(vec![call]),
        ..Default::default()
    };
    assert_eq!(tmpl.render(&[m], true).unwrap(), "f:{\"a\":1}!");
}

#[test]
fn tojson_sort_and_separators() {
    let src = "{{ tools[0] | tojson(sort_keys=true, separators=(',', ':')) }}|\
               {{ tools[0] | tojson(sort_keys=false, separators=(',', ':')) }}|\
               {{ tools[0] | tojson(sort_keys=true, indent=2, separators=(',', ':')) }}|\
               {{ tools | tojson(sort_keys=true, separators=(',', ':')) }}";
    let tmpl = Template::new(src.into()).unwrap();
    let tools = [json!({"b": {"z": 1, "a": 2}, "a": [3, 1]})];
    let opts = RenderOptions {
        tools: &tools,
        ..Default::default()
    };
    let got = tmpl.render_options(&[], &opts).unwrap();
    let parts: Vec<&str> = got.split('|').collect();
    assert_eq!(parts[0], r#"{"a":[3,1],"b":{"a":2,"z":1}}"#);
    assert_eq!(parts[1], r#"{"b":{"z":1,"a":2},"a":[3,1]}"#);
    assert_eq!(
        parts[2],
        "{\n  \"a\":[\n    3,\n    1\n  ],\n  \"b\":{\n    \"a\":2,\n    \"z\":1\n  }\n}"
    );
    assert_eq!(parts[3], r#"[{"a":[3,1],"b":{"a":2,"z":1}}]"#);
    let bad = Template::new("{{ tools | tojson(separators=(',',)) }}".into()).unwrap();
    assert!(bad.render_options(&[], &opts).is_err());
}

#[test]
fn framed_response_parser() {
    let cfg = r#"{"response_template":{"fields":{
      "reasoning_content":{"open_pattern":"(?:<\\|message_model\\|>[^<]*)?<\\|content_thinking\\|>","close":"<|end_message|>","repeats":true,"content":"text"},
      "content":{"open_pattern":"(?:<\\|message_model\\|>[^<]*)?<\\|content_(?:text|tool_error|invoke_tool_text)\\|>","close":"<|end_message|>","repeats":true,"content":"text"},
      "tool_calls":{"open_pattern":"(?:<\\|message_model\\|>[^<]*)?<\\|content_invoke_tool_json\\|>","close":"<|end_message|>","repeats":true,"content":"json",
        "transform":{"type":"function","function":{"name":"{content.name}","arguments":"{content.args}"}}}
    }}}"#;
    let parser = ResponseParser::from_config(cfg).unwrap().unwrap();
    let m = parser.markers();
    assert_eq!(m.think_open, ["<|content_thinking|>"]);
    assert_eq!(m.call_open, ["<|content_invoke_tool_json|>"]);
    assert_eq!(m.think_close, ["<|end_message|>"]);
    assert_eq!(
        parser.call_prefix(Some("report_word")).as_deref(),
        Some(
            r#"<|message_model|>report_word<|content_invoke_tool_json|>{"name":"report_word","args":"#
        )
    );

    let pieces = [
        "<|mes",
        "sage_model|><|content_",
        "thinking|>plan<|end_",
        "message|><|message_model|><|content_text|>hi ",
        "there<|end_message|><|message_model|>report_",
        "word<|content_invoke_tool_json|>{\"name\":\"report_word\",\"args\":",
        "{\"word\":\"am",
        "ber\"}}<|end_message|><|message_model|>ping<|content_invoke_tool_json|>",
        "{\"name\":\"ping\"}<|end_message|><|message_model|><|content_text|>done<|end_message|>",
    ];
    let mut stream = parser.stream(true, false);
    let mut events = Vec::new();
    for piece in pieces {
        stream.push(piece, &mut events);
    }
    stream.finish(&mut events);
    assert!(
        events.iter().any(
            |e| matches!(e, ResponseEvent::ToolCallStart { name, .. } if name == "report_word")
        )
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ResponseEvent::ToolCallArgs(s) if s.contains("am")))
    );
    let joined = pieces.concat();
    let parsed = parser.parse(&joined, true, false);
    assert_eq!(parsed.reasoning, "plan");
    assert_eq!(parsed.content, "hi theredone");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].function.name, "report_word");
    assert_eq!(
        parsed.tool_calls[0].function.arguments,
        json!({"word": "amber"})
    );
    assert_eq!(parsed.tool_calls[1].function.name, "ping");
    assert_eq!(parsed.tool_calls[1].function.arguments, json!({}));
}

#[test]
fn glm53_multimodal_thinking() {
    use tessera_chat::{Message, MessagePart, RenderOptions, ResponseParser, Template};
    let glm53_src = concat!(
        "[gMASK]<sop>",
        "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}",
        "{%- if effective_reasoning_effort is not none -%}<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}{%- endif -%}",
        "{%- if tools -%}<tool_call><arg_key>{%- endif -%}",
        "{%- for m in messages -%}",
        "{%- if m.role == 'user' -%}<|user|>",
        "{%- if m.content is string -%}{{ m.content }}",
        "{%- else -%}{%- for item in m.content -%}",
        "{%- if item.type == 'text' -%}{{ item.text }}",
        "{%- elif item.type in ['image', 'image_url'] -%}<reminder>You are unable to process this image.</reminder>",
        "{%- endif -%}{%- endfor -%}{%- endif -%}",
        "{%- endif -%}{%- endfor -%}",
        "{%- if add_generation_prompt -%}<|assistant|>{{- '<think>' -}}{%- endif -%}"
    );
    let t = Template::new(glm53_src.into()).unwrap();
    let parser = ResponseParser::builtin(&t).unwrap().unwrap();
    let mark = "<|image|>";
    let wrap = "<|begin_of_image|><|image|><|end_of_image|>";

    // Text-only keeps Reasoning Effort and trailing open <think>.
    let text_msg = [Message::text("user", "2+2?")];
    let low = RenderOptions {
        reasoning_effort: Some("low"),
        ..Default::default()
    };
    let (txt_out, txt_ord) = t.render_multimodal(&text_msg, &low, mark, wrap).unwrap();
    assert!(txt_ord.is_empty());
    assert_eq!(
        txt_out,
        "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>2+2?<|assistant|><think>"
    );
    assert!(parser.starts_thinking(&txt_out));

    // Sentinel fallback closes <think> by default and with reasoning_effort.
    let img_msg = [Message {
        role: "user".into(),
        parts: Some(vec![
            MessagePart::ImageUrl {},
            MessagePart::Text {
                text: "List shapes".into(),
            },
        ]),
        ..Message::default()
    }];
    let want_closed = "[gMASK]<sop><|user|><|begin_of_image|><|image|><|end_of_image|>List shapes<|assistant|><think></think>";
    for opts in [
        RenderOptions::default(),
        low,
        RenderOptions {
            think: Some(false),
            ..Default::default()
        },
    ] {
        let (out, ord) = t.render_multimodal(&img_msg, &opts, mark, wrap).unwrap();
        assert_eq!((out.as_str(), ord.as_slice()), (want_closed, &[0][..]));
        assert!(!parser.starts_thinking(&out));
    }

    // Explicit enable_thinking=true preserves open <think> on multimodal prompts.
    let force_think = RenderOptions {
        think: Some(true),
        reasoning_effort: Some("low"),
        ..Default::default()
    };
    let (open_out, open_ord) = t
        .render_multimodal(&img_msg, &force_think, mark, wrap)
        .unwrap();
    assert_eq!(open_ord, [0]);
    assert_eq!(
        open_out,
        "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|><|begin_of_image|><|image|><|end_of_image|>List shapes<|assistant|><think>"
    );
    assert!(parser.starts_thinking(&open_out));

    // Native multimodal templates keep their own <think> state.
    let native_think = Template::new(
        "{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% else %}<|image|>{% endif %}{% endfor %}{% endif %}{% endfor %}<|assistant|><think>".into(),
    )
    .unwrap();
    let (nat_out, nat_ord) = native_think
        .render_multimodal(&img_msg, &RenderOptions::default(), mark, wrap)
        .unwrap();
    assert_eq!(nat_ord, [0]);
    assert!(parser.starts_thinking(&nat_out));
}

#[test]
fn ergo_response_template() {
    let chat_src = concat!(
        "{%- macro schema_of(parameters) -%}",
        "{%- set schema = namespace(value={}) -%}",
        "{%- if 'type' not in parameters -%}{%- set schema.value = {'type': 'object'} -%}",
        "{%- if 'properties' not in parameters -%}{%- set schema.value = dict(schema.value, properties={}) -%}{%- endif -%}{%- endif -%}",
        "{%- for key, value in parameters.items() -%}",
        "{%- set schema.value = dict(schema.value, **{key: value}) -%}",
        "{%- endfor -%}",
        "{{- schema.value | tojson(ensure_ascii=false, separators=(',', ':'), sort_keys=false) -}}",
        "{%- endmacro -%}",
        "{%- if messages | selectattr('role', 'in', ['system', 'developer']) | list | length == 0 -%}System<ctrl0>default{%- if tools -%}{{- schema_of(tools[0].function.parameters) -}}{%- endif -%}<ctrl100>{%- endif -%}",
        "{%- for m in messages -%}{{- '\n' ~ m.role ~ '<ctrl0>' ~ (m.content or '') ~ '<ctrl100>' -}}",
        "{%- if m.role == 'assistant' and m.tool_calls -%}",
        "{%- set ids = m.tool_calls | selectattr('id', 'defined') | map(attribute='id') | unique | list -%}",
        "{%- for cid in ids -%}[{{ cid }}]{%- endfor -%}",
        "{%- endif -%}{%- endfor -%}",
        "{%- if add_generation_prompt -%}{{- '\nAssistant<ctrl0><ctrl1>' -}}{%- endif -%}",
    );
    let tmpl = Template::new(chat_src.into()).unwrap();
    let tools = [json!({"type": "function", "function": {
        "name": "ping",
        "parameters": {"properties": {"x": {"type": "integer"}}}
    }})];
    let opts = RenderOptions {
        tools: &tools,
        ..Default::default()
    };
    let history = [
        Message::text("user", "hi"),
        Message {
            role: "assistant".into(),
            tool_calls: Some(vec![ToolCall {
                id: Some("c1".into()),
                kind: "function".into(),
                function: FunctionCall {
                    name: "ping".into(),
                    arguments: json!({"x": 1}),
                },
            }]),
            ..Default::default()
        },
    ];
    let rendered = tmpl.render_options(&history, &opts).unwrap();
    assert!(rendered.contains(r#"{"type":"object","properties":{"x":{"type":"integer"}}}"#));
    assert!(rendered.contains("[c1]"));

    let cfg = r#"{"response_template":{"defaults":{"role":"assistant"},"start_anchor":"Assistant<ctrl0>","fields":{
      "reasoning_content":{"open":"<ctrl1>","close":"<ctrl2>","content":"text"},
      "tool_calls":{"open":"<ctrl3>","close":"<ctrl4>","repeats":true,"content":"json","transform":{"type":"function","function":"{content}"}},
      "content":{"close":["<ctrl100>","<eos>"],"content":"text","repeats":true,"join":""}
    }}}"#;
    let parser = ResponseParser::from_config(cfg).unwrap().unwrap();
    assert!(parser.starts_thinking(&rendered));
    let raw = "think<ctrl2>hello<ctrl3>{\"name\":\"ping\",\"arguments\":{\"x\":1}}<ctrl4><ctrl100>";
    let parsed = parser.parse(raw, true, true);
    assert_eq!(
        (parsed.reasoning.as_str(), parsed.content.as_str()),
        ("think", "hello")
    );
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].function.name, "ping");
    assert_eq!(parsed.tool_calls[0].function.arguments, json!({"x": 1}));
    assert_eq!(
        parser.call_prefix(Some("ping")).as_deref(),
        Some(r#"<ctrl3>{"name": "ping", "arguments": "#)
    );
}

const INKLING: &str = r#"{%- set eff = reasoning_effort if reasoning_effort is defined else 0.9 -%}
{%- if eff is string and eff not in ["none", "low"] %}{{ raise_exception("bad effort") }}{% endif -%}
Thinking effort level: {{ {"none": 0, "low": 0.2}[eff] if eff is string else eff }}
{%- if false %}<|content_invoke_tool_json|>{% endif %}"#;

#[test]
fn thinking_off_by_effort() {
    let t = Template::new(INKLING.into()).unwrap();
    let level = |think, effort| t.render_with(&[], think, effort).unwrap();
    assert_eq!(level(true, None), "Thinking effort level: 0.9");
    assert_eq!(level(true, Some("0.5")), "Thinking effort level: 0.5");
    assert_eq!(level(false, None), "Thinking effort level: 0");
    assert_eq!(level(false, Some("low")), "Thinking effort level: 0");
    let parser = ResponseParser::builtin(&t).unwrap().unwrap();
    let (off, _) = parser.thinking_off(false).unwrap();
    let reply = parser.parse(&format!("{off}Yes.<|end_message|>"), true, false);
    assert_eq!(
        (reply.content.as_str(), reply.reasoning.as_str()),
        ("Yes.", "")
    );
    let call = r#"<|content_invoke_tool_json|>{"name": "ping", "args": {}}<|end_message|>"#;
    let reply = parser.parse(call, true, false);
    let name = reply.tool_calls[0].function.name.as_str();
    assert_eq!((name, reply.reasoning.as_str()), ("ping", ""));
    let reads = "{% if reasoning_effort == 'none' %}none\
{% elif enable_thinking is false %}off{% endif %}";
    let reads = Template::new(reads.into()).unwrap();
    assert_eq!(reads.render(&[], false).unwrap(), "off");
}

/// Inkling-2's own chat and response templates, without `thinking_off`.
const INKLING_CONFIG: &str = include_str!("inkling2_tokenizer_config.json");

#[test]
fn own_template_thinking_off() {
    let chat = |config: &str| {
        let mut config: serde_json::Value = serde_json::from_str(config).unwrap();
        config["chat_template"] = json!(INKLING);
        let chat = Chat::from_config(Path::new(""), &config.to_string()).unwrap();
        chat.response.unwrap()
    };
    let parser = chat(INKLING_CONFIG);
    let text = "<|message_model|><|content_text|>";
    assert_eq!(parser.thinking_off(false), Some((text, None)));
    assert_eq!(parser.thinking_off(true), Some(("", Some(96))));
    let other = chat(&INKLING_CONFIG.replace("content_thinking", "content_reasoning"));
    assert_eq!(other.thinking_off(false), None);
}

#[test]
fn inherits_text_calls() {
    let bfcl = concat!(
        "<|message_model|><|content_text|>ChaFod<|content_invoke_tool_json|>",
        r#"{"name":"ChaFod","args":{"TheFod":"PIZZA"}}<|end_message|>"#
    );
    let calls = |edit: fn(&mut serde_json::Value)| {
        let mut cfg: serde_json::Value = serde_json::from_str(INKLING_CONFIG).unwrap();
        edit(&mut cfg["response_template"]["fields"]);
        let own = ResponseParser::from_config(&cfg.to_string()).unwrap();
        let chat = Template::new("{{ '<|content_invoke_tool_json|>' }}".into()).unwrap();
        let chat = Chat::with_parser(Some(chat), own).unwrap();
        chat.response
            .unwrap()
            .parse(bfcl, true, false)
            .tool_calls
            .len()
    };
    let own = ResponseParser::from_config(INKLING_CONFIG)
        .unwrap()
        .unwrap();
    assert_eq!(own.parse(bfcl, true, false).tool_calls.len(), 0);
    assert_eq!(calls(|_| {}), 1);
    assert_eq!(calls(|f| f["tool_calls"]["in_text"] = json!([])), 0);
    let lookahead = |f: &mut serde_json::Value| {
        f["content"]["close"] = json!(null);
        f["content"]["close_pattern"] = json!(r"<\|end_message\|>|(?=<next>)");
    };
    assert_eq!(calls(lookahead), 0);
}

#[test]
fn effort_precedence() {
    let cases = [
        ((None, None, None), (None, None)),
        ((None, None, Some("none")), (Some(false), Some("none"))),
        ((None, Some("0"), None), (Some(false), Some("0"))),
        ((None, Some("low"), Some("none")), (None, Some("low"))),
        (
            (Some(false), None, Some("high")),
            (Some(false), Some("high")),
        ),
        ((Some(true), None, Some("none")), (Some(true), None)),
        (
            (Some(true), Some("none"), Some("low")),
            (Some(true), Some("low")),
        ),
    ];
    for ((think, effort, fallback), want) in cases {
        assert_eq!(choose_effort(think, effort, fallback), want);
    }
    let chat = Chat::with_parser(Some(Template::new(INKLING.into()).unwrap()), None).unwrap();
    assert!(chat.check_effort("0.5").is_ok() && chat.check_effort("bogus").is_err());
}

fn stream_parts(
    parser: &ResponseParser,
    chunks: &[&str],
    in_thinking: bool,
) -> (String, String, usize) {
    let mut stream = parser.stream(true, in_thinking);
    let mut events = Vec::new();
    for part in chunks {
        stream.push(part, &mut events);
    }
    stream.finish(&mut events);
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), 0usize);
    for ev in events {
        match ev {
            ResponseEvent::Reasoning(s) => reasoning.push_str(&s),
            ResponseEvent::Content(s) => content.push_str(&s),
            ResponseEvent::ToolCall(_) | ResponseEvent::ToolCallEnd => calls += 1,
            ResponseEvent::ToolCallStart { .. } | ResponseEvent::ToolCallArgs(_) => {}
        }
    }
    (reasoning, content, calls)
}

#[test]
fn compact_think_streaming() {
    let tmpl = Template::new("{{ '<tool_call>\\n<function=' }}".into()).unwrap();
    let parser = ResponseParser::builtin(&tmpl).unwrap().unwrap();
    assert!(parser.starts_thinking("<|im_start|>assistant\n<think>"));
    assert!(parser.starts_thinking("<|im_start|>assistant\n<think>\n"));
    assert!(!parser.starts_thinking("<|im_start|>assistant\n<think></think>"));
    assert!(!parser.starts_thinking("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

    let cases: &[(&str, bool, &str, &str, usize)] = &[
        ("<think>plan</think>answer", false, "plan", "answer", 0),
        ("<think></think>answer", false, "", "answer", 0),
        (
            "<think>\nplan\n</think>\n\nanswer",
            false,
            "plan",
            "answer",
            0,
        ),
        ("<think>\n\n</think>\n\nanswer", false, "", "answer", 0),
        ("plan</think>answer", true, "plan", "answer", 0),
        ("</think>answer", true, "", "answer", 0),
        (
            "<think>check</think><tool_call><function=ping><parameter=x>1</parameter></function></tool_call>",
            false,
            "check",
            "",
            1,
        ),
    ];
    for &(raw, in_think, want_r, want_c, want_calls) in cases {
        let whole = parser.parse(raw, true, in_think);
        assert_eq!(
            (
                whole.reasoning.as_str(),
                whole.content.as_str(),
                whole.tool_calls.len()
            ),
            (want_r, want_c, want_calls),
            "parse: {raw:?}"
        );
        for cut in 0..=raw.len() {
            assert_eq!(
                stream_parts(&parser, &[&raw[..cut], &raw[cut..]], in_think),
                (want_r.into(), want_c.into(), want_calls),
                "split {cut} of {raw:?}"
            );
        }
    }
    assert_eq!(
        stream_parts(
            &parser,
            &["<think>", "\n", "plan", "\n", "</think>", "\n\n", "ok"],
            false
        ),
        ("plan".into(), "ok".into(), 0)
    );
    assert_eq!(
        stream_parts(&parser, &["<think>", "</think>", "ok"], false),
        (String::new(), "ok".into(), 0)
    );
}

const COMPACT_EFFORT_TMPL: &str = concat!(
    "{%- set valid = ('xhigh', 'high', 'low', 'off') -%}",
    "{%- if enable_thinking is defined and enable_thinking is not boolean -%}",
    "{{ raise_exception('enable_thinking must be bool') }}{%- endif -%}",
    "{%- if reasoning_effort is defined and reasoning_effort not in valid -%}",
    "{{ raise_exception('invalid effort: ' ~ reasoning_effort) }}{%- endif -%}",
    "{%- if enable_thinking is defined and reasoning_effort is defined -%}",
    "{%- if (enable_thinking is false and reasoning_effort != 'off') or ",
    "(enable_thinking is true and reasoning_effort == 'off') -%}",
    "{{ raise_exception('conflicting thinking options') }}{%- endif -%}{%- endif -%}",
    "{%- set eff = reasoning_effort if reasoning_effort is defined else ",
    "('off' if enable_thinking is defined and enable_thinking is false else 'high') -%}",
    "{%- set keep = preserve_thinking if preserve_thinking is defined and preserve_thinking is boolean else false -%}",
    "effort={{ eff }};",
    "{%- if tools -%}",
    "{%- for t in tools | sort(attribute='function.name') -%}",
    "<tool_call><function={{ t.function.name }}>",
    "{%- for k, v in t.function.parameters | items -%}[{{ k }}={{ v }}]{%- endfor -%}",
    "{%- endfor -%}{%- endif -%}",
    "{%- for m in messages -%}",
    "{%- if m.role == 'assistant' -%}",
    "{%- generation -%}",
    "{%- if keep and m.reasoning_content -%}<think>{{ m.reasoning_content }}</think>{%- endif -%}",
    "{{ m.content or '' }}{%- endgeneration -%}",
    "{%- elif m.role == 'tool' -%}<tool_response>{{ m.content }}</tool_response>",
    "{%- else -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endif -%}",
    "{%- endfor -%}",
    "{%- if add_generation_prompt -%}<|im_start|>assistant\n",
    "{% if eff == 'off' %}<think></think>{% else %}<think>{% endif %}{%- endif -%}"
);

#[test]
fn off_effort_jinja() {
    for (args, want) in [
        ((None, Some("off"), None), (Some(false), Some("off"))),
        ((None, None, Some("off")), (Some(false), Some("off"))),
        (
            (None, Some("minimal"), None),
            (Some(false), Some("minimal")),
        ),
        ((None, Some("xhigh"), Some("off")), (None, Some("xhigh"))),
        (
            (Some(true), Some("off"), Some("xhigh")),
            (Some(true), Some("xhigh")),
        ),
        ((Some(true), None, Some("off")), (Some(true), None)),
    ] {
        assert_eq!(choose_effort(args.0, args.1, args.2), want);
    }

    let tmpl = Template::new(COMPACT_EFFORT_TMPL.into()).unwrap();
    let chat = Chat::with_parser(Some(tmpl), None).unwrap();
    let parser = chat.response.as_ref().unwrap();
    let t = chat.template.as_ref().unwrap();
    let tools = [
        json!({"type": "function", "function": {"name": "zeta", "parameters": {"b": 2}}}),
        json!({"type": "function", "function": {"name": "alpha", "parameters": {"a": 1}}}),
    ];
    let history = [
        Message::text("user", "hi"),
        Message {
            role: "assistant".into(),
            content: Some("done".into()),
            reasoning: Some("prior".into()),
            ..Message::default()
        },
        Message::text("tool", "ok"),
    ];

    let render = |think, effort, clear| {
        let opts = RenderOptions {
            think,
            clear_thinking: clear,
            reasoning_effort: effort,
            tools: &tools,
        };
        t.render_options(&history, &opts).unwrap()
    };

    let def = render(None, None, None);
    assert!(def.starts_with(
        "effort=high;<tool_call><function=alpha>[a=1]<tool_call><function=zeta>[b=2]"
    ));
    assert!(def.contains("<tool_response>ok</tool_response>"));
    assert!(!def.contains("<think>prior</think>"));
    assert!(def.ends_with("<|im_start|>assistant\n<think>") && parser.starts_thinking(&def));
    let kept = render(None, Some("xhigh"), Some(false));
    assert!(kept.starts_with("effort=xhigh;") && kept.contains("<think>prior</think>done"));

    for (think, effort, want_eff, want_open) in [
        (None, Some("low"), "low", true),
        (None, Some("medium"), "high", true),
        (None, Some("xhigh"), "xhigh", true),
        (None, Some("max"), "xhigh", true),
        (None, Some("off"), "off", false),
        (None, Some("none"), "off", false),
        (None, Some("minimal"), "off", false),
        (None, Some("0"), "off", false),
        (Some(false), None, "off", false),
        (Some(false), Some("high"), "off", false),
        (Some(true), Some("off"), "high", true),
        (Some(true), Some("none"), "high", true),
        (Some(true), Some("xhigh"), "xhigh", true),
    ] {
        let out = render(think, effort, None);
        assert!(out.starts_with(&format!("effort={want_eff};")), "{out}");
        assert_eq!(parser.starts_thinking(&out), want_open, "{out}");
    }

    assert!(chat.check_effort("xhigh").is_ok());
    assert!(chat.check_effort("off").is_ok());
    assert!(chat.check_effort("none").is_ok());
    assert!(chat.check_effort("medium").is_ok());
    assert!(chat.check_effort("max").is_ok());
    assert!(chat.check_effort("bogus").is_err());

    // Strict mutually-exclusive templates also succeed without conflict.
    let excl = "{%- if enable_thinking is defined and reasoning_effort is defined -%}\
{{ raise_exception('both set') }}{%- endif -%}\
{%- set e = reasoning_effort if reasoning_effort is defined else ('off' if enable_thinking is false else 'high') -%}\
{{ e }}";
    let te = Template::new(excl.into()).unwrap();
    let msg = [Message::text("user", "hi")];
    for (think, effort, want) in [
        (Some(false), Some("high"), "off"),
        (Some(false), Some("off"), "off"),
        (Some(true), Some("off"), "high"),
        (Some(true), Some("xhigh"), "xhigh"),
        (None, Some("none"), "off"),
    ] {
        let opts = RenderOptions {
            think,
            reasoning_effort: effort,
            ..Default::default()
        };
        assert_eq!(te.render_options(&msg, &opts).unwrap(), want);
    }

    // Templates declaring "medium" keep "medium" unchanged.
    let with_med = "{%- if reasoning_effort not in ['off', 'low', 'medium', 'high'] -%}\
{{ raise_exception('bad') }}{%- endif -%}{{ reasoning_effort }}";
    let tm = Template::new(with_med.into()).unwrap();
    assert_eq!(
        tm.render_with(&msg, true, Some("medium")).unwrap(),
        "medium"
    );
    // Without "xhigh", "max" means "high". A declared "max" stays.
    assert_eq!(tm.render_with(&msg, true, Some("max")).unwrap(), "high");
    let with_max = "{%- if reasoning_effort not in ['off', 'high', 'max'] -%}\
{{ raise_exception('bad') }}{%- endif -%}{{ reasoning_effort }}";
    let tx = Template::new(with_max.into()).unwrap();
    assert_eq!(tx.render_with(&msg, true, Some("max")).unwrap(), "max");
}

#[test]
fn tojson_floats() {
    let tmpl = Template::new("{{ tools[0] | tojson }}".into()).unwrap();
    // Exact midpoints of two shortest decimals.
    let ties = [1124109739155237.0 / 8.0, 39.0 * 2f64.powi(-22)];
    let tools = [json!([
        1e16,
        9999999999999998.0,
        0.0001,
        9.9e-5,
        -2.5e-5,
        1e300,
        -0.0,
        ties[0],
        ties[1]
    ])];
    let opts = RenderOptions {
        tools: &tools,
        ..Default::default()
    };
    assert_eq!(
        tmpl.render_options(&[], &opts).unwrap(),
        "[1e+16, 9999999999999998.0, 0.0001, 9.9e-05, -2.5e-05, 1e+300, -0.0, \
         140513717394404.62, 9.298324584960938e-06]"
    );
}

/// Hugging Face's render of the `inkling2_tool_history` messages.
const INKLING_HISTORY: &str = include_str!("inkling2_history.txt");

#[test]
fn inkling2_tool_history() {
    let tools = [
        json!({"type": "function", "function": {"name": "get_weather",
            "description": "Weather for a city, in °C",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}),
        json!({"type": "function", "function": {"name": "train",
            "description": "Run a training step",
            "parameters": {"type": "object", "properties": {
                "lr": {"type": "number", "minimum": 0.00001}, "steps": {"type": "integer"}}}}}),
    ];
    let call = |id: &str, name: &str, args| json!({"id": id, "function": {"name": name, "arguments": args}});
    let history = json!([
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "Weather in Paris, then train twice."},
        {"role": "assistant", "content": null, "reasoning": "Weather first.",
            "tool_calls": [call("c1", "get_weather", json!({"unit": "c", "city": "Paris"}))]},
        {"role": "tool", "content": "{\"temp\": 21.5}", "tool_call_id": "c1"},
        {"role": "assistant", "content": "Training now.", "tool_calls": [
            call("c2", "train", json!({"steps": 10, "lr": 0.00002})),
            call("c3", "train", json!({"steps": 20, "lr": 0.0001}))]},
        {"role": "tool", "content": "loss 0.5", "tool_call_id": "c2"},
        {"role": "tool", "content": "loss 0.4", "name": "train"},
        {"role": "assistant", "content": "Paris is 21.5 °C. Loss fell to 0.4."},
        {"role": "user", "content": "And Rome?"}
    ]);
    let messages: Vec<Message> = serde_json::from_value(history).unwrap();
    let opts = RenderOptions {
        tools: &tools,
        ..Default::default()
    };
    let chat = Chat::from_config(Path::new(""), INKLING_CONFIG).unwrap();
    let tmpl = chat.template.unwrap();
    assert_eq!(
        tmpl.render_options(&messages, &opts).unwrap(),
        INKLING_HISTORY
    );
}

#[test]
fn compat_template_fallback() {
    let dir = tessera_testkit::scratch(&format!("chat-compat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let compat = dir.join("tokenizer-compat");
    std::fs::create_dir_all(&compat).unwrap();

    let empty_cfg = r#"{"eos_token": "<|im_end|>"}"#;
    assert!(Template::from_config(&dir, empty_cfg).unwrap().is_none());

    std::fs::write(compat.join("chat_template.jinja"), "compat:{{ eos_token }}").unwrap();
    let from_compat = Template::from_config(&dir, empty_cfg).unwrap().unwrap();
    assert_eq!(from_compat.render(&[], true).unwrap(), "compat:<|im_end|>");

    std::fs::write(dir.join("chat_template.jinja"), "root:{{ eos_token }}").unwrap();
    let from_root = Template::from_config(&dir, empty_cfg).unwrap().unwrap();
    assert_eq!(from_root.render(&[], true).unwrap(), "root:<|im_end|>");

    let inline_cfg = r#"{"eos_token": "<|im_end|>", "chat_template": "inline:{{ eos_token }}"}"#;
    let from_inline = Template::from_config(&dir, inline_cfg).unwrap().unwrap();
    assert_eq!(from_inline.render(&[], true).unwrap(), "inline:<|im_end|>");

    let _ = std::fs::remove_dir_all(&dir);
}
