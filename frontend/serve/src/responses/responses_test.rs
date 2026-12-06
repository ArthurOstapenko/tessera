use super::{MemoryStore, ResponseStore, StoreError, StoredResponse, to_messages};
use crate::mocks::{MockChat, MockGenerator, events, exchange, on_chat};
use crate::{Slot, route_with};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};
use tessera_chat::ResponseParser;

fn make_slot(generator: &Arc<MockGenerator>, response: Option<ResponseParser>) -> Slot {
    let chat = Arc::new(MockChat { response });
    Arc::new(OnceLock::from(on_chat(chat, generator.clone())))
}

fn send(
    slot: &Slot,
    store: &Arc<dyn ResponseStore>,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (u16, String) {
    exchange(method, path, body, |r| route_with(slot, store, r))
}

fn send_json(
    slot: &Slot,
    store: &Arc<dyn ResponseStore>,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (u16, Value) {
    let (status, text) = send(slot, store, method, path, body);
    (status, serde_json::from_str(&text).unwrap())
}

fn tool_parser() -> ResponseParser {
    let cfg = r#"{"response_template":{"fields":{
      "thinking":{"open":"<think>","close":"</think>","content":"text"},
      "tool_calls":{"open_pattern":"<tool_call>\\s*(?P<name>[^<\\s]+)","close":"</tool_call>",
        "content":"tags","content_args":{"pattern":"<arg_key>(?P<key>[\\s\\S]*?)</arg_key>\\s*<arg_value>(?P<value>[\\s\\S]*?)</arg_value>"},
        "transform":{"type":"function","function":{"name":"{name}","arguments":"{content}"}}}
    }}}"#;
    ResponseParser::from_config(cfg).unwrap().unwrap()
}

#[test]
fn responses_crud_and_chain() {
    let store: Arc<dyn ResponseStore> = Arc::new(MemoryStore::default());
    let empty: Slot = Arc::new(OnceLock::new());
    assert_eq!(
        send_json(&empty, &store, "POST", "/v1/responses", Some(json!({}))).0,
        503
    );

    let slot = make_slot(&Arc::new(MockGenerator::default()), None);
    let req = json!({
        "model": "m",
        "instructions": "be brief",
        "input": "hi",
        "max_output_tokens": 2,
        "text": {"format": {"type": "json_schema", "name": "ans", "schema": {"type": "object"}}},
        "metadata": {"k": "v"}
    });
    let (status, first) = send_json(&slot, &store, "POST", "/v1/responses", Some(req));
    assert_eq!(status, 200, "{first}");
    let id = first["id"].as_str().unwrap().to_string();
    assert_eq!(
        (status, first["object"].as_str(), first["status"].as_str()),
        (200, Some("response"), Some("completed"))
    );
    assert!(id.starts_with("resp_"));
    assert_eq!(first["output"][0]["content"][0]["text"], "hello");
    assert_eq!(first["metadata"]["k"], "v");

    let (gs, got) = send_json(&slot, &store, "GET", &format!("/v1/responses/{id}"), None);
    assert_eq!((gs, got["id"].as_str()), (200, Some(id.as_str())));

    let chain = json!({"model": "m", "previous_response_id": id, "input": "next"});
    let (cs, second) = send_json(&slot, &store, "POST", "/v1/responses", Some(chain));
    let id2 = second["id"].as_str().unwrap();
    assert_eq!(
        (cs, second["previous_response_id"].as_str()),
        (200, Some(id.as_str()))
    );
    let (is, items) = send_json(
        &slot,
        &store,
        "GET",
        &format!("/v1/responses/{id2}/input_items"),
        None,
    );
    assert_eq!(
        (is, items["object"].as_str(), items["has_more"].as_bool()),
        (200, Some("list"), Some(false))
    );
    assert_eq!(items["data"].as_array().unwrap().len(), 3);

    let no_store = json!({"model": "m", "input": "ephemeral", "store": false});
    let (_, temp) = send_json(&slot, &store, "POST", "/v1/responses", Some(no_store));
    let tid = temp["id"].as_str().unwrap();
    assert_eq!(
        send_json(&slot, &store, "GET", &format!("/v1/responses/{tid}"), None).0,
        404
    );

    let (ds, del) = send_json(
        &slot,
        &store,
        "DELETE",
        &format!("/v1/responses/{id}"),
        None,
    );
    assert_eq!(
        (ds, del["deleted"].as_bool(), del["object"].as_str()),
        (200, Some(true), Some("response.deleted"))
    );
    assert_eq!(
        send_json(&slot, &store, "GET", &format!("/v1/responses/{id}"), None).0,
        404
    );

    assert_eq!(
        send_json(
            &slot,
            &store,
            "POST",
            "/v1/responses",
            Some(json!({"model": "x", "input": "a"}))
        )
        .0,
        404
    );
    assert_eq!(
        send_json(
            &slot,
            &store,
            "POST",
            "/v1/responses",
            Some(json!({"model": "m", "previous_response_id": "missing", "input": "a"}))
        )
        .0,
        400
    );
    assert_eq!(
        send_json(
            &slot,
            &store,
            "POST",
            "/v1/responses",
            Some(json!({"model": "m", "input": "a", "background": true}))
        )
        .0,
        400
    );
}

#[test]
fn responses_tools_and_stream() {
    let history = json!([
        {"type": "message", "role": "developer", "content": "rule"},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "plan"}]},
        {"type": "function_call", "call_id": "c1", "name": "save", "arguments": "{\"a\":1}"},
        {"type": "function_call_output", "call_id": "c1", "output": "ok"}
    ]);
    let msgs = to_messages(None, history.as_array().unwrap()).unwrap();
    assert_eq!(msgs.len(), 3);
    assert_eq!(
        (
            msgs[0].role.as_str(),
            msgs[1].reasoning.as_deref(),
            msgs[2].role.as_str()
        ),
        ("system", Some("plan"), "tool")
    );

    let mock = Arc::new(MockGenerator {
        pieces: vec![
            "<think>plan</think>".into(),
            "<tool_call>save\n<arg_key>body</arg_key><arg_value>".into(),
            "alpha ".into(),
            "beta</arg_value></tool_call>".into(),
        ],
        ..MockGenerator::default()
    });
    let slot = make_slot(&mock, Some(tool_parser()));
    let store: Arc<dyn ResponseStore> = Arc::new(MemoryStore::default());
    let body = json!({
        "model": "m",
        "input": "go",
        "tools": [{"type": "function", "name": "save", "parameters": {"type": "object"}}],
        "tool_choice": {"type": "function", "name": "save"}
    });
    let (status, whole) = send_json(&slot, &store, "POST", "/v1/responses", Some(body.clone()));
    assert_eq!(
        (
            status,
            whole["output"][0]["type"].as_str(),
            whole["output"][1]["type"].as_str()
        ),
        (200, Some("reasoning"), Some("function_call"))
    );
    assert_eq!(whole["output"][1]["name"], "save");

    let mut streamed = body;
    streamed["stream"] = Value::Bool(true);
    let (ss, sse) = send(&slot, &store, "POST", "/v1/responses", Some(streamed));
    assert_eq!(ss, 200);
    let mut args = String::new();
    let mut completed_id = String::new();
    for (seq, v) in events(&sse).into_iter().enumerate() {
        assert_eq!(v["sequence_number"].as_u64(), Some(seq as u64));
        match v["type"].as_str() {
            Some("response.function_call_arguments.delta") => {
                args.push_str(v["delta"].as_str().unwrap());
            }
            Some("response.completed") => {
                completed_id = v["response"]["id"].as_str().unwrap().into();
            }
            _ => {}
        }
    }
    assert!(sse.contains("event: response.reasoning_text.delta\n"));
    assert_eq!(
        serde_json::from_str::<Value>(&args).unwrap(),
        json!({"body": "alpha beta"})
    );
    assert_eq!(
        send_json(
            &slot,
            &store,
            "GET",
            &format!("/v1/responses/{completed_id}"),
            None
        )
        .0,
        200
    );
}

struct FailingStore;

impl ResponseStore for FailingStore {
    fn save(&self, _record: StoredResponse) -> Result<(), StoreError> {
        Err("disk full".into())
    }
    fn get(&self, _id: &str) -> Result<Option<StoredResponse>, StoreError> {
        Err("db offline".into())
    }
    fn delete(&self, _id: &str) -> Result<bool, StoreError> {
        Err("db offline".into())
    }
}

#[test]
fn pluggable_store_errors() {
    let slot = make_slot(&Arc::new(MockGenerator::default()), None);
    let store: Arc<dyn ResponseStore> = Arc::new(FailingStore);
    assert_eq!(
        send_json(
            &slot,
            &store,
            "POST",
            "/v1/responses",
            Some(json!({"model": "m", "input": "hi"}))
        )
        .0,
        500
    );
    assert_eq!(
        send_json(&slot, &store, "GET", "/v1/responses/resp_1", None).0,
        500
    );
    assert_eq!(
        send_json(&slot, &store, "DELETE", "/v1/responses/resp_1", None).0,
        500
    );
}

/// `--sampling-defaults model` values fill knobs a request leaves out.
#[test]
fn model_sampling_fills() {
    let generator = Arc::new(MockGenerator {
        pieces: vec!["Yes.<|end_message|>".into()],
        ..MockGenerator::default()
    });
    let mut slot = crate::mocks::inkling(&generator, "none", None);
    let model = Arc::get_mut(&mut slot).and_then(|s| s.get_mut()).unwrap();
    model.default_sampling = tessera_tasks::api::SamplingDefaults {
        temperature: Some(0.6),
        think_temperature: Some(0.9),
        top_p: Some(0.9),
        top_k: Some(20),
        min_p: Some(0.05),
    };
    let heard = |s: &Slot, path: &str, body: Value| {
        assert_eq!(crate::mocks::call(s, path, Some(body)).0, 200, "{path}");
        generator.asked.lock().unwrap().take().unwrap()
    };
    let said = json!([{"role": "user", "content": "hi"}]);
    let routes = [
        ("/v1/completions", json!({"prompt": "hi"})),
        ("/v1/chat/completions", json!({"messages": said})),
        ("/v1/responses", json!({"input": "hi"})),
        ("/v1/messages", json!({"max_tokens": 4, "messages": said})),
    ];
    for (path, mut body) in routes {
        let s = heard(&slot, path, body.clone()).sampling;
        assert_eq!(
            (s.temperature, s.think_temperature, s.top_p),
            (0.6, Some(0.9), 0.9)
        );
        assert_eq!((s.top_k, s.min_p), (20, 0.05));
        body["temperature"] = Value::Null;
        if path == "/v1/chat/completions" {
            body["chat_template_kwargs"] = json!({"enable_thinking":false});
        }
        assert_eq!(heard(&slot, path, body.clone()).sampling, s);
        (body["temperature"], body["top_k"]) = (json!(0), json!(-1));
        let s = heard(&slot, path, body.clone()).sampling;
        assert_eq!(
            (s.temperature, s.think_temperature, s.top_k),
            (0.0, None, 0)
        );
        body["think_temperature"] = json!(1.0);
        assert_eq!(
            heard(&slot, path, body.clone()).sampling.think_temperature,
            Some(1.0)
        );
        body["think_temperature"] = json!(-0.1);
        assert_eq!(crate::mocks::call(&slot, path, Some(body)).0, 400, "{path}");
    }
    let cfg = r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>","content":"text"}}}}"#;
    let p = tessera_chat::ResponseParser::from_config(cfg).unwrap();
    let tslot = crate::mocks::loaded_with(&generator, true, p);
    for (text, want) in [("hi", false), ("hi\n<think>\n", true)] {
        let b = json!({"prompt": text, "think_temperature": 0.9});
        assert_eq!(heard(&tslot, "/v1/completions", b).starts_thinking, want);
    }
}
