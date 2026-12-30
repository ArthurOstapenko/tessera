use crate::delegate::{Backend, Delegator, Outcome, ResponsesConfig, RunSpec, parse_update};
use crate::live::{Input, close, create};
use crate::live_test::{PATH, body, caller, dial, listen, post, refused, speak, wait};
use crate::prefill_test::{VisLog, shown};
use crate::realtime_test::{done_step, prompt};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Duration;
use tessera_chat::{FunctionCall, Message, RenderOptions, ResponseParser, ToolCall};
use tessera_engine::VisualPrompt;
use tessera_tasks::Error;
use tessera_tasks::api::Chat;

/// Renders messages plus declared tool names and call ids.
struct ToolChat(ResponseParser);

impl Chat for ToolChat {
    fn render_options(&self, m: &[Message], o: &RenderOptions) -> Result<String, Error> {
        let mut out = String::new();
        for t in o.tools {
            if let Some(n) = t["function"]["name"].as_str() {
                out.push_str(&format!("[t:{n}]"));
            }
        }
        for msg in m {
            out.push_str(&format!("<{}>", msg.role));
            if let Some(id) = &msg.tool_call_id {
                out.push_str(&format!("({id})"));
            }
            out.push_str(&shown(msg));
        }
        Ok(out)
    }
    fn response(&self) -> Option<&ResponseParser> {
        Some(&self.0)
    }
}

fn fn_tool(name: &str) -> Value {
    json!({"type":"function","name":name,"parameters":{"type":"object","properties":{}}})
}

fn wait_nested(heard: &Receiver<Input>, inner: &str) -> Value {
    for _ in 0..1000 {
        let env = wait(heard, "response.event");
        if env["event"]["type"] == inner {
            return env;
        }
    }
    panic!("no nested {inner}");
}

fn wait_spoken(heard: &Receiver<Input>, want: &str) {
    let mut text = String::new();
    for _ in 0..1000 {
        let ev = wait(heard, "session.output_transcript.delta");
        if let Some(delta) = ev["delta"].as_str() {
            text.push_str(delta);
            if text.contains(want) {
                return;
            }
        }
    }
    panic!("never spoke `{want}` (heard `{text}`)");
}

#[test]
fn responses_delegation() {
    // Live-slot generator with slots = 1 must not deadlock.
    let vis = VisLog::default();
    let chat = |parser| Arc::new(ToolChat(parser)) as _;
    let (mut m, replies) = caller(chat, true, Some(vis.clone()));
    m.slots = Some(1);
    let sdp = json!({"type":"webrtc","sdp":"v=0"});
    for (field, value, status) in [
        ("model", json!("nope"), 404),
        ("tools", json!([{"type":"web_search"}]), 400),
        ("include_input_audio", json!(true), 400),
        ("tool_choice", json!("required"), 400),
    ] {
        let mut cfg = json!({"model":"m"});
        cfg[field] = value;
        let ask =
            json!({"session":{"delegation":{"type":"responses","responses":cfg}},"transport":sdp});
        let answer = create(&m, &post(PATH, &ask));
        assert_eq!(answer.status, status);
        let param = format!("session.delegation.responses.{field}");
        assert_eq!(body(answer)["error"]["param"], param);
    }

    let config = json!({
        "model": "m",
        "instructions": "Live.",
        "delegation": {
            "type": "responses",
            "responses": {
                "model": "m-llm",
                "instructions": "Back.",
                "tools": [fn_tool("weather"), fn_tool("time")],
                "tool_choice": "auto",
                "parallel_tool_calls": true,
            }
        }
    });
    let (session, mic, heard) = dial(&m, config);
    assert_eq!(session["delegation"]["type"], "responses");
    assert_eq!(session["delegation"]["responses"]["model"], "m-llm");
    assert_eq!(wait(&heard, "session.started")["session"], session);

    // Parallel calls survive interruption and continue after both outputs.
    speak(&mic);
    let (ids, mut live_sink) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    assert!(prompt(ids).contains("[t:delegate]"));
    live_sink(done_step(
        r#"Checking now.<call>{"name":"delegate","arguments":{}}</call>"#,
    ));
    let del = wait(&heard, "session.delegation.created");
    assert_eq!(del["delegation"]["target"], "responses");
    let response = del["delegation"]["response_id"].as_str().unwrap();
    assert!(response.starts_with("resp_"));
    let del_id = del["delegation"]["id"].as_str().unwrap().to_owned();

    let (ids, mut back_sink) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    let seen = prompt(ids);
    assert!(seen.contains("[t:weather][t:time]<system>Back."), "{seen}");
    // Interrupt Live while the backend request is still running.
    speak(&mic);
    let (_, mut intr_sink) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    intr_sink(done_step("Still working on it."));
    let both = r#"<call>{"name":"weather","arguments":{"city":"Tokyo"}}</call><call>{"name":"time","arguments":{"city":"Tokyo"}}</call>"#;
    back_sink(done_step(both));
    let call1 = wait_nested(&heard, "response.output_item.done");
    let call2 = wait_nested(&heard, "response.output_item.done");
    assert_eq!(call1["delegation_id"], del_id);
    assert_eq!(call2["delegation_id"], del_id);
    let call_id = |v: &Value| v["event"]["item"]["call_id"].as_str().unwrap().to_owned();
    let (cid1, cid2) = (call_id(&call1), call_id(&call2));
    assert_eq!(call1["event"]["item"]["name"], "weather");
    assert_eq!(call2["event"]["item"]["name"], "time");
    let done = wait_nested(&heard, "response.completed");
    assert_eq!(done["event"]["response"]["output"], json!([]));

    // Missing output refuses continuation and duplicate output is rejected.
    mic.emit(json!({"type":"response.item.create","item":{"type":"function_call_output","call_id":cid1,"output":"sunny"}}));
    mic.emit(json!({"type":"response.item.create","item":{"type":"function_call_output","call_id":cid1,"output":"dup"}}));
    refused(&heard, "invalid_value");
    mic.emit(json!({"type":"response.create"}));
    refused(&heard, "function_call_outputs_required");

    // Second output lets continuation run with images, in order.
    let image = |b| json!({"type":"input_image","image_url":format!("data:image/png;base64,{b}")});
    let said = json!([image("BAUG"), {"type":"input_text","text":"this"}]);
    let noon = json!([{"type":"input_text","text":"noon"}, image("AQID")]);
    mic.emit(json!({"type":"response.item.create","item":{"type":"message","role":"user","content":said}}));
    mic.emit(json!({"type":"response.item.create","item":{"type":"function_call_output","call_id":cid2,"output":noon}}));
    mic.emit(json!({"type":"response.create"}));
    let (ids, mut cont_sink) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    let seen = prompt(ids);
    assert!(
        seen.contains(&format!("({cid1})sunny<tool>({cid2})noonII<user>IIthis")),
        "{seen}"
    );
    // A later continuation keeps the images and encodes none again.
    cont_sink(done_step(r#"<call>{"name":"time","arguments":{}}</call>"#));
    let cid = call_id(&wait_nested(&heard, "response.output_item.done"));
    wait_nested(&heard, "response.completed");
    mic.emit(json!({"type":"response.item.create","item":{"type":"function_call_output","call_id":cid,"output":"late"}}));
    mic.emit(json!({"type":"response.create"}));
    let (_, mut cont_sink) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    let (encoded, seen) = vis.lock().unwrap().clone();
    let first = |v: &VisualPrompt| (v.embeddings[0], v.embeddings[4]);
    assert_eq!(
        (encoded, first(&seen[0]), first(&seen[1])),
        (2, (1.0, 4.0), (1.0, 4.0))
    );
    cont_sink(done_step("Sunny and noon in Tokyo."));
    let msg = wait_nested(&heard, "response.output_item.done");
    let text = &msg["event"]["item"]["content"][0]["text"];
    assert_eq!(text, "Sunny and noon in Tokyo.");
    wait_spoken(&heard, "Sunny and noon in Tokyo.");
    listen(&heard, true);
    listen(&heard, false);

    // Update replaces tools, keeps omitted settings, refuses immutable fields.
    for bad in [
        json!({"instructions":"X"}),
        json!({"delegation":null}),
        json!({"delegation":{"type":"client"}}),
        json!({"delegation":{"type":"responses","responses":{"include_input_audio":false}}}),
    ] {
        mic.emit(json!({"type":"session.update","session":bad}));
        refused(&heard, "immutable_field_update");
    }
    mic.emit(json!({"type":"session.update","session":{"delegation":{"type":"responses","responses":{"tools":[fn_tool("book")],"parallel_tool_calls":false}}}}));
    let updated = wait(&heard, "session.updated");
    let dr = &updated["session"]["delegation"]["responses"];
    assert_eq!(dr["model"], "m-llm");
    assert_eq!(dr["instructions"], "Back.");
    assert_eq!(dr["tools"][0]["name"], "book");
    assert_eq!(dr["parallel_tool_calls"], false);

    // Next delegation uses replaced tool and suppresses parallel calls.
    speak(&mic);
    let (_, mut live2) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    live2(done_step(
        r#"Booking.<call>{"name":"delegate","arguments":{}}</call>"#,
    ));
    let _ = wait(&heard, "session.delegation.created");
    let (ids, mut back2) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    let seen = prompt(ids);
    assert!(seen.contains("[t:book]"), "{seen}");
    assert!(!seen.contains("[t:weather]"), "{seen}");
    back2(done_step(
        r#"<call>{"name":"book","arguments":{"id":1}}</call><call>{"name":"book","arguments":{"id":2}}</call>"#,
    ));
    let only = wait_nested(&heard, "response.output_item.done");
    let cid3 = call_id(&only);
    let _ = wait_nested(&heard, "response.completed");
    mic.emit(json!({"type":"response.item.create","item":{"type":"function_call_output","call_id":cid3,"output":"ok"}}));
    mic.emit(json!({"type":"response.create"}));
    let (_, mut cont2) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    cont2(done_step("Booked."));
    wait_spoken(&heard, "Booked.");
    // A forced run keeps its call and drops the others.
    mic.emit(json!({"type":"session.update","session":{"delegation":{"type":"responses","responses":{"tools":[fn_tool("weather"),fn_tool("time")],"tool_choice":{"type":"function","name":"weather"},"parallel_tool_calls":true}}}}));
    mic.emit(json!({"type":"response.create"}));
    let (_, mut back3) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    back3(done_step(both));
    wait_nested(&heard, "response.output_item.done");
    let end = wait(&heard, "response.event");
    assert_eq!(end["event"]["type"], "response.completed");

    let hangup = format!("{PATH}/{}/close", session["id"].as_str().unwrap());
    assert_eq!(close(&post(&hangup, &json!({}))).status, 200);
    assert_eq!(wait(&heard, "session.closed")["reason"], "close_requested");
}

#[test]
fn delegated_atem_call() {
    let format = include_str!("../../chat/formats/muse_glimmer.json");
    let atem = ResponseParser::from_config(&format!(r#"{{"response_template":{format}}}"#));
    let (m, replies) = caller(|_| Arc::new(ToolChat(atem.unwrap().unwrap())), false, None);
    let backend = Backend::from_model(&m, m.chat.clone().unwrap(), m.generator.clone().unwrap());
    let raw = json!({"model":"m","tools":[fn_tool("ping")]});
    let config = ResponsesConfig::parse(&raw, |n| n == "m").unwrap();
    let mut del = Delegator::new("s".into(), config);
    let run = del.delegated("d".into(), 0, vec![]).run.unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    crate::responses::spawn(backend, run, tx).unwrap();
    let (_, mut sink) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    // The stop token ends the call, without `<|eot|>`.
    sink(done_step(
        r#" to=ping<|message|><atem:function_calls><atem:invoke name="ping"></atem:invoke></atem:function_calls>"#,
    ));
    let called = |i| matches!(i, Input::BackendEvent { call: Some(_), .. });
    assert!(rx.iter().any(called), "the run ended without a call");
}

#[test]
fn delegator_edge_cases() {
    let raw = json!({
        "model": "m",
        "tools": [fn_tool("lookup")],
        "tool_choice": {"type": "function", "name": "lookup"},
    });
    let cfg = ResponsesConfig::parse(&raw, |m| m == "m").unwrap();
    // Removing a forced tool fails without mutating.
    let drop_tool = json!({"delegation":{"type":"responses","responses":{"tools":[]}}});
    assert_eq!(
        parse_update(&drop_tool, Some(&cfg), |m| m == "m")
            .unwrap_err()
            .code,
        "invalid_value"
    );

    // Early continuation queued before completion runs once done arrives.
    let mut del = Delegator::new("s1".into(), cfg);
    del.item_create(&json!({"type":"message","role":"user","content":[{"type":"input_text","text":"table at 8"}]}), false).unwrap();
    let started = del.delegated("d1".into(), 10, vec![Message::text("user", "hi")]);
    let run1 = started.run.unwrap();
    assert_eq!(run1.context.messages[1].content, Some("table at 8".into()));
    let tc = ToolCall {
        id: Some("c1".into()),
        kind: "function".into(),
        function: FunctionCall {
            name: "lookup".into(),
            arguments: json!({}),
        },
    };
    assert!(
        del.backend_event(
            run1.run_id,
            json!({"type":"response.output_item.done"}),
            Some(tc.clone())
        )
        .is_some()
    );
    let image = json!({"type":"message","role":"user","content":[{"type":"input_image","image_url":"AQID"}]});
    assert!(del.item_create(&image, false).is_err());
    del.item_create(&image, true).unwrap();
    let output = json!({"type":"function_call_output","call_id":"c1","output":"42"});
    del.item_create(&output, true).unwrap();
    assert!(del.response_create(Some("ev1".into())).unwrap().is_none());
    let finish = |del: &mut Delegator, run: &RunSpec, text: &str, calls| {
        let (text, reasoning) = (text.into(), String::new());
        let outcome = Outcome::Finished {
            text,
            reasoning,
            calls,
        };
        del.backend_done(run.run_id, json!({"type":"response.completed"}), outcome)
    };
    let run2 = finish(&mut del, &run1, "", vec![tc]).run.unwrap();
    assert_eq!(run2.previous_response_id, Some(run1.response_id));
    let answers = |m: &Message| m.tool_call_id.as_deref() == Some("c1");
    assert!(run2.context.messages.iter().any(answers));
    assert_eq!(run2.context.fresh.len(), 1);

    // Input sent mid-run starts a run that keeps earlier turns.
    del.item_create(&json!({"type":"message","role":"user","content":[{"type":"input_text","text":"order A1"}]}), false).unwrap();
    assert!(del.response_create(None).unwrap().is_none());
    let run3 = finish(&mut del, &run2, "done", Vec::new()).run.unwrap();
    assert_eq!(run3.previous_response_id, Some(run2.response_id));
    let order = |m: &Message| m.content.as_deref() == Some("order A1");
    assert!(run3.context.messages.iter().any(order));
    assert!(run3.context.messages.iter().any(answers));
}
