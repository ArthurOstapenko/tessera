use crate::delegate::{Delegator, Outcome, ResponsesConfig, parse_update};
use crate::live::{Input, LiveWire, close, create};
use crate::live_test::{PATH, body, dial, listen, post, wait};
use crate::playout::RATE;
use crate::realtime_test::{Answers, Mock, done_step, model, prompt};
use crate::wire::Wire;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;
use tessera_chat::{FunctionCall, Message, RenderOptions, ResponseParser, ToolCall};
use tessera_http::base64;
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
            if let Some(c) = &msg.content {
                out.push_str(c);
            }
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

fn speak(mic: &LiveWire) {
    let tone = |i: usize| (((i as f32 * 0.13).sin() * 12000.0) as i16).to_le_bytes();
    let tone: Vec<u8> = (0..RATE as usize / 2).flat_map(tone).collect();
    let talk = json!({"type":"response.output_audio.delta","item_id":"i","delta":base64(&tone)});
    mic.send(talk).unwrap();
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
    let stub = Arc::new(Mock(false));
    let mut m = model(stub.clone());
    let (tx, replies) = channel();
    let cfg = r#"{"response_template":{"fields":{"tool_calls":{"open":"<call>","close":"</call>","content":"json"}}}}"#;
    let parser = ResponseParser::from_config(cfg).unwrap().unwrap();
    m.chat = Some(Arc::new(ToolChat(parser)));
    // Live-slot generator with slots = 1 must not deadlock.
    m.generator = Some(Arc::new(Answers(tx, true)));
    m.slots = Some(1);
    m.speech = Some(Arc::new(crate::voice_test::Engine::default()));
    m.stream_asr = Some(stub);
    let sdp = json!({"type":"webrtc","sdp":"v=0"});
    for (resp_cfg, status, param) in [
        (
            json!({"model":"nope"}),
            404,
            "session.delegation.responses.model",
        ),
        (
            json!({"model":"m","tools":[{"type":"web_search"}]}),
            400,
            "session.delegation.responses.tools",
        ),
        (
            json!({"model":"m","tools":[{"type":"mcp","server_label":"s"}]}),
            400,
            "session.delegation.responses.tools",
        ),
        (
            json!({"model":"m","include_input_audio":true}),
            400,
            "session.delegation.responses.include_input_audio",
        ),
        (
            json!({"model":"m","tool_choice":"required"}),
            400,
            "session.delegation.responses.tool_choice",
        ),
    ] {
        let ask = json!({"session":{"delegation":{"type":"responses","responses":resp_cfg}},"transport":sdp});
        let refused = create(&m, &post(PATH, &ask));
        assert_eq!(refused.status, status);
        assert_eq!(body(refused)["error"]["param"], param);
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
    assert!(
        del["delegation"]["response_id"]
            .as_str()
            .unwrap()
            .starts_with("resp_")
    );
    let del_id = del["delegation"]["id"].as_str().unwrap().to_owned();

    let (ids, mut back_sink) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    let seen = prompt(ids);
    assert!(seen.contains("[t:weather][t:time]<system>Back."), "{seen}");
    // Interrupt Live while the backend request is still running.
    speak(&mic);
    let (_, mut intr_sink) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    intr_sink(done_step("Still working on it."));
    back_sink(done_step(
        r#"<call>{"name":"weather","arguments":{"city":"Tokyo"}}</call><call>{"name":"time","arguments":{"city":"Tokyo"}}</call>"#,
    ));
    let call1 = wait_nested(&heard, "response.output_item.done");
    let call2 = wait_nested(&heard, "response.output_item.done");
    assert_eq!(call1["delegation_id"], del_id);
    assert_eq!(call2["delegation_id"], del_id);
    let cid1 = call1["event"]["item"]["call_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let cid2 = call2["event"]["item"]["call_id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(call1["event"]["item"]["name"], "weather");
    assert_eq!(call2["event"]["item"]["name"], "time");
    let done = wait_nested(&heard, "response.completed");
    assert_eq!(done["event"]["response"]["output"], json!([]));

    // Missing output refuses continuation and duplicate output is rejected.
    mic.emit(json!({"type":"response.item.create","item":{"type":"function_call_output","call_id":cid1,"output":"sunny"}}));
    mic.emit(json!({"type":"response.item.create","item":{"type":"function_call_output","call_id":cid1,"output":"dup"}}));
    assert_eq!(wait(&heard, "error")["error"]["code"], "invalid_value");
    mic.emit(json!({"type":"response.create"}));
    assert_eq!(
        wait(&heard, "error")["error"]["code"],
        "function_call_outputs_required"
    );

    // Second output lets continuation run and speak the answer.
    mic.emit(json!({"type":"response.item.create","item":{"type":"function_call_output","call_id":cid2,"output":"noon"}}));
    mic.emit(json!({"type":"response.create"}));
    let (ids, mut cont_sink) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    let seen = prompt(ids);
    assert!(
        seen.contains(&format!("({cid1})sunny")) && seen.contains(&format!("({cid2})noon")),
        "{seen}"
    );
    cont_sink(done_step("Sunny and noon in Tokyo."));
    let msg = wait_nested(&heard, "response.output_item.done");
    assert_eq!(
        msg["event"]["item"]["content"][0]["text"],
        "Sunny and noon in Tokyo."
    );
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
        assert_eq!(
            wait(&heard, "error")["error"]["code"],
            "immutable_field_update"
        );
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
    assert!(
        seen.contains("[t:book]") && !seen.contains("[t:weather]"),
        "{seen}"
    );
    back2(done_step(
        r#"<call>{"name":"book","arguments":{"id":1}}</call><call>{"name":"book","arguments":{"id":2}}</call>"#,
    ));
    let only = wait_nested(&heard, "response.output_item.done");
    let cid3 = only["event"]["item"]["call_id"]
        .as_str()
        .unwrap()
        .to_owned();
    let _ = wait_nested(&heard, "response.completed");
    mic.emit(json!({"type":"response.item.create","item":{"type":"function_call_output","call_id":cid3,"output":"ok"}}));
    mic.emit(json!({"type":"response.create"}));
    let (_, mut cont2) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    cont2(done_step("Booked."));
    wait_spoken(&heard, "Booked.");

    let hangup = format!("{PATH}/{}/close", session["id"].as_str().unwrap());
    assert_eq!(close(&post(&hangup, &json!({}))).status, 200);
    assert_eq!(wait(&heard, "session.closed")["reason"], "close_requested");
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
    let started = del.delegated("d1".into(), 10, vec![Message::text("user", "hi")]);
    let run1 = started.run.unwrap();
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
    del.item_create(&json!({"type":"function_call_output","call_id":"c1","output":"42"}))
        .unwrap();
    assert!(del.response_create(Some("ev1".into())).unwrap().is_none());
    let done = del.backend_done(
        run1.run_id,
        json!({"type":"response.completed"}),
        Outcome::Finished {
            text: String::new(),
            reasoning: String::new(),
            calls: vec![tc],
        },
    );
    let run2 = done.run.expect("queued continuation should start");
    assert_eq!(
        run2.previous_response_id.as_deref(),
        Some(run1.response_id.as_str())
    );
    assert!(
        run2.messages
            .iter()
            .any(|m| m.role == "tool" && m.tool_call_id.as_deref() == Some("c1"))
    );

    // Standalone message item plus response.create starts without delegation_id.
    let _ = del.backend_done(
        run2.run_id,
        json!({"type":"response.completed"}),
        Outcome::Finished {
            text: "done".into(),
            reasoning: String::new(),
            calls: Vec::new(),
        },
    );
    del.item_create(&json!({"type":"message","role":"user","content":[{"type":"input_text","text":"order A1"}]})).unwrap();
    let run3 = del.response_create(None).unwrap().unwrap();
    assert!(
        run3.messages
            .iter()
            .any(|m| m.content.as_deref() == Some("order A1"))
    );
}
