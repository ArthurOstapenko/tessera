use crate::live::{Input, LiveWire, close, create};
use crate::peer::Peer;
use crate::playout::{FRAME, Playout, RATE};
use crate::prefill_test::VisLog;
use crate::realtime_test::{Answers, Mock, Prompted, done_step, model, prompt};
use crate::wire::Wire;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;
use str0m::change::SdpAnswer;
use str0m::media::{Direction, MediaKind};
use tessera_chat::{Message, RenderOptions, ResponseParser};
use tessera_http::{Body, Request, Response, base64};
use tessera_tasks::Error;
use tessera_tasks::api::{Chat, Model};

pub(crate) const PATH: &str = "/v1/live/sessions";

/// Renders like [`Mock`], and reads function calls.
struct Caller(ResponseParser);

impl Chat for Caller {
    fn render_options(&self, m: &[Message], o: &RenderOptions) -> Result<String, Error> {
        Mock(false).render_options(m, o)
    }
    fn response(&self) -> Option<&ResponseParser> {
        Some(&self.0)
    }
}

pub(crate) fn post(path: &str, body: &Value) -> Request {
    Request {
        method: "POST".into(),
        path: path.into(),
        body: body.to_string().into_bytes(),
        ..Request::default()
    }
}

pub(crate) fn body(response: Response) -> Value {
    let Body::Full { bytes, .. } = response.body else {
        panic!("expected a full body");
    };
    serde_json::from_slice(&bytes).unwrap()
}

/// Calls the server from a peer acting as the browser.
pub(crate) fn dial(model: &Model, session: Value) -> (Value, Arc<LiveWire>, Receiver<Input>) {
    let mut peer = Peer::open("a=candidate:1 1 udp 1 127.0.0.1 9 typ host").unwrap();
    let mut api = peer.rtc.sdp_api();
    let audio = api.add_media(MediaKind::Audio, Direction::SendRecv, None, None, None);
    api.add_channel("oai-events".into());
    let (offer, pending) = api.apply().unwrap();
    let sdp = offer.to_sdp_string();
    let ask = json!({"session":session,"transport":{"type":"webrtc","sdp":sdp}});
    let response = create(model, &post(PATH, &ask));
    assert_eq!(response.status, 201);
    let made = body(response);
    let answer = made["transport"]["sdp"].as_str().unwrap();
    let answer = SdpAnswer::from_sdp_string(answer).unwrap();
    peer.rtc.sdp_api().accept_answer(pending, answer).unwrap();
    peer.audio = Some(audio);
    let (inbox, heard) = channel();
    let mic = Arc::new(LiveWire::new(String::new(), 0, inbox.clone()));
    let wire = mic.clone();
    std::thread::spawn(move || peer.run(&wire, &inbox));
    (made["session"].clone(), mic, heard)
}

fn next(heard: &Receiver<Input>) -> Input {
    heard.recv_timeout(Duration::from_secs(20)).unwrap()
}

/// Fails after 20 s of audio without the event.
pub(crate) fn wait(heard: &Receiver<Input>, kind: &str) -> Value {
    for _ in 0..1000 {
        if let Input::Event(text) = next(heard) {
            let event: Value = serde_json::from_str(&text).unwrap();
            if event["type"] == kind {
                return event;
            }
        }
    }
    panic!("no {kind}");
}

/// Waits until the speaker is loud, or is quiet.
pub(crate) fn listen(heard: &Receiver<Input>, loud: bool) {
    for _ in 0..1000 {
        if let Input::Pcm(pcm) = next(heard)
            && pcm.iter().any(|s| s.abs() > 0.01) == loud
        {
            return;
        }
    }
    panic!("speaker never turned loud: {loud}");
}

/// Fails unless the next error has `code`.
pub(crate) fn refused(heard: &Receiver<Input>, code: &str) {
    assert_eq!(wait(heard, "error")["error"]["code"], code);
}

pub(crate) fn speak(mic: &LiveWire) {
    let tone = |i: usize| (((i as f32 * 0.13).sin() * 12000.0) as i16).to_le_bytes();
    let tone: Vec<u8> = (0..RATE as usize / 2).flat_map(tone).collect();
    let talk = json!({"type":"response.output_audio.delta","item_id":"i","delta":base64(&tone)});
    mic.send(talk).unwrap();
}

/// A speaking model that calls functions, and its prompts.
pub(crate) fn caller(
    chat: impl FnOnce(ResponseParser) -> Arc<dyn Chat>,
    live: bool,
    vis: Option<VisLog>,
) -> (Model, Receiver<Prompted>) {
    let (stub, (tx, replies)) = (Arc::new(Mock(false)), channel());
    let cfg = r#"{"response_template":{"fields":{"tool_calls":{"open":"<call>","close":"</call>","content":"json"}}}}"#;
    let parser = ResponseParser::from_config(cfg).unwrap().unwrap();
    let mut m = model(stub.clone());
    m.chat = Some(chat(parser));
    m.generator = Some(Arc::new(Answers(tx, live, vis)));
    m.speech = Some(Arc::new(crate::voice_test::Engine::default()));
    m.stream_asr = Some(stub);
    (m, replies)
}

#[test]
fn live_call() {
    let bare = model(Arc::new(Mock(false)));
    assert_eq!(create(&bare, &post(PATH, &json!({}))).status, 404);
    let (m, replies) = caller(|parser| Arc::new(Caller(parser)), false, None);
    let sdp = json!({"type":"webrtc","sdp":"v=0"});
    let other = json!({"session":{"model":"other"},"transport":sdp});
    assert_eq!(create(&m, &post(PATH, &other)).status, 404);
    let image = json!([{"type":"input_image","image_url":"AQID"}]);
    let image = json!({"input":[{"type":"message","role":"user","content":image}]});
    for (session, transport, param) in [
        (image, &sdp, "session.input"),
        (json!({}), &json!({"type":"sip"}), "transport.type"),
        (json!({}), &sdp, "transport.sdp"),
        (json!({"input":[{}]}), &sdp, "session.input"),
        (json!({"delegation":{}}), &sdp, "session.delegation"),
    ] {
        let ask = json!({"session":session,"transport":transport});
        let answer = create(&m, &post(PATH, &ask));
        assert_eq!(answer.status, 400);
        assert_eq!(body(answer)["error"]["param"], param);
    }
    let said = |role: &str, text: &str| json!({"type":"message","role":role,"content":[{"type":"input_text","text":text}]});
    let input = [said("developer", "B"), said("user", "C")];
    let config = json!({"model":"m","instructions":"A","delegation":{"type":"client"},
        "audio":{"output":{"voice":"cedar"}},"input":input});
    let (session, mic, heard) = dial(&m, config);
    assert_eq!(session["audio"]["output"]["voice"], "default");
    assert_eq!(wait(&heard, "session.started")["session"], session);
    let guess = |n| close(&post(&format!("{PATH}/sess_{n:06}/close"), &json!({}))).status;
    assert_eq!((1..9).map(guess).min(), Some(404));
    // The client's text is spoken without the model.
    mic.emit(json!({"type":"session.commentary.append","content":"Hello there."}));
    let ack = wait(&heard, "session.commentary.appended");
    assert_eq!(ack["client_event_id"], "event_1");
    let spoken = wait(&heard, "session.output_transcript.delta");
    assert_eq!(spoken["delta"], " Hello there.");
    listen(&heard, true);
    listen(&heard, false);
    // The model hands a spoken request to the client.
    speak(&mic);
    let words = wait(&heard, "session.input_transcript.delta");
    assert!(words["end_ms"].as_u64() > words["start_ms"].as_u64());
    let (ids, mut sink) = replies.recv_timeout(Duration::from_secs(20)).unwrap();
    let seen = prompt(ids);
    assert!(seen.starts_with("A\n\nBCHello there.auto:w1 "), "{seen}");
    let call = r#"On it.<call>{"name":"delegate","arguments":{}}</call>"#;
    sink(done_step(call));
    let handed = wait(&heard, "session.delegation.created");
    assert_eq!(handed["delegation"]["target"], "client");
    let spoken = wait(&heard, "session.output_transcript.delta");
    assert_eq!(spoken["delta"], " On it.");
    mic.emit(json!({"type":"session.input_audio.mute"}));
    let muted = wait(&heard, "session.input_audio.muted");
    assert_eq!(muted["client_event_id"], "event_2");
    mic.emit(json!({"type":"nope"}));
    let error = wait(&heard, "error");
    assert_eq!(error["error"]["client_event_id"], "event_3");
    mic.emit(json!({"type":"session.update","session":{}}));
    refused(&heard, "immutable_field_update");
    for kind in ["response.item.create", "response.create"] {
        mic.emit(json!({"type":kind,"item":{}}));
        refused(&heard, "unsupported_event");
    }
    let hangup = format!("{PATH}/{}/close", session["id"].as_str().unwrap());
    assert_eq!(close(&post(&hangup, &json!({}))).status, 200);
    let closed = wait(&heard, "session.closed");
    assert_eq!(closed["reason"], "close_requested");
    assert_eq!(close(&post(&hangup, &json!({}))).status, 404);
}

#[test]
fn cut_reports_played() {
    let (mut out, mut pcm) = (Playout::default(), [0; FRAME]);
    let cut = |o: &mut Playout| Vec::from_iter(o.cut().into_iter().map(|r| (r.item, r.end)));
    out.reply("a");
    out.text("a", "one");
    assert!(out.frame(&mut pcm).is_empty());
    out.audio("a", "item_a", vec![7; RATE as usize / 10]);
    out.text("a", "two");
    let captions = out.frame(&mut pcm);
    assert_eq!((captions[0].text.as_str(), captions[0].ms), ("one", 100));
    assert_eq!(pcm, [7; FRAME]);
    out.reply("b");
    assert_eq!(cut(&mut out), [("item_a".into(), 20), ("item_b".into(), 0)]);
    out.audio("b", "item_b", vec![9; FRAME]);
    out.reply("c");
    out.audio("c", "item_c", vec![5; FRAME - 10]);
    out.frame(&mut pcm);
    assert_eq!(cut(&mut out), [("item_c".into(), 20)]);
}
