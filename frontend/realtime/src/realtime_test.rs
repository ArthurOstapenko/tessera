use crate::audio::{AudioFormat, AudioIn};
use crate::session::{RealtimeSession, ResponseHook};
use crate::vad::{EnergyVad, ServerVad, TurnManager, VadAction};
use crate::{protocol::SessionIntent, route};
use serde_json::Value;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use tessera_http::{Body, Limits, Request, Response, base64, run};
use tessera_tasks::{Error, api::*};
use tessera_testkit::{tcp_bind, tcp_connect};
use tessera_ws::{WebSocket, WsSender, accept};

struct Mock;
impl Tokens for Mock {
    fn encode(&self, _: &str) -> Result<Vec<u32>, Error> {
        Ok(Vec::new())
    }
    fn decode(&self, _: &[u32]) -> String {
        String::new()
    }
}
struct Spy(Arc<Mutex<Vec<String>>>);
impl ResponseHook for Spy {
    fn on_transcript(&mut self, _: &str, t: &str, _: &WsSender) {
        self.0.lock().unwrap().push(t.into());
    }
}
struct StubVad(Arc<Mutex<usize>>);
impl VadDetector for StubVad {
    fn frame_samples(&self) -> usize {
        512
    }
    fn step(&mut self, pcm: &[f32]) -> Result<f32, Error> {
        Ok(if pcm[0] > 0.1 { 0.9 } else { 0.05 })
    }
    fn reset(&mut self) {
        *self.0.lock().unwrap() += 1;
    }
}
fn delta(text: String, is_final: bool) -> TranscriptDelta {
    TranscriptDelta { text, is_final }
}
struct MockStream(String, usize, usize);
impl AsrStream for MockStream {
    fn push_pcm_16k(&mut self, pcm: &[f32]) -> Result<Vec<TranscriptDelta>, Error> {
        self.2 += pcm.len();
        let mut out = Vec::new();
        while self.2 >= 1600 {
            self.2 -= 1600;
            self.1 += 1;
            out.push(delta(format!("{}:w{} ", self.0, self.1), false));
        }
        Ok(out)
    }
    fn flush(&mut self) -> Result<TranscriptDelta, Error> {
        let text = if self.2 > 0 { "tail" } else { "" }.into();
        self.2 = 0;
        Ok(delta(text, true))
    }
    fn reset(&mut self) -> Result<(), Error> {
        (self.1, self.2) = (0, 0);
        Ok(())
    }
}
impl StreamAsr for Mock {
    fn info(&self) -> StreamAsrInfo {
        StreamAsrInfo {
            model: "mock_asr",
            sample_rate: 16_000,
            frame_ms: 80,
            default_lookahead: 3,
            supported_lookaheads: vec![0, 3, 6, 13],
        }
    }
    fn open_stream(&self, cfg: &StreamAsrConfig) -> Result<Box<dyn AsrStream>, Error> {
        let lang = cfg.language.clone().unwrap_or_else(|| "auto".into());
        if lang == "xx" {
            return Err(Box::new(Refused("bad language".into(), "language")));
        }
        if !cfg.lookahead.is_none_or(|la| matches!(la, 0 | 3 | 6 | 13)) {
            return Err(Box::new(Refused("bad lookahead".into(), "lookahead")));
        }
        Ok(Box::new(MockStream(lang, 0, 0)))
    }
}
fn read_json(s: &mut TcpStream) -> Value {
    let mut h = [0u8; 2];
    s.read_exact(&mut h).unwrap();
    let len = match h[1] & 0x7F {
        126 => {
            let mut b = [0u8; 2];
            s.read_exact(&mut b).unwrap();
            u16::from_be_bytes(b) as usize
        }
        n => n as usize,
    };
    let mut buf = vec![0u8; len];
    s.read_exact(&mut buf).unwrap();
    serde_json::from_slice(&buf).unwrap()
}
fn send_frame(s: &mut TcpStream, op: u8, body: &[u8]) {
    let mut h = vec![0x80 | op];
    let n = body.len();
    if n < 126 {
        h.push(0x80 | n as u8);
    } else {
        h.extend_from_slice(&[0xFE, (n >> 8) as u8, n as u8]);
    }
    h.extend_from_slice(&[1, 2, 3, 4]);
    h.extend(
        body.iter()
            .enumerate()
            .map(|(i, b)| b ^ ((i & 3) as u8 + 1)),
    );
    s.write_all(&h).unwrap();
}
fn ask(s: &mut TcpStream, raw: &str) -> Value {
    send_frame(s, 0x1, raw.as_bytes());
    read_json(s)
}
fn append(s: &mut TcpStream, raw: &[u8]) {
    let a = base64(raw);
    let m = format!(r#"{{"type":"input_audio_buffer.append","audio":"{a}"}}"#);
    send_frame(s, 0x1, m.as_bytes());
}
#[test]
fn realtime_pipeline() {
    let sample = |i| (((i as f32 * 0.2).sin() * 12000.0) as i16).to_le_bytes();
    let sine = |n: usize| -> Vec<u8> { (0..n).flat_map(sample).collect() };
    let mut a = AudioIn::new(AudioFormat::default());
    let tone = sine(2400);
    let p1 = a.decode_b64(&base64(&tone[..2400])).unwrap();
    let p2 = a.decode_b64(&base64(&tone[2400..])).unwrap();
    let p3 = a.flush();
    assert!(
        (p1.len() + p2.len() + p3.len()).abs_diff(1600) <= 2 && a.decode_bytes(&[0u8; 3]).is_err()
    );
    for (fmt, byte) in [(AudioFormat::G711Ulaw, 0xFF), (AudioFormat::G711Alaw, 0xD5)] {
        a.set_format(fmt);
        let pcm = a.decode_bytes(&[byte; 800]).unwrap();
        assert!(pcm.iter().all(|v| v.abs() < 0.01));
    }
    let mut vad = ServerVad::default();
    (vad.prefix_padding_ms, vad.silence_duration_ms) = (40, 60);
    let mut tm = TurnManager::new(Some(vad.validate().unwrap()), Box::new(EnergyVad));
    assert!(tm.push(&vec![0.0; 640]).unwrap().is_empty());
    let loud: Vec<f32> = (0..640).map(|i| 0.3 * (i as f32 * 0.2).sin()).collect();
    let mut acts = tm.push(&loud).unwrap();
    acts.extend(tm.push(&vec![0.0; 960]).unwrap());
    assert!(matches!(acts[0], VadAction::SpeechStarted { .. }));
    let stopped = |x: &VadAction| matches!(x, VadAction::SpeechStopped { .. });
    assert!(acts.iter().any(stopped));
    let resets = Arc::new(Mutex::new(0usize));
    let mut ntm = TurnManager::new(Some(vad), Box::new(StubVad(resets.clone())));
    assert!(ntm.push(&vec![0.0; 512]).unwrap().is_empty());
    let mut nacts = ntm.push(&vec![0.5; 512]).unwrap();
    nacts.extend(ntm.push(&vec![0.0; 1024]).unwrap());
    assert!(matches!(nacts[0], VadAction::SpeechStarted { .. }) && nacts.iter().any(stopped));
    assert_eq!(*resets.lock().unwrap(), 1);
    let c = StreamAsrConfig::default();
    let got = Mock.transcribe(&vec![0.0; 1700], &c).unwrap();
    assert_eq!(got, "auto:w1 tail");
    let stub = Arc::new(Mock);
    let mut m = Model {
        info: Info {
            name: "m".into(),
            context: 1024,
        },
        tokens: stub.clone(),
        chat: None,
        default_effort: None,
        default_thinking_budget: None,
        default_sampling: Default::default(),
        generator: None,
        embed: None,
        image: None,
        score: None,
        diarize: None,
        speech: None,
        stream_asr: None,
        strict: false,
        asks: None,
        tune: None,
    };
    let req = Request {
        method: "GET".into(),
        path: "/v1/realtime".into(),
        query: String::new(),
        headers: vec![],
        body: vec![],
    };
    assert_eq!(route(&m, &req).status, 404);
    m.stream_asr = Some(stub.clone());
    assert_eq!(route(&m, &req).status, 426);
    let seen: Arc<Mutex<Vec<String>>> = Arc::default();
    let spy = seen.clone();
    let listener = tcp_bind().unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        run(listener, Limits::default(), move |r| {
            let headers = accept(r, &["realtime"]).unwrap();
            let i = SessionIntent::Transcription;
            let o = RealtimeSession::open(stub.clone(), "m".into(), i, Default::default());
            let sess = o.unwrap().with_hook(Box::new(Spy(spy.clone())));
            let run = Box::new(|st, buf| sess.serve(WebSocket::server(st, buf, 1 << 20).unwrap()));
            Response {
                status: 101,
                body: Body::Upgrade { headers, run },
            }
        })
    });
    let mut s = tcp_connect(addr).unwrap();
    s.write_all(b"GET /v1/realtime?intent=transcription HTTP/1.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Protocol: realtime\r\n\r\n").unwrap();
    let (mut head, mut b) = (Vec::new(), [0u8; 1]);
    while !head.ends_with(b"\r\n\r\n") {
        s.read_exact(&mut b).unwrap();
        head.push(b[0]);
    }
    assert!(head.starts_with(b"HTTP/1.1 101 "));
    assert_eq!(read_json(&mut s)["type"], "transcription_session.created");
    let u1 = r#"{"type":"transcription_session.update","session":{"input_audio_format":"g711_ulaw","input_audio_transcription":{"language":"en","lookahead":3},"turn_detection":null}}"#;
    assert_eq!(ask(&mut s, u1)["type"], "transcription_session.updated");
    let bad = r#"{"type":"session.update","event_id":"e1","session":{"input_audio_transcription":{"language":"xx"}}}"#;
    assert_eq!(ask(&mut s, bad)["error"]["event_id"], "e1");
    append(&mut s, &[0xFF; 1000]);
    assert_eq!(read_json(&mut s)["delta"], "en:w1 ");
    let c = ask(&mut s, r#"{"type":"input_audio_buffer.commit"}"#);
    assert_eq!(c["delta"], "tail");
    assert_eq!(read_json(&mut s)["type"], "input_audio_buffer.committed");
    assert_eq!(read_json(&mut s)["transcript"], "en:w1 tail");
    let clr = ask(&mut s, r#"{"type":"input_audio_buffer.clear"}"#);
    assert_eq!(clr["type"], "input_audio_buffer.cleared");
    let u2 = r#"{"type":"session.update","session":{"audio":{"input":{"format":{"type":"audio/pcm","rate":16000},"turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":20,"silence_duration_ms":40}}}}}"#;
    assert_eq!(ask(&mut s, u2)["type"], "transcription_session.updated");
    let mut pcm = sine(1920);
    pcm.extend(vec![0u8; 1920]);
    append(&mut s, &pcm);
    let mut evs = String::new();
    (0..6).for_each(|_| evs += read_json(&mut s)["type"].as_str().unwrap());
    assert!(evs.contains("speech_started") && evs.contains("speech_stopped"));
    assert!(evs.contains(".completed"));
    send_frame(&mut s, 0x8, &1000u16.to_be_bytes());
    let _ = s.read_to_end(&mut Vec::new());
    assert_eq!(seen.lock().unwrap().len(), 2);
}
