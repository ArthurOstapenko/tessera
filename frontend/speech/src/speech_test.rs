use crate::http::route_with;
use crate::prompt::{
    Drama3History, HistoryTurn, PromptSegment, ReferenceItem, STRUCTURAL_TOKENS, build_rows_with,
    build_segments, split_text, validate_text,
};
use crate::sched::{Codec, Runner, Scheduler, max_stride, parse_strides};
use crate::voices::validate_name;
use crate::wav::{decode_wav, encode_wav};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use tessera_http::{Body, Request, base64};
use tessera_tasks::Error;
use tessera_tasks::api::*;

const CB: usize = 10;
const SEM0: i32 = 248_099;

struct ByteTokens;
impl Tokens for ByteTokens {
    fn encode(&self, s: &str) -> Result<Vec<u32>, Error> {
        Ok(s.bytes().map(u32::from).collect())
    }
    fn decode(&self, ids: &[u32]) -> String {
        ids.iter().map(|&b| b as u8 as char).collect()
    }
}

struct MockSpeech(Option<(u16, &'static str)>);
impl Speech for MockSpeech {
    fn info(&self) -> SpeechInfo {
        SpeechInfo {
            sample_rate: 44_100,
            codebooks: CB,
            frame_samples: 2048,
            eos_token: 248_046,
            semantic_start: SEM0 as u32,
            max_prompt_rows: 8192,
            model: "drama-3",
        }
    }
    fn synthesize(
        &self,
        _: Vec<i32>,
        _: usize,
        p: SpeechParams,
        mut s: SpeechSink,
    ) -> Result<(), Error> {
        if let Some((status, msg)) = self.0 {
            let _ = s(SpeechStep::Error {
                status,
                message: msg.into(),
            });
            return Ok(());
        }
        let codes = if p.emit_codes { vec![7; CB] } else { vec![] };
        let chunk = SpeechChunk {
            frames: 1,
            pcm: vec![1, 0, 2, 0, 3, 0, 4, 0],
            codes,
        };
        if s(SpeechStep::Chunk(chunk)) {
            let _ = s(SpeechStep::Done {
                finish: Finish::Stop,
                frames: 1,
            });
        }
        Ok(())
    }
    fn encode_audio(&self, pcm: &[f32]) -> Result<Vec<i32>, Error> {
        assert!(!pcm.is_empty());
        Ok((0..CB as i32).collect())
    }
}

fn mock_model(speech: Option<Arc<dyn Speech>>) -> Model {
    Model {
        info: Info {
            name: "drama-3".into(),
            context: 4096,
        },
        tokens: Arc::new(ByteTokens),
        chat: None,
        default_effort: None,
        default_thinking_budget: None,
        default_sampling: Default::default(),
        generator: None,
        embed: None,
        image: None,
        score: None,
        diarize: None,
        speech,
        stream_asr: None,
        strict: false,
        asks: None,
        tune: None,
    }
}

fn call(model: &Model, dir: &Path, m: &str, p: &str, body: &str) -> (u16, Vec<u8>) {
    let req = Request {
        method: m.into(),
        path: p.into(),
        query: String::new(),
        headers: Vec::new(),
        body: body.as_bytes().to_vec(),
    };
    let resp = route_with(model, &req, dir);
    let bytes = match resp.body {
        Body::Full { bytes, .. } => bytes,
        Body::Stream { chunks, .. } => chunks.into_iter().flatten().collect(),
        Body::Events(_) | Body::Upgrade { .. } => Vec::new(),
    };
    (resp.status, bytes)
}

fn flat(v: &Value) -> Vec<i32> {
    let mut out = Vec::new();
    for row in v.as_array().unwrap() {
        for x in row.as_array().unwrap() {
            out.push(x.as_i64().unwrap() as i32);
        }
    }
    out
}

#[test]
fn golden_cases() {
    let raw = include_str!("../tests/cases/drama3_golden.json");
    let cases: Vec<Value> = serde_json::from_str(raw).unwrap();
    assert_eq!(cases.len(), 50);
    let tok = tessera_frontend_settings::check_dir()
        .and_then(|d| {
            tessera_tokenize::hf::Hf::open_dir(&d.join("drama-3"))
                .or_else(|_| tessera_tokenize::hf::Hf::open_dir(&d))
                .ok()
        })
        .filter(|t| t.id("<|semantic:0|>").is_some());
    for c in &cases {
        let name = c["name"].as_str().unwrap();
        let text = c["text"].as_str().unwrap();
        let pt = c["prompt_text"].as_str().unwrap();
        let mb = c["max_bytes"].as_u64().unwrap() as usize;
        let ms = c["max_speakers"].as_u64().unwrap() as usize;
        let exp_c: Vec<&str> = c["expected_chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(split_text(text, mb, ms), exp_c, "{name}");
        let mut refs = Vec::new();
        for r in c["refs"].as_array().unwrap() {
            refs.push(ReferenceItem {
                text: r["text"].as_str().unwrap().into(),
                codes: flat(&r["codes"]),
            });
        }
        let mut hist = Vec::new();
        for h in c["history"].as_array().unwrap() {
            hist.push(HistoryTurn {
                text: h["text"].as_str().unwrap().into(),
                codes: flat(&h["codes"]),
            });
        }
        let segs = build_segments(pt, &refs, &hist, CB).unwrap();
        let exp_segs = c["expected_segments"].as_array().unwrap();
        assert_eq!(segs.len(), exp_segs.len(), "{name}");
        let mut map = HashMap::new();
        for (seg, exp) in segs.iter().zip(exp_segs) {
            match seg {
                PromptSegment::Text(s) => {
                    assert_eq!(s, exp["text"].as_str().unwrap(), "{name}");
                    let mut ids = Vec::new();
                    for x in exp["ids"].as_array().unwrap() {
                        ids.push(x.as_u64().unwrap() as u32);
                    }
                    map.insert(s.clone(), ids);
                }
                PromptSegment::Audio(a) => assert_eq!(a, &flat(&exp["audio"])),
            }
        }
        let exp = flat(&c["expected_rows"]);
        let f = |s: &str| Ok(map[s].clone());
        let (rows, n) = build_rows_with(pt, &refs, &hist, CB, SEM0, 8192, f).unwrap();
        assert!(n * (CB + 1) == exp.len() && rows == exp, "{name}");
        if let Some(t) = &tok {
            let enc = |s: &str| t.encode(s).map_err(|e| e.to_string());
            let (real, _) = build_rows_with(pt, &refs, &hist, CB, SEM0, 8192, enc).unwrap();
            assert_eq!(real, exp, "real tok {name}");
        }
    }
    if let Some(t) = &tok {
        let want = [248_045, 248_046, 248_081, 248_083, 252_194];
        let toks = [
            "<|im_start|>",
            "<|im_end|>",
            "<|voice|>",
            "<|speaker:0|>",
            "<|semantic:4095|>",
        ];
        for (s, id) in toks.into_iter().zip(want) {
            assert_eq!(t.id(s), Some(id));
        }
    }
}

#[test]
fn speech_routes() {
    for tok in STRUCTURAL_TOKENS {
        assert!(validate_text(&format!("a {tok} b"), "text").is_err());
    }
    for s in ["", " \t\u{3000}", "<|speaker:16|> a", "<|speaker:01|> a"] {
        assert!(validate_text(s, "text").is_err());
    }
    assert!(validate_text("<|speaker:15|> ok", "text").is_ok());
    let mut h = Drama3History::new(1);
    for (t, v) in [("c0", 0), ("c1", 1), ("c2", 2)] {
        h.push(t.into(), vec![v; CB]);
    }
    assert!(h.candidates().len() == 3 && h.candidates()[0][1].text == "c2");
    let pcm = [16384i16, 0, -16384, 8192].map(i16::to_le_bytes).concat();
    let wav = encode_wav(&pcm, 44_100).unwrap();
    let dec = decode_wav(&wav).unwrap();
    assert!(dec.len() == 4 && (dec[0] - 0.5).abs() < 1e-3);
    let long = encode_wav(&vec![0u8; 61 * 8_000 * 2], 8_000).unwrap();
    assert!(decode_wav(&long).unwrap_err().contains("exceeds maximum"));
    let dir = tessera_testkit::scratch("speech-routes");
    assert!(validate_name("default").is_err() && validate_name("../x").is_err());
    let off = mock_model(None);
    let go = |m: &Model, k: &str, p: &str, b: &str| call(m, &dir, k, p, b);
    let (p_sp, p_vc) = ("/v1/audio/speech", "/v1/audio/voices");
    assert_eq!(go(&off, "POST", p_sp, r#"{"input":"hi"}"#).0, 400);
    assert_eq!(go(&off, "GET", p_vc, "").0, 400);
    let m = mock_model(Some(Arc::new(MockSpeech(None))));
    let sp = |b: &str| go(&m, "POST", p_sp, b);
    let (st, raw) = sp(r#"{"model":"drama-3","input":"Hi!","stream":true,"top_k":30}"#);
    let (stw, w) = sp(r#"{"model":"drama-3","input":"Hi!","response_format":"wav"}"#);
    assert!(st == 200 && raw.len() == 8 && stw == 200 && &w[..4] == b"RIFF");
    let b64 = base64(&wav);
    let up = format!(r#"{{"name":"narrator","text":"Hi.","audio":"{b64}"}}"#);
    assert_eq!(go(&m, "POST", p_vc, &up).0, 200);
    let (st, ls) = go(&m, "GET", p_vc, "");
    let lv: Value = serde_json::from_slice(&ls).unwrap();
    assert!(st == 200 && lv["voices"][0]["name"] == "narrator");
    let clone = format!(
        r#"{{"input":"Hi","voice":"narrator","references":[{{"text":"R","audio":"{b64}"}}],"vq_codes":[[0],[1],[2],[3],[4],[5],[6],[7],[8],[9]],"reference_text":"V","previous_takes":[{{"text":"P","codes":[0,1,2,3,4,5,6,7,8,9]}}]}}"#
    );
    let del = format!("{p_vc}/narrator");
    assert_eq!(sp(&clone).0, 200);
    assert_eq!(go(&m, "DELETE", &del, "").0, 200);
    assert_eq!(go(&m, "DELETE", &del, "").0, 404);
    for (b, want) in [
        (r#"{"input":"hi","max_new_tokens":100000}"#, 400),
        (r#"{"model":"other","input":"hi"}"#, 404),
        (r#"{"input":"hi","speed":1.5}"#, 400),
        (r#"{"input":"hi","response_format":"mp3"}"#, 400),
    ] {
        assert_eq!(sp(b).0, want);
    }
    let fm = mock_model(Some(Arc::new(MockSpeech(Some((503, "busy"))))));
    assert_eq!(
        go(&fm, "POST", p_sp, r#"{"input":"hi","stream":true}"#).0,
        503
    );
}

struct FakeRunner(Vec<usize>, Arc<Mutex<Vec<usize>>>);
impl Runner for FakeRunner {
    fn prefill_slot(
        &mut self,
        s: usize,
        r: &[i32],
        _: usize,
        _: &SpeechParams,
        _: u64,
    ) -> Result<(), String> {
        self.0[s] = r[0] as usize;
        Ok(())
    }
    fn step_tower(&mut self, slots: &[usize]) -> Result<Vec<[i32; 11]>, String> {
        self.emit(slots)
    }
    fn step_backbone(&mut self, _: &[usize]) -> Result<(), String> {
        Ok(())
    }
    fn step_frames(&mut self, slots: &[usize]) -> Result<Vec<[i32; 11]>, String> {
        self.emit(slots)
    }
    fn deactivate_slot(&mut self, s: usize) {
        self.1.lock().unwrap().push(s);
    }
}
impl FakeRunner {
    fn emit(&mut self, slots: &[usize]) -> Result<Vec<[i32; 11]>, String> {
        Ok(slots
            .iter()
            .map(|&s| {
                let v = self.0[s] as i32;
                if v == 0 {
                    return [248_046, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                }
                self.0[s] -= 1;
                [SEM0 + v, v, v, v, v, v, v, v, v, v, v]
            })
            .collect())
    }
}

struct FakeCodec(Arc<Mutex<Vec<usize>>>);
impl Codec for FakeCodec {
    fn reset_slot(&mut self, _: usize) -> Result<(), String> {
        Ok(())
    }
    fn decode_frames(&mut self, slots: &[usize], c: &[i32], st: usize) -> Result<Vec<i16>, String> {
        assert_eq!(c.len(), slots.len() * st * CB);
        self.0.lock().unwrap().push(st);
        Ok(vec![42i16; slots.len() * st * 4])
    }
    fn encode_audio(&mut self, pcm: &[f32]) -> Result<Vec<i32>, String> {
        Ok(vec![pcm.len() as i32; CB])
    }
}

#[test]
fn sched_flow() {
    assert_eq!(parse_strides(None).unwrap(), vec![1, 1, 2, 4]);
    assert_eq!(max_stride(&parse_strides(Some("2, 4")).unwrap()), 4);
    assert!(parse_strides(Some("3")).is_err() && parse_strides(Some("x")).is_err());
    let (off, dec) = (Arc::new(Mutex::new(vec![])), Arc::new(Mutex::new(vec![])));
    let mut info = MockSpeech(None).info();
    info.frame_samples = 4;
    let (off_c, dec_c) = (off.clone(), dec.clone());
    let sc = Scheduler::spawn(4, vec![1, 1, 2, 4], move || {
        Ok((FakeRunner(vec![0; 4], off_c), FakeCodec(dec_c), info))
    })
    .unwrap();
    assert_eq!(sc.encode_audio(&[0.0; 8]).unwrap(), vec![8; CB]);
    let p = SpeechParams {
        max_frames: 10,
        temperature: 1.0,
        top_p: 0.98,
        top_k: 30,
        repetition_penalty: 1.0,
        seed: Some(1),
        emit_pcm: true,
        emit_codes: true,
    };
    let (tx, rx) = mpsc::channel();
    sc.synthesize(vec![7], 1, p, Box::new(move |s| tx.send(s).is_ok()))
        .unwrap();
    let (mut chunks, mut fin) = (vec![], None);
    for step in rx {
        match step {
            SpeechStep::Chunk(c) => chunks.push((c.frames, c.pcm.len(), c.codes.len())),
            SpeechStep::Done { finish, frames } => {
                fin = Some((finish, frames));
                break;
            }
            SpeechStep::Error { message, .. } => panic!("{message}"),
        }
    }
    assert_eq!(
        chunks,
        vec![(1, 8, 10), (1, 8, 10), (2, 16, 20), (3, 24, 30)]
    );
    assert_eq!(fin, Some((Finish::Stop, 7)));
    assert_eq!(*dec.lock().unwrap(), vec![1, 1, 2, 2, 1]);
    let (tx2, rx2) = mpsc::channel();
    let p2 = SpeechParams {
        max_frames: 5,
        seed: None,
        ..p
    };
    sc.synthesize(
        vec![9],
        1,
        p2,
        Box::new(move |s| {
            let _ = tx2.send(s);
            false
        }),
    )
    .unwrap();
    assert!(matches!(rx2.recv().unwrap(), SpeechStep::Chunk(c) if c.frames == 1));
    drop(sc);
    assert!(off.lock().unwrap().contains(&0));
}
