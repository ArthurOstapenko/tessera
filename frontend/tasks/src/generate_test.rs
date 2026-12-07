use crate::Error;
use crate::api::{Finish, Format, Generator, Params, Refused, Step, ToolChoice};
use crate::generate::{Generate, Queued, Steer};
use crate::guided::Guides;
use crate::scopes::{think_limit, think_phase};
use std::sync::{Arc, Mutex, mpsc};
use tessera_chat::ResponseParser;
use tessera_engine::{Event, Guide, Prefix, Reason, ThinkLimit, ThinkPhase};
use tessera_tokenize::hf::Hf;

struct Open;

impl Guides for Open {
    fn guide(&self, _: &Format) -> Result<Box<dyn Guide>, Error> {
        Ok(Box::new(Prefix(Vec::new())))
    }
}

fn make_queued(file: &[u8], steer: Steer, jobs: mpsc::Sender<crate::generate::Job>) -> Queued {
    Queued {
        generate: Arc::new(Generate {
            tokenizer: Hf::from_json(file).unwrap(),
            template: None,
            response: None,
            stop: Vec::new(),
            steer,
            sampling: false,
            vision: None,
            audio: None,
        }),
        jobs: Mutex::new(jobs),
        sent: None,
    }
}

#[test]
fn speculative_engine_gate() {
    let file = br#"{"model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"}}"#;
    let (jobs, queue) = mpsc::channel();
    let solo = make_queued(file, Steer::Guided(Some(Arc::new(Open))), jobs.clone());
    let batched = make_queued(file, Steer::Unguided("batched speculative decoding"), jobs);
    let with = |f: fn(&mut Params)| {
        let mut p = Params::default();
        f(&mut p);
        p
    };
    let format = with(|p| {
        p.format = Some(Format::Object);
        p.penalties.presence = 0.5;
    });
    solo.generate(vec![0], format.clone(), Box::new(|_| true))
        .unwrap();
    batched
        .generate(vec![0], with(|p| p.logprobs = Some(2)), Box::new(|_| true))
        .unwrap();
    assert!(queue.try_recv().unwrap().request.guide.is_some());
    for (queued, params, field) in [
        (&batched, format, "response_format"),
        (
            &batched,
            with(|p| p.penalties.presence = 0.5),
            "presence_penalty",
        ),
        (&batched, with(|p| p.min_tokens = 4), "min_tokens"),
        (
            &batched,
            with(|p| p.tool_choice = ToolChoice::Required),
            "tool_choice",
        ),
        (&solo, with(|p| p.sampling.temperature = 0.8), "temperature"),
        (
            &solo,
            with(|p| p.sampling.think_temperature = Some(0.9)),
            "think_temperature",
        ),
    ] {
        let error = queued
            .generate(vec![0], params, Box::new(|_| true))
            .unwrap_err();
        assert_eq!(error.downcast_ref::<Refused>().unwrap().1, field);
    }
    check_stop_token_identity();
}

fn check_stop_token_identity() {
    let file = r#"{"model":{"type":"WordLevel","vocab":{"preface ":0,"<think>é":1},"unk_token":"preface "},"decoder":{"type":"Fuse"}}"#.as_bytes();
    let (jobs, queue) = mpsc::channel();
    let queued = make_queued(file, Steer::Guided(None), jobs);
    let (tx, rx) = mpsc::channel();
    let params = Params {
        stop: vec!["ZZ".into()],
        ..Params::default()
    };
    queued
        .generate(vec![0], params, Box::new(move |step| tx.send(step).is_ok()))
        .unwrap();
    let (_, mut engine_sink) = queue.recv().unwrap().into_parts();
    assert!(engine_sink(Event::Spec {
        drafted: 4,
        accepted: 2,
    }));
    assert!(engine_sink(Event::Token(0)));
    assert!(engine_sink(Event::Token(1)));
    assert!(!engine_sink(Event::Done(Reason::Stop)));
    let steps: Vec<Step> = rx.try_iter().collect();
    let mut want_spec = tessera_engine::SpecStats::default();
    want_spec.record(4, 2);
    let text = |token, t: &str| Step::Text {
        token,
        text: t.into(),
    };
    assert_eq!(
        steps,
        vec![
            text(1, "preface"),
            text(1, " "),
            text(2, "<think>"),
            text(2, "é"),
            Step::Spec(want_spec),
            Step::Done {
                text: String::new(),
                finish: Finish::Stop,
                tokens: 2,
                cached: 0,
            },
        ]
    );
}

/// A thinking budget needs think markers of one token each.
#[test]
fn think_limit_markers() {
    let vocab = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"<think>":1,"</think>":2}},"pre_tokenizer":{"type":"WhitespaceSplit"}}"#;
    let cfg =
        r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>"}}}}"#;
    let tok = Hf::from_json(vocab.as_bytes()).unwrap();
    let p = ResponseParser::from_config(cfg).unwrap();
    let params = Params {
        thinking_budget: Some(0),
        starts_thinking: true,
        ..Params::default()
    };
    let limit = ThinkLimit {
        open: 1,
        close: 2,
        budget: 0,
        inside: true,
    };
    assert_eq!(think_limit(p.as_ref(), &tok, &params).unwrap(), Some(limit));
    let free = think_limit(p.as_ref(), &tok, &Params::default());
    assert_eq!(free.unwrap(), None);
    let long = ResponseParser::from_config(&cfg.replace("</think>", "</think> a")).unwrap();
    for parser in [None, long.as_ref()] {
        let refused = think_limit(parser, &tok, &params).unwrap_err();
        assert_eq!(refused.1, "thinking_budget");
    }
    let mut phase_params = Params {
        starts_thinking: true,
        ..Params::default()
    };
    phase_params.sampling.think_temperature = Some(0.9);
    let phase = ThinkPhase {
        open: 1,
        close: 2,
        inside: true,
    };
    assert_eq!(
        think_phase(p.as_ref(), &tok, &phase_params).unwrap(),
        Some(phase)
    );
    assert_eq!(
        think_phase(p.as_ref(), &tok, &Params::default()).unwrap(),
        None
    );
    for parser in [None, long.as_ref()] {
        let refused = think_phase(parser, &tok, &phase_params).unwrap_err();
        assert_eq!(refused.1, "think_temperature");
    }
}

#[test]
fn think_temp_defaults() {
    let defaults = crate::api::SamplingDefaults {
        temperature: Some(0.6),
        think_temperature: Some(0.9),
        top_p: Some(0.95),
        top_k: Some(20),
        min_p: Some(0.0),
    };
    let inherited = defaults
        .resolve(None, None, None, None, None, None)
        .unwrap();
    assert_eq!(
        (inherited.temperature, inherited.think_temperature),
        (0.6, Some(0.9))
    );
    for explicit in [0.0, 0.7] {
        let s = defaults
            .resolve(Some(explicit), None, None, None, None, None)
            .unwrap();
        assert_eq!((s.temperature, s.think_temperature), (explicit, None));
    }
    let both = defaults
        .resolve(Some(0.6), Some(1.0), None, None, None, None)
        .unwrap();
    assert_eq!((both.temperature, both.think_temperature), (0.6, Some(1.0)));
    let only = defaults
        .resolve(None, Some(1.0), None, None, None, None)
        .unwrap();
    assert_eq!((only.temperature, only.think_temperature), (0.6, Some(1.0)));
    for bad in [-0.1, f32::NAN] {
        assert_eq!(
            defaults
                .resolve(None, Some(bad), None, None, None, None)
                .unwrap_err()
                .1,
            "think_temperature"
        );
    }
}

#[cfg(feature = "guided")]
#[test]
fn grammar_guide_forks() {
    let json = br#"{"version":"1.0","added_tokens":[{"id":5,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","vocab":{"{":0,"}":1,"\"a\"":2,":":3,"1":4},"merges":[]}}"#;
    let tok = Hf::from_json(json).unwrap();
    let set = crate::guided::guides(&tok, &[5], 1).unwrap();
    let schema = serde_json::json!({
        "type": "object",
        "properties": { "a": { "type": "integer" } },
        "required": ["a"],
        "additionalProperties": false
    });
    let mut g = set.guide(&Format::Schema(schema)).unwrap();
    let mut fork = g.fork().unwrap();
    assert_eq!(fork.allowed().unwrap(), tessera_engine::Allowed::One(0));
    fork.accept(0).unwrap();
    assert_eq!(fork.allowed().unwrap(), tessera_engine::Allowed::One(2));
    assert_eq!(g.allowed().unwrap(), tessera_engine::Allowed::One(0));
}
