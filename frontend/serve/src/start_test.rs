use crate::loading_test::INFO;
use crate::ranks::Ranks;
use crate::start::{Options, panic_message, spawn_worker, worker_name};
use crate::task::{Load, SamplingSource, ready_line};
use serde_json::json;
use std::sync::{Arc, OnceLock, mpsc};
use tessera_bundle::Overrides;
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_routes::Fault;
use tessera_routes::mocks::{MockTokens, models_call, served};
use tessera_tasks::api::SamplingDefaults;
#[test]
fn health_boot_phases() {
    let (open, slot) = (Arc::new(Open::default()), Arc::new(OnceLock::new()));
    let models = served(slot.clone(), Fault::default());
    let outer = Progress::new(open.clone()).step("load m", Unit::Items, None);
    let warm = outer.progress().step("warm plans", Unit::Items, Some(2));
    warm.advance(1);
    let bucket = warm.progress().step("warm decode 1", Unit::Items, None);
    let (status, body) = models_call(&models, Some(&open), "/health", None);
    assert_eq!(status, 503);
    let steps = body["progress"].as_array().unwrap();
    let names: Vec<_> = steps.iter().map(|s| s["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["load m", "warm plans", "warm decode 1"]);
    let counts = ["done", "total"].map(|k| &steps[1][k]);
    assert_eq!(counts, [&json!(1), &json!(2)]);
    bucket.finish();
    warm.finish();
    let options = Options::default();
    let mut load = Load::new(&options, INFO, &slot, outer, None, &models.turns);
    load.sampling.temperature = Some(0.5);
    load.fill(Arc::new(MockTokens), |_| {});
    assert_eq!(slot.get().unwrap().default_sampling.temperature, Some(0.5));
    assert!(open.steps().is_empty());
    let steer = tessera_engine::SteeringPlan::default().health();
    let health = models_call(&models, Some(&open), "/health", None);
    assert_eq!(health, (200, json!({"status": "ok", "steering": steer})));
    assert_eq!(ready_line("m", None, 12.34), "ready: m in 12.3 s");
    assert_eq!(ready_line("m", Some(1), 12.34), "rank 1: ready m in 12.3 s");
}
fn run_case(
    name: &str,
    work: impl FnOnce() -> Result<(), String> + Send + 'static,
) -> (Option<String>, Option<String>) {
    let (fault, (tx, rx)) = (Fault::default(), mpsc::channel());
    spawn_worker(name.into(), "demo".into(), fault.clone(), tx, work);
    (rx.recv().ok(), fault.get().cloned())
}
#[test]
fn worker_panic_reports() {
    let solo = Ranks::default();
    assert_eq!(worker_name(0, 1, &solo), "serve-engine");
    assert_eq!(worker_name(1, 2, &solo), "serve-engine-1");
    let mut ranked = Ranks::default();
    ranked.flag("--peers", "127.0.0.1:1,127.0.0.2:1").unwrap();
    assert_eq!(worker_name(0, 1, &ranked), "serve-engine-r0");
    assert_eq!(panic_message(&42u32), "unknown panic");
    // Panics report the named thread and message.
    let (got, saved) = run_case("serve-engine-r0", || {
        assert_eq!(std::thread::current().name(), Some("serve-engine-r0"));
        panic!("drive_step boom");
    });
    let err = got.unwrap();
    assert!(
        err.contains("serve-engine-r0") && err.contains("demo") && err.contains("drive_step boom"),
        "{err}"
    );
    assert_eq!(saved.as_deref(), Some(err.as_str()));
    // Clean `Ok(())` leaves `fault` empty. Returned `Err` propagates directly.
    assert_eq!(run_case("serve-engine", || Ok(())), (None, None));
    let miss = Some("missing weights".to_string());
    let failed = run_case("serve-engine", || Err("missing weights".into()));
    assert_eq!(failed, (miss.clone(), miss));
}
#[test]
fn loading_flags() {
    use SamplingSource::{Auto, Greedy, Model};
    let mut o = Options::default();
    assert_eq!(o.sampling_source, Auto);
    for (flag, mode) in [("model", Model), ("greedy", Greedy)] {
        assert!(o.flag("--sampling-defaults", flag.into()).is_some());
        assert_eq!(o.sampling_source, mode);
    }
    assert!(o.flag("--sampling-defaults", "openai".into()).is_none());
    assert!(o.switch("--stage-weights") && o.stage_weights);
    for (arg, want) in [
        ("direct", tessera_engine::Reads::Direct),
        ("cached", tessera_engine::Reads::Cached),
        ("mmap", tessera_engine::Reads::Mmap),
    ] {
        assert!(o.flag("--reads", arg.into()).is_some() && o.reads == Some(want));
    }
    assert!(o.flag("--reads", "bogus".into()).is_none());
    assert!(o.flag("--read-threads", "8".into()).is_some() && o.read_threads == Some(8));
    let _ = ["--read-threads", "--slots"].map(|f| assert!(o.flag(f, "0".into()).is_none()));
    assert!(o.flag("--loop-guard", "min=16".into()).is_some());
    assert!(o.flag("--loop-guard", "min=8".into()).is_none() && o.loop_guards == ["min=16"]);
    let def = crate::start::http_limits(&o);
    let [chat, diarize, asr] = ["chat/completions", "diarize", "audio/transcriptions"]
        .map(|p| def.body_limit(&format!("/v1/{p}")));
    assert_eq!([chat, diarize, asr], [32 << 20, 256 << 20, 256 << 20]);
    for (raw, want) in [("256M", 256 << 20), ("1G", 1 << 30), ("1024", 1024)] {
        assert!(o.flag("--max-body", raw.into()).is_some() && o.max_body == Some(want));
    }
    let _ = ["--max-body", "--max-model-len"].map(|f| assert!(o.flag(f, "0".into()).is_none()));
    assert!(o.flag("--max-body", "bogus".into()).is_none());
    let custom = crate::start::http_limits(&o);
    let custom = ["/v1/chat/completions", "/v1/diarize"].map(|p| custom.body_limit(p));
    assert_eq!(custom, [1024, 1024]);
    assert_eq!(o.effective_max_connections(), 64);
    assert!(o.flag("--slots", "128".into()).is_some() && o.effective_max_connections() == 256);
    assert!(o.flag("--max-connections", "32".into()).is_some());
    assert_eq!(o.effective_max_connections(), 32);
    let h = crate::start::help();
    assert!(h.contains("/v1/chat/completions") && h.contains("/v1/audio/transcriptions"));
    assert!(h.contains("/v1/diarize") && !crate::task::names().contains(&"diarize"));
    assert!(o.flag("--task", "diarize".into()).is_some() && o.task == "transcribe");
    let dir = tessera_testkit::Scratch::new("diar-detect");
    let config = r#"{"model_type":"nemotron3_diarization"}"#;
    std::fs::write(dir.join("config.json"), config).unwrap();
    o.model = dir.to_path_buf();
    assert!(crate::task::transcribe::is_diarizer(&o).unwrap());
}
#[test]
fn health_progress_during_prepare() {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    let dir = tessera_testkit::Scratch::new("early-health");
    let port_file = dir.join("port");
    let ((ready, started), (release, held)) = (mpsc::channel(), mpsc::channel());
    let [mut bad, mut probe, mut two]: [Options; 3] = Default::default();
    (bad.port, bad.port_file) = (0, Some(port_file.clone()));
    (probe.port, probe.port_file) = (0, Some(port_file.clone()));
    assert!(bad.flag("--steering-profile", "missing".into()).is_some());
    two.also.push(Options::default());
    let fail = crate::start::run_preparing(bad, |_, _| Ok(two));
    assert!(fail.unwrap_err().starts_with("two models are served as") && !port_file.exists());
    let name = "model-loader demo: the recipe's weights";
    let handle = std::thread::spawn(move || {
        crate::start::run_preparing(probe, move |_, open| {
            let open = open.expect("standalone run passes Open");
            let step = Progress::new(open).step(name, Unit::Bytes, Some(1000));
            step.advance(420);
            ready.send(()).unwrap();
            held.recv().unwrap();
            step.finish();
            Err("stop after prepare test".into())
        })
    });
    assert!(started.recv().is_ok(), "no prepare: {:?}", handle.join());
    let text = std::fs::read_to_string(&port_file).expect("port file written before prepare");
    let port: u16 = text.trim().parse().unwrap();
    let mut conn = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let req = b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    conn.write_all(req).unwrap();
    let mut raw = String::new();
    conn.read_to_string(&mut raw).unwrap();
    release.send(()).unwrap();
    let stopped = handle.join().unwrap().unwrap_err();
    assert_eq!(stopped, "stop after prepare test");
    assert!(raw.starts_with("HTTP/1.1 503"), "{raw}");
    let body: serde_json::Value =
        serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).expect("valid json");
    let steps = body["progress"].as_array().unwrap();
    assert_eq!(steps.len(), 1);
    let shown = ["name", "unit", "done", "total"].map(|k| steps[0][k].clone());
    assert_eq!(json!(shown), json!([name, "bytes", 420, 1000]));
}
#[test]
fn sampling_sources() {
    use SamplingSource::{Auto, Greedy, Model};
    let dir = tessera_testkit::Scratch::new("sampling-source");
    let weights = dir.join("weights.gguf");
    std::fs::write(&weights, []).unwrap();
    let d = |v| serde_json::from_value::<SamplingDefaults>(v).unwrap();
    let none = SamplingDefaults::default();
    let filters = d(json!({"temperature": 1.0, "top_p": 0.8}));
    let want = d(json!({"temperature": 0.6, "think_temperature": 0.9, "top_p": 0.8, "top_k": -1}));
    let greedy = d(json!({"temperature": 0.0, "top_p": 0.8, "top_k": -1}));
    let (plain, mut recipe) = (Overrides::default(), Overrides::default());
    recipe.set("generation_config.json", "top_p", json!(0.8));
    let sampled =
        r#"{"do_sample":true,"temperature":0.6,"top_p":1,"think_temperature":0.9,"top_k":-1}"#;
    let fixed = r#"{"do_sample":false,"temperature":0.6,"think_temperature":0.9,"top_k":-1}"#;
    let eos = r#"{"eos_token_id":[1,2],"presence_penalty":1.0}"#;
    let hot = d(json!({"temperature": 1.0}));
    for (text, cfg, mode, out) in [
        (None, &plain, Auto, Some(none)),
        (None, &plain, Model, None),
        (None, &recipe, Model, Some(filters)),
        (Some(sampled), &recipe, Auto, Some(want)),
        (Some(sampled), &plain, Greedy, Some(none)),
        (Some(fixed), &recipe, Model, Some(want)),
        (Some(fixed), &recipe, Auto, Some(greedy)),
        (Some(eos), &plain, Auto, Some(none)),
        (Some(r#"{"do_sample":true}"#), &plain, Auto, Some(hot)),
        (Some(r#"{"top_p":0.8}"#), &plain, Auto, Some(filters)),
        (Some(r#"{"top_p":0.8}"#), &plain, Model, Some(filters)),
    ] {
        match text {
            Some(text) => std::fs::write(dir.join("generation_config.json"), text).unwrap(),
            None => drop(std::fs::remove_file(dir.join("generation_config.json"))),
        }
        let got = mode.read(&weights, cfg, |msg| panic!("warned: {msg}"));
        match out {
            Some(out) => assert_eq!(got, Ok(out)),
            None => assert!(got.unwrap_err().contains("generation_config.json")),
        }
    }
    let mut bad = Overrides::default();
    bad.set("generation_config.json", "top_k", json!(20));
    for text in ["{", "[]", "null", r#"{"top_p":1.5}"#] {
        std::fs::write(dir.join("generation_config.json"), text).unwrap();
        let mut warned = false;
        assert_eq!(Auto.read(&dir, &bad, |_| warned = true), Ok(none));
        assert!(warned && Model.read(&dir, &bad, |_| unreachable!()).is_err());
    }
}
#[test]
fn embed_shape_bounds() {
    use crate::task::embed::embed_shape;
    use tessera_bundle::family::encoder::{Shape, default_shape};
    let mut o = Options::default();
    assert!(!o.max_model_len_explicit && o.flag("--max-model-len", "8192".into()).is_some());
    assert!(o.max_model_len_explicit && o.max_model_len == 8192);
    let dir = tessera_testkit::Scratch::new("embed-default-shape");
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_vl"}"#).unwrap();
    let vl = default_shape(&dir, &Overrides::default()).unwrap();
    let eg = Shape {
        max_tokens: 1024,
        seqs: 16,
        rows: 4096,
    };
    for (b, l, r, want) in [
        (vl, Some(8192), None, (8192, 8192)),
        (vl, None, Some(4096), (4096, 4096)),
        (vl, Some(4096), Some(8192), (4096, 8192)),
        (eg, Some(512), None, (512, 4096)),
    ] {
        let s = embed_shape(b, l, r);
        assert_eq!((s.max_tokens, s.rows), want);
    }
}
