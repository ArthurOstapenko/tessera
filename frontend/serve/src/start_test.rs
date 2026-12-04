use crate::mocks::{MockChat, MockGenerator, MockTokens, call, exchange, json, loaded, on_chat};
use crate::ranks::Ranks;
use crate::start::{Options, model_sampling, panic_message, sampled, spawn_worker, worker_name};
use crate::task::{Load, ready_line};
use crate::{Fault, Model, Models, Slot};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock, mpsc};
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_engine::turns::{Rules, Turns};
use tessera_tasks::Error;
use tessera_tasks::api::{Generator, Info, Params, Read, SamplingDefaults, Score, Sink};

fn models_call(
    models: &Models,
    open: Option<&Open>,
    path: &str,
    body: Option<Value>,
) -> (u16, Value) {
    let method = if body.is_some() { "POST" } else { "GET" };
    let (status, text) = exchange(method, path, body, |r| models.route(open, r));
    (status, serde_json::from_str(&text).unwrap())
}

/// Model `m` on `slot`, with `fault`.
fn served(slot: Slot, fault: Fault) -> Models {
    let rules = Rules {
        budget: None,
        learn: false,
        quantum: 4.0,
    };
    Models {
        named: vec![("m".into(), slot)],
        fault,
        turns: Turns::new(rules),
        responses: Arc::new(crate::responses::MemoryStore::default()),
    }
}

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
    assert_eq!(body["progress"].as_array().unwrap().len(), 3);
    assert_eq!(
        (
            &body["progress"][1]["name"],
            &body["progress"][1]["done"],
            &body["progress"][1]["total"],
            &body["progress"][2]["name"],
        ),
        (
            &json!("warm plans"),
            &json!(1),
            &json!(2),
            &json!("warm decode 1")
        )
    );
    bucket.finish();
    warm.finish();

    let dir = tessera_testkit::scratch(&format!("boot-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let sidecar = dir.join("generation_config.json");
    std::fs::write(sidecar, r#"{"temperature": 0.5}"#).unwrap();
    let options = Options {
        name: Some("m".into()),
        model: dir,
        model_sampling: true,
        ..Options::default()
    };
    let info = Info {
        name: "m".into(),
        context: 16,
    };
    let mut load = Load::new(&options, info, &slot, outer, None, &models.turns);
    load.sampling = sampled(&options).unwrap();
    load.fill(Arc::new(MockTokens), |_| {});
    assert_eq!(slot.get().unwrap().default_sampling.temperature, Some(0.5));
    assert!(open.steps().is_empty());
    assert_eq!(
        models_call(&models, Some(&open), "/health", None),
        (200, json!({"status": "ok"}))
    );
    assert_eq!(ready_line("m", None, 12.34), "ready: m in 12.3 s");
    assert_eq!(ready_line("m", Some(1), 12.34), "rank 1: ready m in 12.3 s");
}

struct DeadGenerator {
    reject_enqueue: bool,
}

impl Generator for DeadGenerator {
    fn generate(&self, _prompt: Vec<u32>, _params: Params, _sink: Sink) -> Result<(), Error> {
        if self.reject_enqueue {
            return Err("the engine stopped".into());
        }
        Ok(())
    }
}

impl Score for DeadGenerator {
    fn score(&self, _prompt: Vec<u32>, _reads: Vec<Read>) -> Result<Vec<Vec<f32>>, Error> {
        Err("the engine stopped".into())
    }
}

fn dead_slot(reject_enqueue: bool) -> Slot {
    let dead = Arc::new(DeadGenerator { reject_enqueue });
    let chat = Arc::new(MockChat { response: None });
    let mut model = Model {
        strict: false,
        score: Some(dead.clone()),
        ..on_chat(chat, dead)
    };
    model.info.context = 512;
    Arc::new(OnceLock::from(model))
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
    assert_eq!(
        run_case("serve-engine", || Err("missing weights".into())),
        (miss.clone(), miss)
    );
}

#[test]
fn models_fault_routes() {
    let fault = Fault::default();
    let models = served(Arc::new(OnceLock::new()), fault.clone());
    assert_eq!(models_call(&models, None, "/health", None).0, 503);
    assert_eq!(models_call(&models, None, "/v1/models", None).0, 503);

    let msg = "worker serve-engine-r0 (m) panicked: drive_step boom";
    let _ = fault.set(msg.into());
    for path in ["/health", "/v1/models", "/v1/models/m"] {
        let (status, body) = models_call(&models, None, path, None);
        assert_eq!(status, 500, "{path}: {body}");
        assert_eq!(body["error"]["message"], msg);
    }
    let (status, body) = models_call(&models, None, "/v1/messages", Some(json!({})));
    assert_eq!(
        (status, body["error"]["type"].as_str()),
        (500, Some("api_error"))
    );
    assert_eq!(models_call(&models, None, "/version", None).0, 200);

    // Post-load crash flips `/health` from 200 to 500.
    let crashed = Fault::default();
    let live = served(
        loaded(&Arc::new(MockGenerator::default()), false),
        crashed.clone(),
    );
    assert_eq!(models_call(&live, None, "/health", None).0, 200);
    let _ = crashed.set(msg.into());
    let (status, body) = models_call(&live, None, "/health", None);
    assert_eq!(
        (status, body["error"]["type"].as_str()),
        (500, Some("server_error"))
    );
    assert_eq!(
        models_call(&live, None, "/v1/chat/completions", Some(json!({}))).0,
        500
    );
}

#[test]
fn stopped_worker_errors() {
    let chat = json!({"messages": [{"role": "user", "content": "hi"}]});
    let msg = json!({"max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]});
    for reject in [true, false] {
        let slot = dead_slot(reject);
        let (status, body) = json(&slot, "/v1/chat/completions", Some(chat.clone()));
        assert_eq!((status, body["error"]["code"].as_u64()), (500, Some(500)));
        let (status, body) = json(&slot, "/v1/messages", Some(msg.clone()));
        assert_eq!(
            (status, body["error"]["type"].as_str()),
            (500, Some("api_error"))
        );
    }
    let dropped = dead_slot(false);
    let mut sse_chat = chat;
    sse_chat["stream"] = json!(true);
    let (_, sse) = call(&dropped, "/v1/chat/completions", Some(sse_chat));
    assert!(
        sse.contains("\"code\":500") && sse.contains("InternalServerError"),
        "{sse}"
    );
    let mut sse_msg = msg;
    sse_msg["stream"] = json!(true);
    let (_, sse) = call(&dropped, "/v1/messages", Some(sse_msg));
    assert!(sse.contains("\"type\":\"api_error\""), "{sse}");
    let decide = json!({
        "state": "x",
        "questions": {"c": {"type": "choice", "criteria": {"a": null, "b": null}}}
    });
    assert_eq!(json(&dropped, "/v1/systemone", Some(decide)).0, 500);
}

/// `--sampling-defaults` reads `generation_config.json` and checks it.
#[test]
fn sampling_defaults_flag() {
    let mut o = Options::default();
    assert!(o.flag("--sampling-defaults", "model".into()).is_some() && o.model_sampling);
    assert!(o.flag("--sampling-defaults", "greedy".into()).is_some() && !o.model_sampling);
    assert!(o.flag("--sampling-defaults", "openai".into()).is_none());
    let dir = tessera_testkit::scratch(&format!("sampling-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("generation_config.json");
    let _ = std::fs::remove_file(&file);
    o.model = dir.clone();
    assert!(model_sampling(&o).is_err_and(|e| e.contains("set the recipe")));
    let read = |text: &str| {
        std::fs::write(&file, text).unwrap();
        model_sampling(&o)
    };
    // `do_sample` is ignored, as in vLLM and SGLang.
    let text = r#"{"do_sample": false, "temperature": 0.6, "top_k": 20, "eos_token_id": 1}"#;
    let want = SamplingDefaults {
        temperature: Some(0.6),
        top_k: Some(20),
        ..SamplingDefaults::default()
    };
    assert_eq!(read(text), Ok(want));
    let lacks = SamplingDefaults {
        temperature: Some(1.0),
        top_p: Some(0.95),
        ..SamplingDefaults::default()
    };
    assert_eq!(read(r#"{"top_p": 0.95}"#), Ok(lacks));
    for bad in [
        r#"{"top_p": 1.5}"#,
        r#"{"temperature": "hot"}"#,
        "{",
        "[0.6, 0.9]",
    ] {
        let got = read(bad);
        assert!(
            got.as_ref()
                .is_err_and(|e| e.contains("generation_config.json")),
            "{got:?}"
        );
    }
    // Recipe overrides apply. A checkpoint file finds its sidecar.
    std::fs::write(&file, "{}").unwrap();
    o.config.set("generation_config.json", "top_p", json!(0.5));
    o.model = dir.join("m.gguf");
    std::fs::write(&o.model, b"").unwrap();
    assert_eq!(model_sampling(&o).map(|d| d.top_p), Ok(Some(0.5)));
    // The recipe table alone stands in for a missing file.
    std::fs::remove_file(&file).unwrap();
    assert_eq!(model_sampling(&o).map(|d| d.top_p), Ok(Some(0.5)));
    assert!(o.switch("--stage-weights") && o.stage_weights);
    assert!(o.flag("--reads", "direct".into()).is_some());
    assert_eq!(o.reads, Some(tessera_engine::Reads::Direct));
    assert!(o.flag("--reads", "cached".into()).is_some());
    assert_eq!(o.reads, Some(tessera_engine::Reads::Cached));
    assert!(o.flag("--reads", "bogus".into()).is_none());
    // An array file fails even under recipe values.
    std::fs::write(&file, "[]").unwrap();
    assert!(model_sampling(&o).is_err());
    // `load` checks these defaults before the device setup.
    o.model_sampling = true;
    let models = served(Arc::new(OnceLock::new()), Fault::default());
    let got = crate::start::load(o, Arc::new(OnceLock::new()), &models.turns);
    assert!(got.is_err_and(|e| e.contains("--sampling-defaults model")));
}
