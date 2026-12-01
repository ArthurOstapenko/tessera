use crate::http::{Body, Request};
use crate::mocks::{MockChat, MockGenerator, MockTokens, call, json, loaded};
use crate::ranks::Ranks;
use crate::start::{Options, panic_message, spawn_worker, worker_name};
use crate::task::{Load, ready_line};
use crate::{Fault, Model, Models, Slot};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock, mpsc};
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_engine::turns::{Rules, Turns};
use tessera_tasks::Error;
use tessera_tasks::api::{Generator, Info, Params, Read, Score, Sink};

fn models_call(
    models: &Models,
    open: Option<&Open>,
    path: &str,
    body: Option<Value>,
) -> (u16, Value) {
    let request = Request {
        method: if body.is_some() { "POST" } else { "GET" }.into(),
        path: path.into(),
        headers: Vec::new(),
        body: body.map_or_else(Vec::new, |b| b.to_string().into_bytes()),
    };
    let response = models.route(open, &request);
    let Body::Full { bytes, .. } = response.body else {
        panic!("expected full body");
    };
    (response.status, serde_json::from_slice(&bytes).unwrap())
}

#[test]
fn health_boot_phases() {
    let (open, slot) = (Arc::new(Open::default()), Arc::new(OnceLock::new()));
    let turns = Turns::new(Rules {
        budget: None,
        learn: false,
        quantum: 4.0,
    });
    let models = Models {
        named: vec![("m".into(), slot.clone())],
        fault: Fault::default(),
        turns: turns.clone(),
        responses: Arc::new(crate::responses::MemoryStore::default()),
    };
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

    let options = Options {
        name: Some("m".into()),
        ..Options::default()
    };
    let info = Info {
        name: "m".into(),
        context: 16,
    };
    let load = Load::new(&options, info, &slot, outer, None, &turns);
    load.fill(Arc::new(MockTokens), |_| {});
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
    let slot: Slot = Arc::new(OnceLock::new());
    let _ = slot.set(Model {
        info: Info {
            name: "m".into(),
            context: 512,
        },
        tokens: Arc::new(MockTokens),
        chat: Some(Arc::new(MockChat { response: None })),
        generator: Some(dead.clone()),
        embed: None,
        image: None,
        score: Some(dead),
        strict: false,
        asks: None,
        tune: None,
    });
    slot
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
    let turns = Turns::new(Rules {
        budget: None,
        learn: false,
        quantum: 0.0,
    });
    let fault = Fault::default();
    let empty: Slot = Arc::new(OnceLock::new());
    let models = Models {
        named: vec![("m".into(), empty)],
        fault: fault.clone(),
        turns: turns.clone(),
        responses: Arc::new(crate::responses::MemoryStore::default()),
    };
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
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let live = Models {
        named: vec![("m".into(), slot)],
        fault: crashed.clone(),
        turns,
        responses: Arc::new(crate::responses::MemoryStore::default()),
    };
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
