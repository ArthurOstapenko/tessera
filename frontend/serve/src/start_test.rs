use crate::http::{Body, Request};
use crate::mocks::MockTokens;
use crate::start::Options;
use crate::task::{Load, ready_line};
use crate::{Models, Slot};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_engine::turns::{Rules, Turns};
use tessera_tasks::api::Info;

fn health(models: &Models, open: &Open) -> (u16, Value) {
    let req = Request {
        method: "GET".into(),
        path: "/health".into(),
        headers: Vec::new(),
        body: Vec::new(),
    };
    let resp = models.route(Some(open), &req);
    let Body::Full { bytes, .. } = resp.body else {
        panic!("expected json");
    };
    (resp.status, serde_json::from_slice(&bytes).unwrap())
}

#[test]
fn health_boot_phases() {
    let open = Arc::new(Open::default());
    let slot: Slot = Arc::new(OnceLock::new());
    let turns = Turns::new(Rules {
        budget: None,
        learn: false,
        quantum: 4.0,
    });
    let models = Models {
        named: vec![("m".into(), slot.clone())],
        turns: turns.clone(),
    };
    let outer = Progress::new(open.clone()).step("load m", Unit::Items, None);
    let inner = outer.progress();
    let warm = inner.step("warm plans", Unit::Items, Some(2));
    warm.advance(1);
    let bucket = warm.progress().step("warm decode 1", Unit::Items, None);
    let (status, body) = health(&models, &open);
    assert_eq!(status, 503);
    assert_eq!(body["progress"].as_array().unwrap().len(), 3);
    assert_eq!(body["progress"][1]["name"], "warm plans");
    assert_eq!(body["progress"][1]["done"], 1);
    assert_eq!(body["progress"][1]["total"], 2);
    assert_eq!(body["progress"][2]["name"], "warm decode 1");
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
    assert_eq!(health(&models, &open), (200, json!({"status": "ok"})));
    assert_eq!(ready_line("m", None, 12.34), "ready: m in 12.3 s");
    assert_eq!(ready_line("m", Some(1), 12.34), "rank 1: ready m in 12.3 s");
}
