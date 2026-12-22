use crate::mocks::{MockChat, MockGenerator, call, json, loaded, on_chat, stream};
use crate::{
    API_ERRORS, FINISHED_ABORTED, FINISHED_LENGTH, FINISHED_STOP, Model, Slot, TPOT, TTFT,
};
use serde_json::json;
use std::sync::{Arc, OnceLock};
use tessera_tasks::Error;
use tessera_tasks::api::{Finish, Generator, Params, Read, Score, Sink};

#[test]
fn steps_count_finishes() {
    let ask = |slot: &Slot| call(slot, "/v1/completions", Some(json!({"prompt": "a"}))).0;
    let (errors, ttft, tpot) = (API_ERRORS.get(), TTFT.count(), TPOT.count());
    let finishes = || [&FINISHED_STOP, &FINISHED_LENGTH, &FINISHED_ABORTED].map(|c| c.get());
    let before = finishes();
    assert_eq!(ask(&Slot::default()), 503);
    assert!(API_ERRORS.get() > errors);
    assert_eq!(ask(&loaded(&Arc::default(), false)), 200);
    let capped = MockGenerator {
        pieces: vec!["a".into(), "b".into()],
        finish: Some(Finish::Length),
        ..MockGenerator::default()
    };
    assert_eq!(ask(&loaded(&Arc::new(capped), false)), 200);
    assert_eq!(ask(&dead_slot(false)), 500);
    assert!(TTFT.count() >= ttft + 2 && TPOT.count() >= tpot + 2);
    assert!(finishes().iter().zip(before).all(|(now, was)| *now > was));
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
#[test]
fn stopped_worker_errors() {
    let chat = json!({"messages": [{"role": "user", "content": "hi"}]});
    let msg = json!({"max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]});
    for reject in [true, false] {
        let slot = dead_slot(reject);
        let (status, body) = json(&slot, "/v1/chat/completions", Some(chat.clone()));
        assert_eq!((status, body["error"]["code"].as_u64()), (500, Some(500)));
        let (status, body) = json(&slot, "/v1/messages", Some(msg.clone()));
        let kind = body["error"]["type"].as_str();
        assert_eq!((status, kind), (500, Some("api_error")));
    }
    let dropped = dead_slot(false);
    let (_, sse) = stream(&dropped, "/v1/chat/completions", chat);
    let failed = sse.contains("\"code\":500") && sse.contains("InternalServerError");
    assert!(failed, "{sse}");
    let (_, sse) = stream(&dropped, "/v1/messages", msg);
    assert!(sse.contains("\"type\":\"api_error\""), "{sse}");
    let decide = json!({"state": "x",
        "questions": {"c": {"type": "choice", "criteria": {"a": null, "b": null}}}});
    assert_eq!(json(&dropped, "/v1/systemone", Some(decide)).0, 500);
}
