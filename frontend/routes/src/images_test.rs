use crate::mocks::{MockGenerator, MockImage, json, loaded, loaded_as, models_call, refused, served};
use crate::{Fault, Slot};
use serde_json::json;
use std::sync::Arc;
use tessera_tasks::Error;
use tessera_tasks::api::{GenerateImage, Image, Refused, Sizes};
const MAKE: &str = "/v1/images/generations";
struct Refusing;
impl GenerateImage for Refusing {
    fn sizes(&self) -> Sizes {
        Sizes {
            step: 4,
            largest: 4,
            default: 4,
            rectangular: false,
        }
    }
    fn generate(&self, _: &str, _: usize, _: u64, _: [usize; 2]) -> Result<Vec<Image>, Error> {
        Err(Box::new(Refused("too long".into(), "prompt")))
    }
}
#[test]
fn pictures() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    // A strict server refuses `quality`, a lenient one drops it.
    let body = json!({"prompt": "a duck", "n": 2, "size": "4x4", "seed": 7, "quality": "hd"});
    let (status, got) = json(&slot, MAKE, Some(body.clone()));
    assert_eq!((status, got["data"].as_array().unwrap().len()), (200, 2));
    let strict = loaded(&Arc::new(MockGenerator::default()), true);
    refused(&strict, MAKE, body, "quality");
    let (status, missing) = json(&slot, "/v1/images/variations", Some(json!({})));
    assert!(status == 404 && missing["error"]["code"].is_null());
    let wide = json!({"prompt": "a", "aspect_ratio": "2:1"});
    assert_eq!(json(&slot, MAKE, Some(wide)).0, 200);
    for size in ["4x4", "8x4", "4x8", "16x4"] {
        let body = json!({"prompt": "a duck", "n": 2, "size": size, "seed": 7});
        let (status, got) = json(&slot, MAKE, Some(body));
        assert_eq!((status, got["data"].as_array().unwrap().len()), (200, 2));
        // The PNG signature, in base64.
        let b64 = got["data"][1]["b64_json"].as_str().unwrap();
        assert!(b64.starts_with("iVBORw0KGgo"));
    }
    for (k, v) in [
        ("size", json!("5x4")),
        ("size", json!("10x8")),
        ("size", json!("18x2")),
        ("size", json!("wide")),
        ("n", json!(11)),
        ("response_format", json!("url")),
        ("prompt", json!(["a simple painter", "takes one prompt"])),
        ("stream", json!(true)),
        ("background", json!("transparent")),
    ] {
        refused(&slot, MAKE, json!({"prompt": "a", k: v}), k);
    }
    let bad = loaded_as(&Arc::new(MockGenerator::default()), |m| {
        m.image = Some(Arc::new(Refusing));
        m.strict = false;
    });
    let short = json!({"prompt": "x", "size": "4x2"});
    refused(&bad, MAKE, short, "size");
    let wide = json!({"prompt": "x", "aspect_ratio": "2:1"});
    refused(&bad, MAKE, wide, "aspect_ratio");
    refused(&bad, MAKE, json!({"prompt": "x"}), "prompt");
}
#[test]
fn stopped_painter() {
    let worker = tessera_tasks::Worker::spawn(|| Ok(())).unwrap();
    let slot = loaded_as(&Arc::new(MockGenerator::default()), |m| {
        m.image = Some(Arc::new(MockImage(Some(worker))));
    });
    let ready = || json(&slot, "/v1/health/ready", None).0;
    assert_eq!(ready(), 200);
    for _ in 0..2 {
        let body = json!({"prompt": "bird"});
        let (status, reply) = json(&slot, MAKE, Some(body));
        assert_eq!(status, 503);
        assert_eq!(reply["error"]["code"], "service_unavailable");
        assert_eq!(ready(), 503);
    }
}
/// Image routes answer in OpenAI's words: a null `code`.
#[test]
fn openai_refusals() {
    let (fault, body) = (Fault::default(), || Some(json!({})));
    let models = served(Slot::default(), fault.clone());
    let ask = || models_call(&models, None, "/v1/images/edits", body());
    let loading = ask();
    fault.set("load failed".into()).unwrap();
    for ((status, body), want) in [(loading, 503), (ask(), 500)] {
        assert_eq!((status, &body["error"]["code"]), (want, &json!(null)));
    }
}
