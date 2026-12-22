use crate::mocks::{MockGenerator, json, loaded};
use serde_json::json;
use std::sync::Arc;

#[test]
fn embeddings_mrl_and_multimodal() {
    let slot = loaded(&Arc::new(MockGenerator::default()), true);
    let mrl = json!({"input": "abc", "dimensions": 2, "encoding_format": "base64"});
    let (status, got) = json(&slot, "/v1/embeddings", Some(mrl));
    assert_eq!(status, 200);
    let raw =
        tessera_http::base64_decode_any(got["data"][0]["embedding"].as_str().unwrap()).unwrap();
    assert_eq!(raw.len(), 8);
    let ids = json!({"input": [1, 2, 3]});
    assert_eq!(json(&slot, "/v1/embeddings", Some(ids)).0, 200);
    let png_b64 = crate::base64(b"imgbytes");
    let mm = json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_b64}")}}, {"type": "text", "text": "hi"}]}], "dimensions": 3});
    let (status, got) = json(&slot, "/v1/embeddings", Some(mm));
    assert_eq!(status, 200);
    assert_eq!(got["data"][0]["embedding"].as_array().unwrap().len(), 3);
    let bad_dim = json!({"input": "a", "dimensions": 0});
    assert_eq!(json(&slot, "/v1/embeddings", Some(bad_dim)).0, 400);
    let bad_fmt = json!({"input": "a", "encoding_format": "int8"});
    assert_eq!(json(&slot, "/v1/embeddings", Some(bad_fmt)).0, 400);
}

#[test]
fn embeddings_error_codes() {
    use tessera_tasks::api::{Embed, Embedded, OverBudget, Refused};
    struct FailEmbed;
    impl Embed for FailEmbed {
        fn embed(&self, texts: &[String]) -> Result<Embedded, tessera_tasks::Error> {
            match texts[0].as_str() {
                "oom" => Err(OverBudget("over budget".into()).into()),
                "bad" => Err(Refused("too long".into(), "input").into()),
                _ => Err("kernel error".into()),
            }
        }
    }
    let slot = crate::mocks::loaded_as(&Arc::new(MockGenerator::default()), |m| {
        m.embed = Some(Arc::new(FailEmbed));
    });
    let (s, g) = json(&slot, "/v1/embeddings", Some(json!({"input": "oom"})));
    assert_eq!(s, 503);
    assert_eq!(g["error"]["type"], "ServiceUnavailableError");
    let (s, g) = json(&slot, "/v1/embeddings", Some(json!({"input": "bad"})));
    assert_eq!(s, 400);
    assert_eq!(g["error"]["param"], "input");
    let (s, g) = json(&slot, "/v1/embeddings", Some(json!({"input": "err"})));
    assert_eq!(s, 500);
    assert_eq!(g["error"]["type"], "InternalServerError");
}
