use crate::images::base64;
use crate::mocks::{MockGenerator, json, loaded};
use serde_json::json;
use std::sync::Arc;

#[test]
fn pictures() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let body = json!({"prompt": "a duck", "n": 2, "size": "4x4", "seed": 7});
    let (status, got) = json(&slot, "/v1/images/generations", Some(body));
    assert_eq!((status, got["data"].as_array().unwrap().len()), (200, 2));
    // The PNG signature, in base64.
    assert!(
        got["data"][1]["b64_json"]
            .as_str()
            .unwrap()
            .starts_with("iVBORw0KGgo")
    );
    for (field, value) in [
        ("size", json!("4x2")),
        ("n", json!(11)),
        ("response_format", json!("url")),
    ] {
        let body = json!({"prompt": "a", field: value});
        let (status, got) = json(&slot, "/v1/images/generations", Some(body));
        assert_eq!((status, got["error"]["param"].as_str()), (400, Some(field)));
    }
}

#[test]
fn base64_matches_rfc() {
    for (raw, want) in [
        (&b""[..], ""),
        (b"f", "Zg=="),
        (b"fo", "Zm8="),
        (b"foo", "Zm9v"),
        (b"foob", "Zm9vYg=="),
        (b"fooba", "Zm9vYmE="),
        (b"foobar", "Zm9vYmFy"),
    ] {
        assert_eq!(base64(raw), want);
    }
    let big: Vec<u8> = (0..100).map(|i| (i * 37 + 13) as u8).collect();
    let encoded = base64(&big);
    assert_eq!(encoded.len(), 136);
    assert!(encoded.ends_with("=="));
    assert!(encoded.is_ascii());
}

#[test]
fn chat_image_url_parts() {
    let b64 = crate::base64(b"pngdata");
    let raw = serde_json::json!([
        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}},
        {"type": "text", "text": "describe"},
    ]);
    let parts: Vec<crate::images::ChatPart> = serde_json::from_value(raw).unwrap();
    let (content, mp, imgs) = crate::images::decode_chat_parts(parts).unwrap();
    assert!(content.is_none());
    assert_eq!(mp.unwrap().len(), 2);
    assert_eq!(imgs, vec![b"pngdata".to_vec()]);
}
