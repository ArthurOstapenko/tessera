use crate::mocks::{MockGenerator, json, loaded, loaded_as, refused};
use serde_json::json;
use std::sync::Arc;
use tessera_tasks::Error;
use tessera_tasks::api::{GenerateImage, Image, Refused, Sizes};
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
    fn generate(&self, _: &str, _: usize, _: u32, _: [usize; 2]) -> Result<Vec<Image>, Error> {
        Err(Box::new(Refused("too long".into(), "prompt")))
    }
}
#[test]
fn pictures() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    for size in ["4x4", "8x4", "4x8", "16x4"] {
        let body = json!({"prompt": "a duck", "n": 2, "size": size, "seed": 7});
        let (status, got) = json(&slot, "/v1/images/generations", Some(body));
        assert_eq!((status, got["data"].as_array().unwrap().len()), (200, 2));
        // The PNG signature, in base64.
        let b64 = got["data"][1]["b64_json"].as_str().unwrap();
        assert!(b64.starts_with("iVBORw0KGgo"));
    }
    let gen_refused = |s, body, key| refused(s, "/v1/images/generations", body, key);
    for (k, v) in [
        ("size", json!("5x4")),
        ("size", json!("10x8")),
        ("size", json!("18x2")),
        ("size", json!("wide")),
        ("n", json!(11)),
        ("response_format", json!("url")),
    ] {
        gen_refused(&slot, json!({"prompt": "a", k: v}), k);
    }
    let bad = loaded_as(&Arc::new(MockGenerator::default()), |m| {
        m.image = Some(Arc::new(Refusing));
        m.strict = false;
    });
    gen_refused(&bad, json!({"prompt": "x", "size": "4x2"}), "size");
    gen_refused(&bad, json!({"prompt": "x"}), "prompt");

    let png = Image {
        width: 2,
        height: 2,
        rgba: vec![
            255, 0, 0, 128, 0, 255, 0, 255, 0, 0, 255, 0, 255, 255, 255, 255,
        ],
    }
    .png()
    .unwrap();
    let uri = format!("data:image/png;base64,{}", crate::images::base64(&png));
    let edit_refused = |body, key| refused(&slot, "/v1/images/edits", body, key);
    edit_refused(json!({"prompt": "a", "image": [], "size": "4x4"}), "image");
    edit_refused(
        json!({"prompt": "a", "image": &uri, "noise_strength": 1.5}),
        "noise_strength",
    );
    edit_refused(
        json!({"prompt": "a", "image": {"image": &uri, "strength": 2.0}}),
        "image",
    );
}
