use super::http::parse_json_edit;
use serde_json::{Value, json};
use tessera_http::{Body, Response};
use tessera_tasks::api::Sizes;

const SIZES: Sizes = Sizes {
    step: 16,
    largest: 1024,
    default: 1024,
};

fn edit(body: Value) -> Result<tessera_tasks::api::ImageRequest, String> {
    let bytes = body.to_string().into_bytes();
    parse_json_edit(&bytes, SIZES, true).map_err(|r: Response| match r.body {
        Body::Full { bytes, .. } => {
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            v["error"]["message"].as_str().unwrap().to_string()
        }
        _ => panic!("JSON error body"),
    })
}

#[test]
fn json_edit_batches() {
    let (a, b) = ("data:image/png;base64,AAAA", "data:image/png;base64,AQID");
    let req = edit(json!({"prompt": ["one", "two", "three"],
        "images": [[{"image_url": a}], [], [b, {"image_url": a}]]}))
    .unwrap();
    assert_eq!(
        (req.prompt.as_str(), req.references.clone()),
        ("one", vec![vec![0, 0, 0]])
    );
    let batch = vec![
        ("two".to_string(), vec![]),
        ("three".to_string(), vec![vec![1, 2, 3], vec![0, 0, 0]]),
    ];
    assert_eq!(req.batch, batch);
    let one = edit(json!({"prompt": "p", "images": [{"image_url": a}]})).unwrap();
    assert!(one.batch.is_empty() && one.references.len() == 1);
    let refused = [
        (
            json!({"prompt": "p", "images": [{"file_id": "file-1"}]}),
            "Files API",
        ),
        (
            json!({"prompt": "p", "image": {"file_id": "f", "image_url": a}}),
            "exactly one",
        ),
        (
            json!({"prompt": ["p", "q"], "images": [a, b]}),
            "one image list per prompt",
        ),
        (
            json!({"prompt": ["p", "q"], "images": [[], []]}),
            "at least one",
        ),
        (json!({"prompt": [], "images": [[]]}), "list is empty"),
    ];
    for (body, want) in refused {
        let err = edit(body.clone()).unwrap_err();
        assert!(err.contains(want), "{body}: {err}");
    }
}
