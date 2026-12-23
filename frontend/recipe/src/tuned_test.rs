use crate::{Recipe, TunedScope, tuned_overlay, tuned_toml, v2};
use serde_json::{Map, Value, json};
use std::path::Path;

const BASE: &str = "# head\nname = \"t\"\n\n[weights]\nhf = \"a/b\"\n\n[lower]\n# keep me\ncompute = \"bf16\"\n\n[serve]\nkv_dtype = \"fp8\"\nslots = 4\n";

#[test]
fn keeps_layout() {
    let lower = json!({"shape": [["argmax:parts", 4], ["batch:rows", 64]], "favor": "r", "launch": {"graphs": true, "pdl": false}});
    let text = tuned_toml(
        Some(BASE),
        &json!({"lower": lower, "serve": {"kv_dtype": "bf16"}}),
    )
    .unwrap();
    assert!(
        text.starts_with("# head\nname = \"t\"\n\n[weights]"),
        "{text}"
    );
    assert!(text.contains("# keep me\ncompute = \"bf16\""), "{text}");
    assert!(
        text.contains("shape = [\n  [\"argmax:parts\", 4],\n  [\"batch:rows\", 64],\n]"),
        "{text}"
    );
    assert!(text.contains("kv_dtype = \"bf16\"\nslots = 4"), "{text}");
    let got = Recipe::parse(&text, Path::new("r.toml"))
        .unwrap()
        .lower
        .unwrap();
    assert_eq!(
        (got.favor.as_deref(), got.shape.get("argmax", "parts")),
        (Some("r"), Some(4))
    );
    assert!(!got.launch.pdl);
    let gone = tuned_toml(Some(BASE), &json!({"lower": {"compute": null}})).unwrap();
    assert!(!gone.contains("compute = "), "{gone}");
    let bad = json!({"shape": [["argmax:nope", 4]]});
    assert!(tuned_toml(Some(BASE), &json!({"lower": bad})).is_err());
}

fn at<'a>(variant: Option<&'a str>, stated: &'a Map<String, Value>) -> TunedScope<'a> {
    TunedScope {
        model: "Demo_LLM",
        backend: "cuda",
        nodes: 1,
        arch: "sm_120a",
        variant,
        stated,
    }
}

fn favor(overlay: &str, arch: &str) -> Option<String> {
    let dir = tessera_testkit::scratch(&format!("tuned-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let variants = json!([{"name": "k4", "default": true, "weights": {"hf": "a/b"}, "serve": {"served_model_name": "Served"}}]);
    let model = json!({"schema": "2.0.1", "kind": "model", "model": {"id": "demo-llm"}, "variants": variants});
    std::fs::write(dir.join("model.json"), model.to_string()).unwrap();
    std::fs::write(dir.join("o.json"), overlay).unwrap();
    let bundle = v2::open_local(&dir).unwrap().unwrap();
    let extra = v2::load_overlay(dir.join("o.json").to_str().unwrap(), None, None).unwrap();
    let spec = v2::Synthetic {
        backend: "cuda".into(),
        device_arch: arch.into(),
        memory_gib: 32.0,
        ..Default::default()
    };
    let machine = v2::synthetic_machine(&spec).unwrap();
    let out = v2::resolve(&bundle, &[extra], &machine, &v2::Ask::default()).unwrap();
    out.recipe.unwrap().lower?.favor
}

#[test]
fn overlay() {
    let none = Map::new();
    let patch =
        |f: &str| json!({"lower": {"favor": f}, "serve": {"kv_dtype": "bf16"}, "draft": {}});
    let one = tuned_overlay(None, &at(Some("k4"), &none), &patch("r"), "n").unwrap();
    assert_eq!(favor(&one, "sm_120a").as_deref(), Some("r"));
    assert_eq!(favor(&one, "sm_90"), None);
    let two = tuned_overlay(Some(&one), &at(Some("k8"), &none), &patch("s"), "n").unwrap();
    let three = tuned_overlay(Some(&two), &at(Some("k4"), &none), &patch("q"), "n").unwrap();
    let doc: Value = serde_json::from_str(&three).unwrap();
    let scoped = &doc["overlays"]["cuda"]["overlays"]["sm_120a"]["scoped"];
    assert!(scoped.as_array().unwrap().len() == 2 && scoped[1].get("draft").is_none());
    assert_eq!(favor(&three, "sm_120a").as_deref(), Some("q"));

    let stated =
        json!({"kv_cache_tokens": 8192, "slots": 2, "max_model_len": 4096, "kv_dtype": "fp8"});
    let pool = tuned_overlay(
        None,
        &at(None, stated.as_object().unwrap()),
        &patch("r"),
        "n",
    )
    .unwrap();
    let doc: Value = serde_json::from_str(&pool).unwrap();
    let serve = &doc["overlays"]["cuda"]["overlays"]["sm_120a"]["scoped"][0]["serve"];
    assert_eq!(
        (&serve["slots"], &serve["max_model_len"]),
        (&json!(2), &json!(4096))
    );
}
