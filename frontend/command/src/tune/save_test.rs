use super::tune_test::Mock;
use super::{Save, save_recipe};
use serde_json::{Value, json};

#[test]
fn save_overlay_or_toml() {
    let tmp = |n: &str| tessera_testkit::scratch(&format!("tune-save-{}-{n}", std::process::id()));
    let body = json!({"shape": [["argmax:parts", 4]]});
    let (overlay, toml) = (tmp("o.json"), tmp("r.toml"));
    let mut save = Save {
        output: Some(overlay.clone()),
        variant: Some("k4".into()),
        ..Save::default()
    };
    save_recipe(&body, &save, &*Mock::of(0)).unwrap();
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&overlay).unwrap()).unwrap();
    let entry = &doc["overlays"]["cuda"]["overlays"]["sm_120a"]["scoped"][0];
    assert!(doc["model_id"] == "toy" && entry["for"] == json!({"nodes": 1, "variant": "k4"}));
    assert_eq!(entry["lower"]["shape"], json!([["argmax:parts", 4]]));

    // The recipe id beats the served name.
    let (second, mut named) = (tmp("n.json"), save.clone());
    (named.output, named.model) = (Some(second.clone()), Some("demo-llm".into()));
    save_recipe(&body, &named, &*Mock::of(5)).unwrap();
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(&second).unwrap()).unwrap();
    let scoped = &doc["overlays"]["cuda"]["overlays"]["sm_120a"]["scoped"];
    assert!(doc["model_id"] == "demo-llm" && scoped[0]["for"]["nodes"] == 2);

    // `.toml` stays a recipe, and needs nothing from the server.
    save.output = Some(toml.clone());
    std::fs::write(&toml, "name = \"t\"\n\n[weights]\nhf = \"a/b\"\n").unwrap();
    save_recipe(&body, &save, &*Mock::of(8)).unwrap();
    let text = std::fs::read_to_string(&toml).unwrap();
    assert!(
        text.starts_with("name = \"t\"") && text.contains("[lower]\nshape = ["),
        "{text}"
    );
}
