use super::schema::{ArgType, arg_types};
use serde_json::json;

#[test]
fn nested_any_of_hint() {
    let mut prop = json!({ "type": "string" });
    for _ in 0..40 {
        prop = json!({ "anyOf": [prop] });
    }
    let tool = json!({ "name": "f", "parameters": { "properties": { "x": prop } } });
    assert_eq!(arg_types(&[tool])["f"]["x"], ArgType::String);
}

#[test]
fn ref_chain_hint() {
    let mut defs = json!({ "d0": { "type": "string" } });
    for i in 1..20_000 {
        let next = json!({ "$ref": format!("#/$defs/d{}", i - 1) });
        defs[format!("d{i}")] = json!({ "anyOf": [next, next] });
    }
    let props = json!({ "x": { "$ref": "#/$defs/d19999" } });
    let tool = json!({ "name": "f", "parameters": { "$defs": defs, "properties": props } });
    assert_eq!(arg_types(&[tool])["f"].get("x"), Some(&ArgType::String));
}
