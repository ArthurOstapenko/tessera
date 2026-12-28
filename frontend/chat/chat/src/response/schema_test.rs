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
