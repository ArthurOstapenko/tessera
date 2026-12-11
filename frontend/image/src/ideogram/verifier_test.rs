use super::verifier::*;

#[test]
fn verifies_captions() {
    let v = CaptionVerifier;
    let ok_t2i = r##"{"high_level_description":"Київ уранці","style_description":{"aesthetics":"clean","lighting":"warm","photo":"35mm","medium":"photo","color_palette":["#FFAA00"]},"compositional_deconstruction":{"background":"sky","elements":[{"type":"text","bbox":[10,20,100,300],"text":"КИЇВ","desc":"bold letters"}]}}"##;
    assert_eq!(v.verify_raw(ok_t2i), Vec::<String>::new());

    let ok_i2i = r#"{"instruction_caption":{"high_level_instruction":"Swap mug color","content_change_instructions":[{"type":"color","desc":"Make mug blue"}],"content_that_stay_the_same":[],"style_change_instructions":[],"style_that_stay_the_same":[{"type":"lighting","desc":"Keep daylight"}]}}"#;
    assert_eq!(v.verify_raw(ok_i2i), Vec::<String>::new());

    // Escaped non-ASCII triggers ensure_ascii warning.
    let escaped = r#"{"compositional_deconstruction":{"background":"\u041a\u0438\u0457\u0432","elements":[]}}"#;
    assert!(!v.verify_raw(escaped).is_empty());

    let literal = r#"{"compositional_deconstruction":{"background":"\\u041a","elements":[]}}"#;
    assert!(v.verify_raw(literal).is_empty());
    let bad = r#"{"compositional_deconstruction":{"background":"sky","elements":[{"type":"text","text":42,"desc":null},{"type":"obj","desc":[]}]}}"#;
    assert_eq!(v.verify_raw(bad).len(), 3);

    // Wrong element key order triggers warning.
    let bad_order = r#"{"compositional_deconstruction":{"background":"sky","elements":[{"type":"text","desc":"bold","text":"HI"}]}}"#;
    assert!(!v.verify_raw(bad_order).is_empty());
}
