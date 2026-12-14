use super::verifier::*;

/// Verdicts match `caption_verifier.py`, except where noted.
#[test]
fn verifies_captions() {
    let accepted = [
        r##"{"high_level_description":"Київ уранці","style_description":{"aesthetics":"clean","lighting":"warm","photo":"35mm","medium":"photo","color_palette":["#FFAA00"]},"compositional_deconstruction":{"background":"sky","elements":[{"type":"text","bbox":[10,20,100,300],"text":"КИЇВ","desc":"bold letters"}]}}"##,
        r#"{"instruction_caption":{"high_level_instruction":"Swap mug color","content_change_instructions":[{"type":"color","desc":"Make mug blue"}],"content_that_stay_the_same":[],"style_change_instructions":[],"style_that_stay_the_same":[{"type":"lighting","desc":"Keep daylight"}]}}"#,
        // The reference regex flags `\\u041a` as an escape.
        r#"{"compositional_deconstruction":{"background":"\\u041a","elements":[]}}"#,
        r#"{"compositional_deconstruction":{"background":"sky","elements":[{"type":"text","text":42,"desc":null},{"type":"obj","desc":[]}]}}"#,
        r#"{"compositional_deconstruction":{"background":"sky","elements":[{"type":"obj","bbox":[true,0,1,1],"desc":"x"}]}}"#,
    ];
    // Escaped non-ASCII text, and a wrong element key order.
    let flagged = [
        r#"{"compositional_deconstruction":{"background":"\u041a\u0438\u0457\u0432","elements":[]}}"#,
        r#"{"compositional_deconstruction":{"background":"sky","elements":[{"type":"text","desc":"bold","text":"HI"}]}}"#,
    ];
    for raw in accepted.iter().chain(&flagged) {
        let issues = CaptionVerifier.verify_raw(raw);
        assert!(
            issues.is_empty() == accepted.contains(raw),
            "{raw}: {issues:?}"
        );
    }
}
