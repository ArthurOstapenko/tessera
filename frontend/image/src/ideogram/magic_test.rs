use super::magic::*;

#[test]
fn reorders_element_keys() {
    let raw = "```json\n{\"aspect_ratio\":\"1:1\",\"compositional_deconstruction\":{\"background\":\"blue\",\"elements\":[{\"desc\":\"sign\",\"text\":\"ПРИВІТ\",\"bbox\":[0,0,100,100],\"type\":\"text\"}]}}\n```";
    let got = parse_t2i_caption(raw, true).unwrap();
    assert_eq!(
        got,
        r#"{"compositional_deconstruction":{"background":"blue","elements":[{"type":"text","text":"ПРИВІТ","desc":"sign"}]}}"#
    );
}

#[test]
fn clamps_lowest_terms_aspect() {
    assert_eq!(lowest_terms_aspect(1920, 1080).unwrap(), "16:9");
    assert_eq!(lowest_terms_aspect(7000, 1000).unwrap(), "6:1");
    assert_eq!(lowest_terms_aspect(100, 900).unwrap(), "1:6");
}

#[test]
fn caption_schema_matches_verifier() {
    use super::verifier::CaptionVerifier;
    use tessera_tasks::api::Format;

    let Format::Schema(schema) = caption_schema() else {
        panic!("expected Format::Schema for caption_schema");
    };
    let req = schema["required"].as_array().unwrap();
    assert_eq!(req.len(), 3);
    assert_eq!(req[0], "aspect_ratio");
    assert_eq!(req[1], "high_level_description");
    assert_eq!(req[2], "compositional_deconstruction");

    let sample = r#"{"aspect_ratio":"16:9","high_level_description":"A studio mug.","compositional_deconstruction":{"background":"Warm desk.","elements":[{"type":"obj","desc":"Ceramic mug"},{"type":"text","text":"КИЇВ","desc":"Embossed text"}]}}"#;
    let cleaned = parse_t2i_caption(sample, true).unwrap();
    let warnings = CaptionVerifier.verify_raw(&cleaned);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
}
