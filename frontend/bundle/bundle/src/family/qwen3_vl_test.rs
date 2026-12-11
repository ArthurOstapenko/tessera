//! Magic Prompt repack form and chat pixel tests.
use super::qwen3_vl::{chat_pixels, magic_forms};

#[test]
fn keeps_bf16_head() {
    let int4 = Some("int4_g32");
    assert_eq!(magic_forms(int4, Some("bf16")), (int4, Some("bf16")));
    assert_eq!(magic_forms(int4, Some("mxfp8")), (int4, Some("mxfp8")));
    assert_eq!(magic_forms(Some("bf16"), Some("bf16")), (None, None));
    assert_eq!(
        magic_forms(Some("bf16"), Some("mxfp8")),
        (None, Some("mxfp8"))
    );
}

/// Chat images shrink to the merged-token cap instead of failing.
#[test]
fn chat_pixels_capped() {
    let dir = tessera_testkit::scratch(&format!("{}-qwen3-vl-pixels", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    assert_eq!(chat_pixels(&dir, 32), (65_536, 4_096 * 1024, 4_096));
    let config = r#"{"size": {"shortest_edge": 4096, "longest_edge": 1000000}}"#;
    std::fs::write(dir.join("preprocessor_config.json"), config).unwrap();
    assert_eq!(chat_pixels(&dir, 32), (4_096, 976 * 1024, 976));
    std::fs::remove_dir_all(dir).unwrap();
}
