//! Magic Prompt repack form tests.
use super::qwen3_vl::magic_forms;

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
