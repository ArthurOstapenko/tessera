use super::{home, in_src, stem};

#[test]
fn splits_either_separator() {
    for file in [
        "engine/rules/kernels/src/topk.rs",
        r"engine\rules\kernels\src\topk.rs",
        "kernels/src/topk.rs",
    ] {
        assert_eq!(home(file), "kernels");
        assert_eq!(stem(file), "topk");
        assert!(in_src(file));
    }
    assert!(!in_src("kernels/src/norm/mean.rs"));
}
