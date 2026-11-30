use super::guards::reads;
use crate::Backend;

const TEXT: &str = "\
// A_NOTE is in a comment.
#if defined(TESSERA_CUDA) && A_MIN > 0
int bound = A_MIN;
#elif defined(__ARCH__)
int bound = A_ARCH;
#else
int bound = A_REST;
#endif
#ifdef TESSERA_HIP
int wave = A_WAVE;
#else
int wave = A_WARP;
#endif
#if !defined(TESSERA_HIP) || (A_GROUPED && defined(TESSERA_HIP))
int both = A_BOTH;
#endif
int all = A_ALL + A_ALL_MORE;
";

#[test]
fn backend_arms_decide_reads() {
    let cases = [
        ("A_NOTE", false, false),
        ("A_MIN", true, false),
        ("A_ARCH", true, true),
        ("A_REST", true, true),
        ("A_WAVE", false, true),
        ("A_WARP", true, false),
        ("A_GROUPED", false, true),
        ("A_BOTH", true, true),
        ("A_ALL", true, true),
        ("A_AL", false, false),
    ];
    for (name, cuda, rocm) in cases {
        assert_eq!(reads(TEXT, Backend::Cuda, name), cuda, "{name} on CUDA");
        assert_eq!(reads(TEXT, Backend::Rocm, name), rocm, "{name} on ROCm");
    }
}
