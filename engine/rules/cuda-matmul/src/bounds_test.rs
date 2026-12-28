//! Allocation-free u32 loop-wrap boundary tests.

use crate::{mxfp8_gemv as r2, mxint8_soa as soa};

#[test]
fn linear_rejects_wrap() {
    for (n, k) in [
        (0, 2048),
        (2048, 0),
        (2048, 128),
        (r2::MAX_N + 1, 2048),
        (1usize << 32, 2048),
        (2048, r2::MAX_K + 1),
        (2048, 1usize << 32),
    ] {
        assert!(r2::check_bounds(n, k).is_none());
    }
    assert!(r2::check_bounds(8192, 8192).is_some());
    assert!(soa::check_bounds(0, 2048, 320).is_none());
    assert!(soa::check_bounds(5, 2048, 320).is_none());
    assert!(soa::check_bounds(3, 4096, 32).is_none());
    assert!(soa::check_bounds(3, 4096, 320).is_some());
    assert!(soa::check_bounds(3, 2560, 4096).is_some());
    let bare = tessera_lower::module::bare_bounds(soa::SRC, tessera_device::Backend::Cuda);
    assert_eq!(bare, 0);
    let mut kn = tessera_lower::Knobs::default();
    assert!(kn.set("cuda_mxint8_soa:evict", 3).is_err());
    assert!(kn.set("cuda_mm_bf16_n256:red_min_blocks", 7).is_err());
}

#[test]
fn bf16_n256_bounds() {
    use crate::bf16_n256 as b;
    let check = |m, n, k, ks| b::check_bounds(m, n, k, ks, b::MIN_ROWS, b::MIN_N, b::MAX_N_TILE);
    let sk = |m, n, k| b::pick_sk(m, n, k, b::TARGET_GROUPS);
    for (m, n, k, ks) in [
        (255, 256, 256, 1),
        (256, 128, 256, 1),
        (256, 272, 256, 1),
        (256, 152, 256, 1),
        (256, 256, 16, 1),
        (256, 256, 256, 0),
        (b::MAX_M + 1, 256, 256, 1),
        (256, 256, b::MAX_K + 1, 1),
        (1usize << 30, 256, 256, 4),
        (256, 256, 1usize << 31, 64),
    ] {
        assert!(check(m, n, k, ks).is_none());
    }
    for (m, n, k, ks) in [
        (2048, 256, 8192, 3),
        (2304, 256, 6144, 2),
        (3584, 256, 6144, 1),
        (1536, 256, 8192, 4),
        (512, 256, 8192, 12),
    ] {
        assert!(check(m, n, k, ks).is_some() && sk(m, n, k) == ks);
    }
    assert_eq!((sk(6144, 256, 8192), sk(2048, 256, 64)), (1, 1));
    assert_eq!(b::pick_sk_for(2048, 256, 8192, 80), 5);
    assert_eq!(b::pick_sk_for(2048, 256, 8192, 128), 8);
}
