//! Allocation-free u32 loop-wrap boundary tests.

use crate::mxfp8_k32::{MAX_K, MAX_M, MAX_N, check_bounds};

#[test]
fn mxfp8_k32_rejects_wrap() {
    assert!(check_bounds(0, 16, 32, 1).is_none());
    assert!(check_bounds(1, 0, 32, 1).is_none());
    assert!(check_bounds(1, 16, 0, 1).is_none());
    assert!(check_bounds(1, 16, 32, 0).is_none());
    assert!(check_bounds(1, 16, 32, 9).is_none());
    assert!(check_bounds(1, 24, 32, 1).is_none());
    assert!(check_bounds(1, 16, 48, 1).is_none());
    assert!(check_bounds(MAX_M + 1, 16, 32, 1).is_none());
    assert!(check_bounds(1, MAX_N + 1, 32, 1).is_none());
    assert!(check_bounds(1, 16, MAX_K + 1, 1).is_none());
    assert!(check_bounds(1, 0x4000_0000, 32, 4).is_none());
    assert!(check_bounds(1, 2560, 320, 4).is_some());
    assert!(check_bounds(2048, 2560, 320, 1).is_some());
    assert!(crate::check_grid(tessera_lower::Shape::grid((1, 65535), 256)).is_some());
    assert!(crate::check_grid(tessera_lower::Shape::grid((1, 65536), 256)).is_none());
    assert!(crate::check_grid(tessera_lower::Shape::grid((65538, 65535), 256)).is_none());
}

#[test]
fn knobs_and_bounds() {
    use tessera_device::Backend;
    use tessera_kernel_registry::module::bare_bounds;
    assert!(tessera_lower::knob_faults().is_empty());
    assert!(tessera_lower::knobs().iter().all(|k| k.least < k.most));
    let srcs = [
        crate::mxfp8_prefill::BF16_N256_SRC,
        crate::mxfp8_decode::SRC,
        crate::mxfp8_k32::SRC,
        crate::mxfp8_prefill::SRC,
        crate::mxfp8_prefill::WS128_SRC,
        crate::mxfp8_narrow::SRC,
        crate::q8_narrow::SRC,
    ];
    assert!(srcs.into_iter().all(|s| bare_bounds(s, Backend::Cuda) == 0));
    let mut kn = tessera_lower::Knobs::default();
    let bad = [
        ("cuda_mxfp8_decode:evict", 3),
        ("cuda_mxfp8_decode:max_multi", 1),
        ("mxfp8_multi:max_multi", 5),
        ("cuda_mm_mxfp8_prefill:mm128_min_blocks", 3),
        ("mxfp8_narrow:min_narrow_k", 128),
        ("mxfp8_k32:str_min", 10),
        ("mxfp8_k32:m16_min", 9),
        ("mxfp8_k32:tc_min", 3),
        ("mxfp8_k32:n16_min", 7),
        ("mxfp8_k32:m128_min_rows", 32),
        ("mxfp8_k32:hc4_n16_max_m", 65),
    ];
    assert!(bad.into_iter().all(|(k, v)| kn.set(k, v).is_err()));
}

#[test]
fn mxfp8_decode_rejects_wrap() {
    use crate::mxfp8_decode as dec;
    assert!(dec::check_bounds(0, 2048, 2048).is_none());
    assert!(dec::check_bounds(dec::MAX_M + 1, 2048, 2048).is_none());
    assert!(dec::check_bounds(1, dec::MAX_N + 1, 2048).is_none());
    assert!(dec::check_bounds(1, 2048, dec::MAX_K + 1).is_none());
    assert!(dec::check_bounds(4, 2048, 8192).is_some());
    assert!(dec::check_bounds(4, 7168, 576).is_some());
    assert!(dec::check_bounds(4, 7168, 608).is_some());
    assert!(dec::check_bounds(4, 7168, 896).is_some());
    assert!(dec::check_bounds(1, 256, 320).is_none());
    assert!(dec::check_bounds(1, 7168, 540).is_none());
}

#[test]
fn mxfp8_multi_bounds() {
    use crate::mxfp8_prefill::{MAX_K, MAX_N, check_bounds as pf_bounds, check_multi_bounds};
    assert!(check_multi_bounds(2048, &[2048, 256, 256], 8192, 1).is_some());
    assert!(check_multi_bounds(128, &[2048, 256, 256], 8192, 5).is_some());
    assert!(check_multi_bounds(256, &[512, 512], 576, 1).is_some());
    assert!(check_multi_bounds(256, &[512, 512], 608, 1).is_some());
    assert!(pf_bounds(128, 128, 32, 1).is_some());
    assert!(pf_bounds(128, 128, MAX_K, 1).is_some());
    assert!(pf_bounds(128, 128, MAX_K + 32, 1).is_none());
    assert!(pf_bounds(128, 128, 48, 1).is_none());
    assert!(pf_bounds(128, 128, 32, 2).is_none());
    assert!(pf_bounds(2_097_024, 128, 576, 1).is_some());
    assert!(pf_bounds(2_097_025, 128, 576, 1).is_none());
    assert!(check_multi_bounds(0, &[256, 256], 512, 1).is_none());
    assert!(check_multi_bounds(128, &[120, 256], 512, 1).is_none());
    assert!(check_multi_bounds(128, &[MAX_N, 128], 512, 1).is_none());
    assert!(check_multi_bounds(128, &[256, 256], 512, 0).is_none());
}
