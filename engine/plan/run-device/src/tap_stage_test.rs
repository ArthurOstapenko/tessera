//! Unit tests for allocation OOM matching.

use crate::tap_stage::is_alloc_oom;

/// A non-string error to check the `Display` receiver.
struct Boom(&'static str);

impl std::fmt::Display for Boom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

#[test]
fn oom_detects_l0() {
    // Level Zero names and hex codes both read as OOM.
    for msg in [
        "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY",
        "ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY",
        "zeMemAllocDevice returned 0x70000003",
        "zeCommandListCreate returned 0x70000002",
    ] {
        assert!(is_alloc_oom(&msg), "{msg}");
    }
    // DEVICE_LOST must not retry.
    assert!(!is_alloc_oom(&"zeCommandListCreate returned 0x70000001"));
}

#[test]
fn oom_detects_non_l0() {
    // CUDA, ROCm, Metal, and generic allocator text read as OOM.
    for msg in [
        "cuda: CUDA driver error 2: out of memory",
        "cuda: cuMemAllocAsync returned CU_ERROR_OUT_OF_MEMORY",
        "hip runtime: hipErrorOutOfMemory while binding step 3",
        "metal: kMTLCommandBufferErrorOutOfMemory on commit",
        "gpu error: buffer allocation exceeded the device limit",
        "OUT_OF_MEMORY staging taps for slot 7",
    ] {
        assert!(is_alloc_oom(&msg), "{msg}");
    }
    // Any `Display`-able error routes through the same matcher.
    let driver = tessera_gpukit::Error::Cuda("cuMemAllocAsync: out of memory".into());
    assert!(is_alloc_oom(&driver));
    assert!(is_alloc_oom(&Boom("OutOfMemory from scratch pool")));
}

#[test]
fn oom_rejects_other_faults() {
    // Graphs and scratch fall when an allocation runs dry.
    for msg in [
        "cuda: invalid device function",
        "cuda: an illegal memory access was encountered",
        "gpu error: buffer too small for kernel args",
        "hip runtime: hipErrorInvalidValue",
        "metal: command buffer was cancelled",
        "out of bounds index in slot 4",
        "ZE_RESULT_ERROR_INVALID_NATIVE_BINARY",
    ] {
        assert!(!is_alloc_oom(&msg), "{msg}");
    }
    assert!(!is_alloc_oom(&Boom("scratch plan mismatch")));
}
