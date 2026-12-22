//! A loaded driver does not imply a visible CUDA device.
use tessera_gpukit::testing::gpu_required;
use tessera_lower::{Backend, Device, Settings};

pub fn visible(s: &Settings) -> bool {
    let visible = !Device::guess(s).platform.arch.is_empty();
    assert!(
        visible || !gpu_required(Backend::Cuda),
        "CUDA required but no device visible"
    );
    visible
}
