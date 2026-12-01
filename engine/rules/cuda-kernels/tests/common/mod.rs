//! Helpers the kernel tests share.

use tessera_lower::Device;

/// `dev` with each `kernel:knob=value` of `knobs`.
pub fn tuned(dev: &Device, knobs: &[&str]) -> Device {
    let mut dev = dev.clone();
    for knob in knobs {
        dev.knobs.parse(knob).unwrap();
    }
    dev
}
