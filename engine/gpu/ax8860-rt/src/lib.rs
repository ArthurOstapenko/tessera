//! Shared AX8860P NPU driver and CMM allocator.

#[cfg(feature = "ax8860")]
pub mod driver;

#[cfg(all(test, feature = "ax8860"))]
mod driver_test;
