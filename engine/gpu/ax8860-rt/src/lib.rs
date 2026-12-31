//! Shared AX8860P NPU driver and CMM allocator.

#[cfg(feature = "ax8860")]
pub mod driver;
#[cfg(feature = "ax8860")]
pub mod session;

#[cfg(all(test, feature = "ax8860"))]
mod driver_test;
#[cfg(all(test, feature = "ax8860"))]
mod session_test;
