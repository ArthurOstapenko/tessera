//! AX8860P NPU native compiler, codebooks, LUT helpers, and async runtime.

#[cfg_attr(not(test), allow(dead_code))]
mod codebooks;
#[cfg(test)]
mod codebooks_test;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
#[allow(dead_code)]
mod interpreter;
#[cfg_attr(not(test), allow(dead_code))]
mod lut;
#[cfg(test)]
mod lut_test;
#[allow(dead_code)]
pub mod native;
#[cfg(feature = "ax8860")]
#[allow(dead_code)]
mod plan;
#[cfg(all(test, feature = "ax8860"))]
mod plan_test;
#[cfg(feature = "ax8860")]
#[allow(dead_code)]
mod runner;
#[allow(dead_code)]
pub mod transcode;
#[cfg(test)]
mod transcode_test;
