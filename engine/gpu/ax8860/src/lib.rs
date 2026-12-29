//! AX8860P NPU codebooks, LUT helpers, dispatch planner, and EXLR8 transcoders.

#[cfg_attr(not(all(feature = "ax8860", target_os = "linux")), allow(dead_code))]
mod bpe;
#[cfg(test)]
mod bpe_test;
#[cfg_attr(not(test), allow(dead_code))]
mod codebooks;
#[cfg(test)]
mod codebooks_test;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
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
pub mod runner;
#[cfg_attr(not(all(feature = "ax8860", target_os = "linux")), allow(dead_code))]
mod selector;
#[cfg(feature = "ax8860")]
pub mod serve;
#[cfg(feature = "ax8860")]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod stage;
#[allow(dead_code)]
pub mod transcode;
#[cfg(test)]
mod transcode_test;
