//! CUDA NVFP4, MXINT8 SoA, BF16 N=256 and ReLU^2 GEMV rules.

mod bf16_n256;
#[cfg(test)]
mod bounds_test;
mod mxfp8_gemv;
mod mxint8_soa;
mod nvfp4;

use tessera_device::module_text as kernel_text;
