//! CUDA and ROCm multi-Householder delta kernels and rules.

mod delta_hh;
mod delta_hh_co;

use tessera_device::module_text as kernel_text;
