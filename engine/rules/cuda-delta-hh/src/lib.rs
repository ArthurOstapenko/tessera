//! CUDA and ROCm multi-Householder delta kernels and rules.

mod delta_hh;
mod delta_hh_co;
mod delta_hh_wy;

use tessera_device::module_text as kernel_text;
