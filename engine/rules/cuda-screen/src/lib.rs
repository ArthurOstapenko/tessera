//! Certified q8_0 head screens and exact greedy picks on CUDA.

#[cfg(test)]
mod bound_test;
mod screen;

use tessera_device::module_text as kernel_text;
