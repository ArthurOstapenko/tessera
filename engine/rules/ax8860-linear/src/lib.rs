//! AX8860P Neutron v7 linear matmul lowering rules and packing.

mod cost;
mod gemm;
mod matmul;
pub mod monokernel;
pub mod pack;
pub mod tiling;
