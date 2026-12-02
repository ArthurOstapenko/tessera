//! CUDA and ROCm attention kernels. Linking this crate registers them.

mod attend;
mod conv;
mod decode;
mod packed;
mod sunk;

pub use decode::{cuda_decode_source, rocm_decode_source};
pub use packed::{packed_cuda_source, packed_rocm_source};
pub use sunk::{cuda_sunk_source, rocm_sunk_source};

const LOCAL: &[(&str, &str)] = &[
    ("rocm_flash.cuh", include_str!("rocm_flash.cuh")),
    ("decode.cuh", include_str!("decode.cuh")),
    ("decode_grp.cuh", include_str!("decode_grp.cuh")),
    ("decode_tc.cuh", include_str!("decode_tc.cuh")),
];
