//! Metal matmul kernels. Linking this crate registers them.

mod block_metal;
mod cast_bf16;
mod catrms_small;
mod fewrow_metal;
mod lanes_metal;
mod mm_metal;
mod mm_metal_int4;
mod moe_metal;
mod post;
mod stacked_metal;
mod tensor_mm_metal;
mod tiled_metal;

/// Metal 4 pragma header shared with companion crates.
pub const METAL4_SRC: &str = include_str!("metal4.metal");
/// Shared MXFP8 and block Metal decode helpers.
pub const MX8_SRC: &str = include_str!("mx8_metal.metal");
/// Shared Metal 4 MXFP8 `matmul2d` tile helpers.
pub const MX8_TENSOR_SRC: &str = include_str!("mx8_tensor.metal");
/// Shared MXFP4 Metal decode and post-op helpers.
pub const MX4_SRC: &str = include_str!("mxfp4.metal");

pub use block_metal::reduce_mode_draft;
pub use mm_metal::dequant_draft;
pub use moe_metal::{MoeTxShape, moe_active_tiles, moe_grouped_load, pick_moe_bm};
pub use post::match_relu2;
pub use stacked_metal::{Entry as StackedEntry, StackedRaw, match_stacked_raw, stacked_i8_active};
pub use tensor_mm_metal::cast_draft;

/// Whether `chip` is an Apple Silicon Metal 4 (`g17+`) GPU.
pub fn is_g17_plus(chip: &str) -> bool {
    chip.strip_prefix("applegpu_g")
        .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|d| d.parse::<u32>().ok())
        .is_some_and(|fam| fam >= 17)
}

/// Effective GPU core count for `g17+` scaling.
pub fn g17_units(units: usize) -> usize {
    if units > 0 { units } else { 80 }
}
