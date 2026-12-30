//! Metal matmul kernels. Linking this crate registers them.

mod block_metal;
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

/// Whether `chip` is an Apple Silicon Metal 4 (`g17+`) GPU.
pub(crate) fn is_g17_plus(chip: &str) -> bool {
    chip.strip_prefix("applegpu_g")
        .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|d| d.parse::<u32>().ok())
        .is_some_and(|fam| fam >= 17)
}

/// Effective GPU core count for `g17+` scaling.
pub(crate) fn g17_units(units: usize) -> usize {
    if units > 0 { units } else { 80 }
}
