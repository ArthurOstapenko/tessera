//! Generated matmul kernels, registered as lowering rules.

mod dense;
pub mod io;
mod lanes;
mod picked;
mod product;
#[cfg(test)]
mod product_test;
mod site;
mod stacked;
mod thin;
mod tiled;
pub mod trellis_form;
mod turned;

pub use dense::{Dense, launch_args};
pub use product::{Product, Variant};
pub use site::{
    Epi, MatmulBase, MmDims, check_mm_base, check_mm_base_with, gemv_epilogue, is_io,
    match_cuda_scaled_site, match_cuda_site, match_epi_site, match_mm_site,
};
pub use stacked::blocks;
pub use tiled::{BF16, PARTS, SCHEDULES, Schedule, Tiled};
pub use turned::Turned;

use tessera_graph::DimName;
use tessera_lower::Tree;
use tessera_lower::module::Target;

/// Knob target resolved against plan `Rows`, falling back to `fallback`.
pub fn plan_target<'a>(tree: &'a Tree<'_>, fallback: usize) -> Target<'a> {
    Target {
        rows: tree.size(DimName::Rows).unwrap_or(fallback as u64),
        chip: &tree.chip,
    }
}
