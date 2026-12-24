//! Metal trellis matmul kernels. Linking this crate registers them.

/// Picked trellis entries `tm_{kind}_{book}_t`, in `book_slot` order.
macro_rules! book_row {
    ($k:literal) => {
        tessera_lower::names!(["tm_" $k "_"] "mcg_t" "mul1_t" "pmcgx_t" "pmul1xf16_t" "pmul1x_t" "mul1f16_t" "q7x_t")
    };
}

mod dense;
mod site;
mod trellis_metal;
mod trellis_picked_sk;
mod trellis_tensor;

pub use trellis_metal::group_draft;
