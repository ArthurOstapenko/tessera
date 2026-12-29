//! Kernels and their lowering rules. Linking this crate registers them.

pub mod argmax;
pub mod attn_res;
pub mod batched;
pub mod gate;
pub mod gate_down;
pub mod gate_mm;
pub mod hc_post;
pub mod neighbours;
mod radix;
pub mod rope;
pub mod route;
pub mod ssm;

// Linking this crate registers the row and view rules too.
use tessera_rows as _;
use tessera_views as _;

pub use tessera_rows::mean;
pub use tessera_views::{
    BLOCK, bent_flip, bent_flip_inline, spin, spin_inline, spin_pair, spin_pair_inline,
};

pub(crate) use tessera_lower::form::io_name;
pub(crate) use tessera_lower::plan_target;
