//! Portable view and element rules. Linking this crate registers them.

mod allow;
mod cast;
mod causal;
mod gather;
mod gather_site;
mod hadamard;
mod mask;
mod take;
mod view;

pub use hadamard::{
    BLOCK, bent_flip, bent_flip_inline, spin, spin_inline, spin_pair, spin_pair_inline,
};

pub(crate) use tessera_lower::form::{WIDE, io_name};
pub(crate) use tessera_lower::plan_target;
