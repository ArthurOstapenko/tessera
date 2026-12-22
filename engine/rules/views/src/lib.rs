//! Portable view and element rules. Linking this crate registers them.

tessera_automod::dir!("src", private);

pub use hadamard::{BLOCK, spin, spin_inline, spin_pair, spin_pair_inline};

pub(crate) use tessera_lower::form::{WIDE, io_name};
pub(crate) use tessera_lower::plan_target;
