//! Kernel text for every dialect, with its cost counted.

pub mod block;
mod count;
mod dialect;
pub mod form;
pub mod inline;
mod intrinsic;
pub mod ir;
pub mod kept;
pub mod numerics;
pub mod prelude;
mod print;
pub mod stage;
mod tile;
pub mod trellis;
pub mod wgsl;

pub use dialect::{Dialect, hash};
pub use form::Load;
pub use numerics::{Precision, Terms, terms};
pub use tile::hip as hip_tiles;

/// Lanes the device tile layouts are written for.
pub const TILE_LANES: usize = 32;

#[cfg(test)]
mod block_test;
#[cfg(test)]
mod intrinsic_test;
#[cfg(test)]
mod ir_test;
#[cfg(test)]
mod numerics_test;
