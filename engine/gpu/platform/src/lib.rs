//! Plain hardware description. No driver is touched here.

pub mod chips;
pub mod heap;
pub mod limits;
pub mod platform;
pub mod pressure;

#[cfg(test)]
mod chips_test;
#[cfg(test)]
mod heap_test;
#[cfg(test)]
mod platform_test;
#[cfg(test)]
mod pressure_test;

pub use limits::Limits;
pub use platform::{LowerPlatform, Platform};
