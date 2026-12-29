//! Plain hardware description. No driver is touched here.

pub mod attic;
pub mod backend;
#[cfg(test)]
mod backend_test;
pub mod chips;
#[cfg(test)]
mod chips_test;
#[cfg(test)]
mod facts_test;
pub mod heap;
#[cfg(test)]
mod heap_test;
pub mod limits;
pub mod platform;
#[cfg(test)]
mod platform_test;
pub mod pressure;
#[cfg(test)]
mod pressure_test;
