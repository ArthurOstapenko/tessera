//! Native wire client, agent, claims, and cluster planners for mentatd.

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod agent;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod agree;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod claim;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod elect;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod rails;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod ring;
pub(crate) mod session;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod wire;

pub use elect::ShapeMode;
pub use session::{ClusterSession, MentatConfig, ResolvedCluster};

#[cfg(test)]
mod plan_test;
#[cfg(test)]
mod session_test;
#[cfg(test)]
mod wire_test;
