//! Host memory that ranks share by file and devices map.

mod mapped;
mod pin;
mod shared;
#[cfg(test)]
mod shared_test;

pub use mapped::{BLOCK, Mapped, ROUND};
pub use pin::{Pinned, Pinning};
pub use shared::{Backed, HostPool, SharedPool};

use std::io;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io: {0}")]
    Io(#[from] io::Error),
    /// A handle, slot or round the ranks do not fit.
    #[error("fit: {0}")]
    Fit(String),
    /// The RDMA devices or a peer failed.
    #[error("link: {0}")]
    Link(String),
}
