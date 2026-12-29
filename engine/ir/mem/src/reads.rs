//! How weight files reach memory.

/// How weight files are read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reads {
    /// Through the file cache.
    #[default]
    Cached,
    /// Past the file cache, where the file system can.
    Direct,
    /// Memory-mapped, prefaulted and evicted per window.
    Mmap,
}
