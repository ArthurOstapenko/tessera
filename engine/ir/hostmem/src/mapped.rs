//! A file that several ranks map.

use crate::Error;
#[cfg(unix)]
use std::ffi::{c_int, c_void};
use std::fs::File;
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

#[cfg(unix)]
const PROT_READ_WRITE: c_int = 3;
#[cfg(unix)]
const MAP_SHARED: c_int = 1;
/// How long a rank waits at a round.
pub const ROUND: Duration = Duration::from_secs(300);

/// Each rank's block starts on its own 64 KiB page.
pub const BLOCK: usize = 1 << 16;

/// A file's first `len` bytes, mapped and shared.
#[cfg_attr(not(unix), allow(dead_code))] // `over` builds one and needs Unix.
pub struct Mapped {
    base: *mut u8,
    len: usize,
    _file: File,
}

// Shared memory. Each user states who writes which bytes.
unsafe impl Send for Mapped {}

impl Mapped {
    #[cfg(not(unix))]
    pub fn over(_: File, _: usize) -> Result<Self, Error> {
        Err(Error::Io(std::io::ErrorKind::Unsupported.into()))
    }

    #[cfg(unix)]
    pub fn over(file: File, len: usize) -> Result<Self, Error> {
        let (prot, fd) = (PROT_READ_WRITE, file.as_raw_fd());
        let base = unsafe { mmap(std::ptr::null_mut(), len, prot, MAP_SHARED, fd, 0) };
        if base as isize == -1 {
            return Err(Error::Io(std::io::Error::last_os_error()));
        }
        Ok(Mapped {
            base: base as *mut u8,
            len,
            _file: file,
        })
    }

    /// Start of the shared mapping.
    pub fn base(&self) -> *mut u8 {
        self.base
    }

    /// Bytes in the mapping.
    pub fn size(&self) -> usize {
        self.len
    }

    /// The word at byte `at`, which is 8-byte aligned.
    pub fn word(&self, at: usize) -> &AtomicU64 {
        assert!(at.is_multiple_of(8) && at + 8 <= self.len);
        // SAFETY: checked in bounds and aligned in a page-aligned map.
        unsafe { &*(self.base.add(at) as *const AtomicU64) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            munmap(self.base as *mut c_void, self.len)
        };
    }
}
