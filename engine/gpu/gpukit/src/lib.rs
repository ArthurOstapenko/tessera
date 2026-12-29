//! GPU compute mechanism. Callers supply all kernel and cache policy.

mod error;
pub use ::tessera_platform::{
    heap,
    limits::Limits,
    platform::{self, LowerPlatform, Platform},
    pressure,
};
pub use error::{Error, is_oom_message};

pub mod attic;
#[cfg(test)]
mod attic_test;
pub mod backend;
#[cfg_attr(
    not(any(feature = "cuda", feature = "rocm", feature = "intel")),
    allow(dead_code)
)]
pub mod cache;
#[cfg(test)]
mod cache_test;
pub mod testing;

#[cfg(target_os = "macos")]
pub mod metal;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
mod pending;
#[cfg(test)]
mod pending_test;

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
#[cfg_attr(
    not(any(feature = "cuda", feature = "rocm")),
    allow(dead_code, unused_macros, unused_imports)
)]
mod api;
pub mod device;
mod dl;
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
#[cfg_attr(not(any(feature = "cuda", feature = "rocm")), allow(dead_code))]
mod gate;
pub mod launch;
#[cfg_attr(
    not(all(target_os = "linux", any(feature = "cuda", feature = "rocm"))),
    allow(dead_code)
)]
mod numa;
#[cfg(test)]
mod numa_test;
#[cfg(any(feature = "cuda", feature = "rocm"))]
mod rtc;
#[cfg(any(feature = "cuda", feature = "rocm"))]
mod rtc_search;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
mod rtc_search_test;

#[cfg(feature = "cuda")]
pub mod cuda;

#[cfg(feature = "rocm")]
pub mod rocm;

#[cfg(feature = "intel")]
pub mod intel;

#[cfg(feature = "ax8860")]
pub mod ax8860;

/// Shared `Device` boilerplate for platform-backed contexts.
#[cfg(any(feature = "intel", feature = "ax8860"))]
macro_rules! device_platform_methods {
    ($backend:expr, $error:path, $open:expr $(,)?) => {
        type Kernel = Kernel;
        type Graph = Graph;

        const BACKEND: Backend = $backend;

        fn open() -> Result<Self, Error> {
            $open
        }

        fn error(msg: String) -> Error {
            $error(msg)
        }

        fn caches() -> &'static Caches<Self> {
            static CACHE: Caches<Context> = Caches::new();
            &CACHE
        }

        fn name(&self) -> String {
            self.0.platform.name.clone()
        }

        fn platform(&self) -> Platform {
            self.0.platform.clone()
        }
    };
}
#[cfg(any(feature = "intel", feature = "ax8860"))]
pub(crate) use device_platform_methods;
