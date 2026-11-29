//! Device-accelerated trellis MMA, streaming decode GEMV, and small-batch matmul rules.

#[cfg(test)]
mod device_test;
mod epi;
mod gemv;
pub(crate) mod mm;
#[cfg(test)]
mod rocm_test;
mod stacked;
mod trellis;

pub(crate) use epi::{cuda_needs, io_defs, rocm_needs, trip, weight_x_accepts, x_accepts};
use tessera_device::{Backend, Options, flatten};
pub(crate) use tessera_device::{CUDA_LACKS, ROCM_LACKS, cuda_rule, f32_only, rocm_rule};

const COMMON: &str = include_str!("common.cuh");
const BLOCK: usize = 128;
const WIDE_COLS: usize = 32;
const WIDE_THREADS: usize = 128;
const THREADS: usize = 256;
const WARPS: usize = 8;

pub(crate) fn flatten_local(backend: Backend, name: &str, text: &str) -> &'static str {
    let load = |path: &str| (path == "common.cuh").then(|| COMMON.into());
    let flat = flatten(name, text, &load, &Options::plain(backend));
    Box::leak(
        flat.expect("built-in kernel flattens")
            .text
            .into_boxed_str(),
    )
}

macro_rules! cuda_module {
    ($vis:vis $src:ident, $with_vis:vis $with:ident, $name:literal, $text:expr) => {
        $vis fn $src() -> &'static str {
            static CUDA: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
            CUDA.get_or_init(|| {
                $crate::flatten_local(tessera_device::Backend::Cuda, $name, $text)
            })
        }

        $with_vis fn $with<'a>(
            entry: &'static str,
            defs: impl IntoIterator<Item = (&'a str, usize)>,
        ) -> tessera_lower::Source {
            tessera_device::cuda_source_with($src(), entry, defs)
        }
    };
}
pub(crate) use cuda_module;
