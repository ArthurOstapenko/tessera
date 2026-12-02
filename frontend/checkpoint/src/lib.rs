//! Reads weights from safetensors, GGUF and PyTorch files.

mod disk;
#[cfg(test)]
mod disk_test;
pub mod exlr8;
#[cfg(test)]
mod exlr8_experts_test;
#[cfg(test)]
mod exlr8_fixture;
#[cfg(test)]
mod exlr8_test;
mod file;
#[cfg(test)]
mod file_test;
#[cfg(test)]
mod gemma4_test;
mod gguf;
#[cfg(test)]
mod gguf_test;
mod gguf_write;
pub mod hessian;
#[cfg(test)]
mod hessian_test;
mod offer;
#[cfg(test)]
mod offer_test;
mod pickle;
#[cfg(test)]
mod pickle_test;
mod quant;
mod st_write;
mod torch;
#[cfg(test)]
mod torch_test;
mod zip;

pub use file::{Error, File, Shards};
pub use gguf::{Gguf, GgufType, Meta};
pub use gguf_write::{GgufTensor, write_gguf};
pub use offer::{Offer, Slice, Stored};
pub use torch::Torch;

use std::path::Path;
use tessera_engine::Reads;

/// Opens a checkpoint file or directory as an `Offer`.
pub fn open(path: &Path, manifest: Option<&str>) -> Result<Box<dyn Offer>, Error> {
    open_with(path, manifest, tessera_frontend_settings::current_reads())
}

/// As `open`, using `reads` for local safetensors reads.
pub fn open_with(
    path: &Path,
    manifest: Option<&str>,
    reads: Reads,
) -> Result<Box<dyn Offer>, Error> {
    if path.is_file() {
        return match path.extension().and_then(|e| e.to_str()) {
            Some("safetensors") => quant::wrap_file(path, File::open_with(path, reads)?),
            Some("pt" | "pth" | "bin") => Ok(Box::new(Torch::open(path)?)),
            _ => Ok(Box::new(Gguf::open(path)?)),
        };
    }
    if exlr8::is_release(path) {
        return Ok(Box::new(exlr8::open_with(path, manifest, reads)?));
    }
    quant::wrap(path, Shards::open_with(path, reads)?)
}
