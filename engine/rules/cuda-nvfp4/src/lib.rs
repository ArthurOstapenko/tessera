//! CUDA NVFP4 matmuls: activation quantizers and block-scaled FP4 GEMMs.

mod dual;
mod mm;
mod quant;

/// Included texts for the NVFP4 kernel files.
pub const NV4_UTIL: &[(&str, &str)] = &[("nvfp4.cuh", include_str!("nvfp4.cuh"))];

pub use dual::dual_site;
pub use mm::plain_site;
pub use quant::{quant_len, search_at};

use tessera_lower::{Draft, T};

/// An NVFP4 matmul whose activations need quantizing first.
pub struct Site {
    /// The activation rows, `[m, k]`.
    pub x: T,
    pub m: usize,
    pub k: usize,
    pub x_bf16: bool,
    /// The matmuls that read `x`.
    pub readers: Vec<T>,
    /// The launches after the quantizer, which is draft 0.
    after: Vec<Draft>,
}

impl Site {
    /// The launches, with `prep` writing the quantized rows.
    pub fn with(self, prep: Draft) -> Vec<Draft> {
        let mut drafts = vec![prep];
        drafts.extend(self.after);
        drafts
    }

    fn quantized(self, tree: &tessera_lower::Tree) -> Vec<Draft> {
        let prep = quant::draft(tree, self.x, self.m, self.k, self.x_bf16);
        self.with(prep)
    }
}
