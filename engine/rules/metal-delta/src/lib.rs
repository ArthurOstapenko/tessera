//! Metal DeltaNet, KDA and conv kernels. Linking registers them.

use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{T, Tree};

mod conv;
mod delta_metal;
mod delta_wy;
mod hh;
mod kda;
mod tree_conv;
mod tree_hh;
mod wy;

pub(crate) fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

pub(crate) fn io_match(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

pub(crate) fn delta_io_flags(tree: &Tree, at: T, reads: &[T; 5]) -> Option<u8> {
    let mut flags = u8::from(plain_bf16(writable(tree.node(at).form))?) << 5;
    for (i, &r) in reads.iter().enumerate() {
        flags |= u8::from(plain_bf16(tree.node(r).form)?) << i;
    }
    Some(flags)
}
