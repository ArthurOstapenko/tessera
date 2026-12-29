//! Metal flash attention kernels. Linking this crate registers them.

use tessera_lower::form::Load as Stored;
use tessera_lower::{Source, define_prefix, prefixed};

mod attn_metal;
mod packed_metal;
mod sunk_dec_metal;
mod sunk_metal;

pub(crate) fn plain_io(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16")
}

pub(crate) fn io_match(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

pub(crate) fn io_source(
    base: &'static str,
    entry: &'static str,
    x_bf16: bool,
    y_bf16: bool,
) -> Source {
    let mut defs = Vec::new();
    if x_bf16 {
        defs.push(("X_BF16", "1"));
    }
    if y_bf16 {
        defs.push(("Y_BF16", "1"));
    }
    let prefix = define_prefix(defs).expect("valid metal define");
    Source::metal(prefixed(&prefix, base), entry)
}
