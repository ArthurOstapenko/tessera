//! Metal attention kernels. Linking this crate registers them.

use tessera_lower::{Arg, Extent, Step};

mod group_index_metal;
mod indexer_metal;
mod listed_metal;
mod mla_metal;
mod qsa_keys_metal;
mod qsa_metal;

/// Leading reads, page table, output, scale, rows and keys.
pub fn lead_args(
    step: &Step,
    reads: usize,
    table: Arg,
    scale: &f32,
    rows: usize,
    keys: Extent,
) -> Vec<Arg> {
    let mut args: Vec<Arg> = (0..reads).map(|i| step.read(i)).collect();
    args.extend([
        table,
        step.out(),
        Arg::value(scale),
        Arg::count(rows),
        Arg::size(keys),
    ]);
    args
}
