//! Form checks before a load, and packs of whole matrices.

use super::source::Source;
use super::{head_repack, weight_repack};
use crate::Failure;
use tessera_engine::form::Load;

/// Refuses forms `repack_weights` cannot use.
pub fn check_forms(
    weight: Option<&str>,
    head: Option<&str>,
    [weight_flag, head_flag]: [&str; 2],
) -> Result<(), Failure> {
    if let Some(form) = weight {
        weight_repack(form, weight_flag)?;
    }
    if let Some(form) = head.filter(|&h| h != "native") {
        head_repack(form, head_flag)?;
    }
    Ok(())
}

/// Packs a window whole, for forms with headers.
pub(super) fn pack_whole(
    src: Source<'_>,
    stride: usize,
    [r0, r_cnt, c0, c_cnt]: [usize; 4],
    target: &'static dyn Load,
) -> Vec<u8> {
    // Rows widen on all cores, then pack whole.
    let mut all = vec![0.0f32; r_cnt * c_cnt];
    let rows = r_cnt.div_ceil(std::thread::available_parallelism().map_or(4, |n| n.get()));
    std::thread::scope(|s| {
        for (i, part) in all.chunks_mut(rows * c_cnt).enumerate() {
            s.spawn(move || {
                for (j, row) in part.chunks_mut(c_cnt).enumerate() {
                    src.row(r0 + i * rows + j, c0, stride, row);
                }
            });
        }
    });
    target.pack_shape(&[r_cnt, c_cnt], &all)
}
