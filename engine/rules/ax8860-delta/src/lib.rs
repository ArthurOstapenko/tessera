//! AX8860P rules for causal depthwise conv and gated delta.

mod conv;
mod delta;

use tessera_ax8860_axk::{AxKernel, KeptKernel, KeptOut};
use tessera_lower::Keeping;

pub(crate) const BEAT_BYTES: usize = 32;
pub(crate) const WIDTH_STEP: usize = 16;
pub(crate) const MAX_SLOTS: usize = 1 << 23;

pub(crate) fn kept_kernel(
    base: AxKernel,
    keeping: Option<Keeping>,
    commit_text: Option<&'static str>,
) -> KeptKernel {
    KeptKernel {
        base,
        kept_out: keeping.map_or(KeptOut::None, KeptOut::Single),
        skip_tail: 0,
        commit_text,
    }
}
