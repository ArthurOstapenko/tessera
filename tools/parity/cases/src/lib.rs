//! Engine and lowering cases that run across models.

// Linking these registers their lowering rules.
use tessera_rules as _;

mod bounded;
mod bounded_guards;
mod col_scale;
mod hoist;
mod live;
mod sampling;

pub use bounded::{
    assert_logits_exact, bounded_bias_gate, bounded_bias_reupload, bounded_check_mla_plan,
    bounded_check_presets, bounded_check_qsa_prune, bounded_check_rewrite_guards,
    bounded_compact_batch, bounded_compact_nope, bounded_reuse_prefix, frame,
};
pub use col_scale::check_col_scale;
pub use hoist::{
    assert_bit_exact, check_bf16_mxfp8, check_dflash_entry1, check_dflash_lower, check_dflash_tp2,
    check_dfly_lower, check_entry1_parity, check_kda_multi, check_mistral5_lower,
    check_rocm_narrow, check_rocm_pairs, check_trellis_geglu,
};
pub use live::{
    check_dflash_live, check_dfly_live, check_dual_live, check_mtp_live, check_mtp_recurrent,
    check_mtp_visual, check_visual_live, live_sequences,
};
pub use sampling::{
    batch_all_nan_parity, batch_bounded_heads_parity, batch_cast_mask_err,
    batch_edit_overflow_parity, batch_empty_mask_parity, batch_exact_parity,
    batch_form_owner_parity, batch_fp8_nan_parity, batch_gpu_dualhead, batch_gpu_heads,
    batch_hold_fast, batch_hold_sparse_tie, batch_mixed_fast, batch_no_logits_guard,
    batch_off_parity, batch_short_bits_parity, batch_stop_oov_parity, batch_stripped_mask_parity,
};
