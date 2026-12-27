//! Metal 4 tensor-op compressed group-indexer dispatch and parity tests.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::kept;
use tessera_metal_attention as _;
use tessera_metal_attention_tx::GI_TX_ENTRY;
use tessera_rule_cases::testing::indexer::{
    group_index_dispatch, group_index_large, group_index_ragged,
};

const KERNEL: &str = "metal_group_index";

#[test]
fn group_index_tx_dispatch() {
    group_index_dispatch(
        KERNEL,
        "group_index_metal",
        "gi_batch_metal",
        &[
            (16, BF16_FORM, GI_TX_ENTRY),
            (32, BF16_FORM, GI_TX_ENTRY),
            (64, FP8_FORM, GI_TX_ENTRY),
            (32, F32_FORM, "gi_batch_metal"),
        ],
    );
}

#[test]
fn group_index_tx_parity() {
    group_index_ragged(
        KERNEL,
        GI_TX_ENTRY,
        &[
            (16, &kept::PAGED16, BF16_FORM, F32_FORM),
            (16, &kept::PAGED16, BF16_FORM, F16_FORM),
            (16, &kept::PAGED16, FP8_FORM, BF16_FORM),
            (32, &kept::PAGED16, BF16_FORM, BF16_FORM),
            (64, kept::DENSE, BF16_FORM, F32_FORM),
        ],
    );
    group_index_large(KERNEL, GI_TX_ENTRY);
}
