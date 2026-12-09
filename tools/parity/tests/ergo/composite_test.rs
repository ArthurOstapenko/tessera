//! Checks the named mix of `ergo` against its rule.
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_models::ergo::{Config, RMS_GATHER_MIX, program, stepper};
use tessera_parity::fused;

/// Each MoE mix of both small traces fuses.
#[test]
fn mix_lowers() {
    let sizes = [(Seqs, 1), (Rows, 8), (Context, 64)];
    let small = Config::ergo_small();
    for g in [stepper(&small), program(&small)] {
        assert_eq!(fused(&g, &sizes, RMS_GATHER_MIX), (3, vec![]));
    }
}
