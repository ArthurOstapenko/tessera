//! Checks the named KDA gates of `kimi_k31` against their rules.
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_models::kimi_k31::{Config, RotatedMoe, stepper};
use tessera_parity::fused;

/// Each KDA layer's gates fuse at both batch sizes.
#[test]
fn gates_lower() {
    let g = stepper::<RotatedMoe>(&Config::kimi_k31_small());
    let steps = |rows, rule| fused(&g, &[(Seqs, 1), (Rows, rows), (Context, 64)], rule);
    assert_eq!(steps(8, "cuda_kda_ab"), (6, vec![]));
    assert_eq!(steps(16, "cuda_kda_ab"), (6, vec![]));
    assert_eq!(steps(32, "cuda_kda_decay"), (3, vec![]));
}
