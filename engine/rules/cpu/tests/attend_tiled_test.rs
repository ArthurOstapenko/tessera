//! Parity tests for GEMM-tiled CPU FlashAttention.

#[allow(dead_code)]
mod common;

use tessera_cpu as _;

use common::{cpu, parity};
use tessera_graph::{
    Dim,
    DimName::{Context, Rows, Seqs},
};
use tessera_lower::Device;

#[test]
fn attend_tiled_parity() {
    let bounded = [
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 128),
        Dim::bounded(Context, 128),
    ];
    for (dims, sizes) in [
        ([4u64, 1, 256], [(Seqs, 1u64), (Rows, 29), (Context, 45)]),
        ([4, 2, 48], [(Seqs, 2), (Rows, 17), (Context, 37)]),
        ([4, 4, 64], [(Seqs, 1), (Rows, 70), (Context, 70)]),
    ] {
        let g = tessera_testkit::graphs::attention(&bounded, dims);
        parity(
            &g,
            &sizes,
            &Device::guess(&cpu()),
            "cpu_attend_tiled",
            41,
            1e-4,
        );
    }
}
