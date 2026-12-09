use tessera_graph::DimName::{Context, Picks, Rows, Seqs};
use tessera_parity::steppers_fuse;

/// Every norm gate of every small step graph fuses.
#[test]
fn norm_gates_lower() {
    let names = ["norm_sigmoid_gate", "norm_silu_gate"];
    let sizes = |rows| vec![(Seqs, 1), (Rows, rows), (Context, 64), (Picks, 4)];
    let models = steppers_fuse(&names, "norm_gate_cuda", &[sizes(1), sizes(64)]);
    assert_eq!(models, 6);
}
