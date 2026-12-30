//! Parity tests for native SIMD `cpu_rms_norm`, `cpu_add_rms_norm`, and `cpu_rope`.

#[allow(dead_code)]
mod common;

use tessera_cpu as _;

use common::{cpu, parity};
use tessera_graph::{
    Dim,
    DimName::{Rows, Seqs},
};
use tessera_lower::{Device, lower};
use tessera_testkit::graphs::{partial_rope, residual_norm};

#[test]
fn norm_rope_parity() {
    let dev = Device::guess(&cpu());
    for width in [17u64, 64, 256] {
        let g = residual_norm(&[Dim::bounded(Rows, 16)], width);
        parity(&g, &[(Rows, 13)], &dev, "cpu_add_rms_norm", 73, 1e-4);
    }
    for width in [64u64, 256] {
        let g = partial_rope(&[Dim::bounded(Seqs, 4), Dim::bounded(Rows, 32)], width);
        parity(&g, &[(Seqs, 2), (Rows, 17)], &dev, "cpu_rope", 73, 1e-4);
    }
}

/// CPU RMS norm (weighted and plain) matches the interpreter.
#[test]
fn cpu_rms_parity() {
    let dev = Device::guess(&cpu()).favoring("cpu_rms_norm");
    for width in [17u64, 64] {
        let g = residual_norm(&[Dim::bounded(Rows, 8)], width);
        let steps = lower(&g, 0, &[(Rows, 7)], &dev).unwrap().steps;
        assert_eq!(steps.iter().filter(|s| s.rule == "cpu_rms_norm").count(), 2);
        parity(&g, &[(Rows, 7)], &dev, "cpu_rms_norm", 19, 1e-4);
    }
}
