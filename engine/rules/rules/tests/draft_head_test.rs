//! A vocabulary-prefix draft head keeps its fast kernels.

use tessera_graph::DimName::{Hidden, Rows, Vocab};
use tessera_graph::Role::{Taps, Tokens};
use tessera_graph::{DType, Dim, DimName, EntryKind, PathSeg, Port, TensorType};
use tessera_lower::{Device, Limits, Pins, Platform, form::named, lower};
use tessera_rules as _;
use tessera_trace::Model;

fn kernels(dev: &Device, rows: u64, cut: bool) -> Vec<&'static str> {
    let cap = DimName::named("DraftVocab");
    let mut dims = vec![Dim::bounded(Rows, 64), Dim::bounded(cap, 131_072)];
    dims.extend([Dim::fixed(Hidden, 2048), Dim::fixed(Vocab, 131_072)]);
    let m = Model::new(dims);
    let head = TensorType::new([Vocab, Hidden], DType::F32);
    let head = m.weight(&[PathSeg::Field("head".into())], head);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [h] = m.entry(EntryKind::Forward, [Port { role: Taps, ty }]);
    let w = if cut { head.slice(0, 0u64, cap) } else { head };
    let g = m.finish([(Tokens, &h.matmul_rows(&w).top_k(1u64).reshape([Rows]))]);
    let plan = lower(&g, 0, &[(Rows, rows), (cap, 65_536)], dev).unwrap();
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

#[test]
fn prefix_keeps_head_kernels() {
    let mut p = Platform::host(Limits::assumed());
    (p.backend, p.arch, p.units, p.bandwidth) = ("cuda".into(), "sm_121".into(), 48, 273e9);
    for name in ["bf16", "mxfp8", "trellis_k4_rot"] {
        let pins = Pins::default().pin("head", named(name).unwrap());
        let dev = Device::default().on(p.clone()).pinned(pins);
        for rows in [1, 8, 32] {
            let (a, b) = (kernels(&dev, rows, false), kernels(&dev, rows, true));
            assert!(a.iter().all(|k| b.contains(k)), "{name} {rows} {b:?}");
        }
    }
}
