//! Launch geometry and Exact guard tests for `dflash_bridge`.

use std::collections::BTreeSet;
use tessera_composites::dflash_bridge::{BridgeCore, Kind, match_bridge};
use tessera_graph::{DType, Dim, DimExpr, DimName::*, PathSeg, TensorType};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Pins, T, Tree, kept::Dense};
use tessera_trace::{EntryKind, Model, Port, Role};

#[test]
fn bridge_core_geometry() {
    let mut keys = BTreeSet::new();
    let cases = [
        (Kind::RefineNorm, [2, 4, 4, 32, 0], 4, None, 24, 128, 16),
        (Kind::RefineNorm, [2, 4, 4, 32, 0], 8, None, 24, 256, 32),
        (Kind::RefineNorm, [2, 4, 4, 32, 0], 4, Some(16), 24, 512, 64),
        (
            Kind::RefineNorm,
            [2, 4, 4, 32, 0],
            8,
            Some(32),
            24,
            1024,
            128,
        ),
        (Kind::Dot, [6, 4, 4, 16, 1], 4, None, 24, 128, 0),
        (Kind::Dot, [6, 4, 4, 16, 1], 8, None, 12, 256, 0),
        (Kind::Dot, [6, 4, 4, 16, 1], 1, None, 96, 32, 0),
        (Kind::Dot, [6, 4, 4, 16, 1], 4, Some(16), 24, 128, 0),
        (Kind::RefineGate, [2, 4, 4, 16, 0], 1, None, 3, 32, 0),
        (Kind::Codes, [2, 4, 16, 0, 0], 8, None, 8, 256, 32),
        (Kind::Rms, [8, 32, 0, 0, 0], 1, None, 8, 32, 4),
    ];
    for (kind, dims, w, rw, gx, th, sm) in cases {
        let c = BridgeCore {
            kind,
            dims,
            vocab: 0,
            first: 0,
            f: [0.0, 0.0],
            flags: 0,
            tc: false,
        };
        let ld = c.load(w, rw).unwrap();
        assert_eq!(
            (c.grid_x(w, rw), c.threads(w, rw), c.smem_bytes(w, rw)),
            (gx, th, sm)
        );
        assert_eq!(
            (ld.group, ld.group_bytes, ld.threads),
            (th, sm as f64, gx * th)
        );
        if matches!(kind, Kind::RefineNorm | Kind::Dot) {
            keys.insert((kind as usize, c.load_key(false, w, rw)));
        }
    }
    assert_eq!(keys.len(), 8);

    // Dot and GatherDot reject Exact compute.
    let de = |d: &[u64]| d.iter().map(|&x| DimExpr::from(x)).collect::<Vec<_>>();
    let pt = |d: &[u64], dt| Port {
        role: Role::Tokens,
        ty: TensorType::new(de(d), dt),
    };
    let m = Model::new(vec![Dim::fixed(Vocab, 12)]);
    let [x, y, ca] = m.entry(
        EntryKind::Forward,
        [
            pt(&[6, 4, 16], DType::Bf16),
            pt(&[6, 4, 16], DType::Bf16),
            pt(&[24], DType::U32),
        ],
    );
    let head = m.weight(
        &[PathSeg::Field("head".into())],
        pt(&[12, 16], DType::Bf16).ty,
    );
    let d1 = x.matmul_rows(&y);
    let d2 = x.matmul_rows(&head.gather(&ca).reshape(de(&[6, 4, 16])));
    let g = m.finish([(Role::Logits, &d1), (Role::Logits, &d2)]);
    let pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let mut tree = Tree::new(&g, 0, &[], &pins, &Dense).unwrap();
    tree.compute = Compute::Bf16;
    let hits = |tr: &Tree| {
        (0..tr.len())
            .filter(|&i| match_bridge(tr, T(i as u32), false).is_some())
            .count()
    };
    assert_eq!(hits(&tree), 2);
    tree.compute = Compute::Exact;
    assert_eq!(hits(&tree), 0);
}
