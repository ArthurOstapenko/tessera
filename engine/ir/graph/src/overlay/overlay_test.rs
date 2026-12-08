use crate::verify_test::mlp;
use crate::*;

#[test]
fn applies_and_shards_overlays() {
    let mut g = mlp();
    let r = Region {
        kind: Composite::Mlp,
        start: NodeId(7),
        end: NodeId(10),
        inputs: g.reads(NodeId(7), NodeId(10)),
        outputs: vec![NodeId(9)],
        named: None,
    };
    g.regions.push(r);
    verify(&g).unwrap();

    let base = g.weights.len();
    let over = apply_overlays(
        &g,
        &[
            GraphOverlay::LowRank {
                weight: 2,
                rank: 2,
                scale: 0.5,
            },
            GraphOverlay::Spectral {
                weight: 2,
                rank: 2,
                alpha: 1.5,
                right: false,
            },
            GraphOverlay::LowRank {
                weight: 3,
                rank: 2,
                scale: 0.25,
            },
            GraphOverlay::Spectral {
                weight: 3,
                rank: 2,
                alpha: 3.0,
                right: false,
            },
            GraphOverlay::Spectral {
                weight: 3,
                rank: 2,
                alpha: 2.0,
                right: true,
            },
        ],
    )
    .unwrap();
    assert_eq!(over.weights.len(), base + 10);
    assert_eq!(
        PathSeg::dotted(&over.weights[base + 6].path),
        "down.overlay.1.qt"
    );
    assert_eq!(
        PathSeg::dotted(&over.weights[base + 7].path),
        "down.overlay.1.q"
    );
    verify(&over).unwrap();
    let sharded = shard(&over, &Parts::even(2)).unwrap();
    verify(&sharded.graph).unwrap();
    assert!(sharded.whole.is_empty(), "unsharded: {:?}", sharded.whole);
}
