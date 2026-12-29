#[test]
fn ling33_checkpoint_views() {
    use tessera_checkpoint::Offer;
    let fixture = fixture();
    let (offer, bytes) = (&fixture.offer, &fixture.bytes);
    let norm = "model.layers.7.attention.indexer.k_norm.weight";
    let bias = "model.layers.7.attention.indexer.k_norm.bias";
    for (name, [h, r, c]) in NAMES.iter().zip(SHAPES) {
        let slices = offer.slices();
        let s = slices.iter().find(|s| s.name == *name).unwrap();
        assert_eq!(s.shape, [h * r, c]);
        assert!(offer.filed(name).is_some());
        assert_eq!(offer.raw_span(name).unwrap().unwrap().shape, [h * r, c]);
        for (first, count) in [(0, r), (r - 1, 3), (h * r, 0), (h * r - 1, 1)] {
            let want = &bytes[first * c * 2..(first + count) * c * 2];
            assert_eq!(offer.packed_rows(name, (first, count)).unwrap(), want);
            let floats = offer.float_rows(name, (first, count)).unwrap();
            assert_eq!(floats.len(), count * c);
            for (i, v) in floats.iter().enumerate() {
                assert_eq!(*v, ((first * c + i) % 251) as f32);
            }
        }
        for rank in 0..4 {
            let first = rank * h * r / 4;
            let count = h * r / 4;
            let want = &bytes[first * c * 2..(first + count) * c * 2];
            assert_eq!(offer.packed_share(name, (first, count)).unwrap(), want);
            assert_eq!(offer.packed_axis(name, 0, (first, count)).unwrap(), want);
        }
        assert!(offer.packed_rows(name, (h * r, 1)).is_err());
    }
    assert_eq!(offer.float_rows(norm, (0, 1)).unwrap(), [1.0; 128]);
    assert_eq!(offer.float_rows(norm, (1, 1)).unwrap(), [2.0; 128]);
    assert_eq!(
        offer.packed_rows(norm, (1, 1)).unwrap(),
        offer.packed(bias).unwrap()
    );
    assert!(offer.filed(norm).is_none());
}

#[test]
fn ling33_checkpoint_load() {
    use super::bailing_test::{check_native, checkpoint};
    use tessera_bundle_core::Overrides;
    use tessera_bundle_core::arch::{Ask, spot};
    use tessera_bundle_core::parts::{Spec, open_with};
    let json = include_str!("bailing33_small.json");
    let (dir, count) = checkpoint(json);
    let overrides = Overrides::default();
    let arch = spot(json).unwrap();
    let ask = Ask::plain(&dir, [1, 16], &overrides, json);
    for build in [arch.step.unwrap(), arch.forward.unwrap()] {
        let (graph, weights, _) = build(arch, &ask).unwrap();
        assert_eq!(graph.weights.len(), count);
        check_native(graph, weights);
    }
    let spec = Spec {
        overrides: &overrides,
        user: &[],
        manifest: None,
        module: None,
        size: &|_| Some(16),
    };
    let part = open_with(&dir, "model", &spec).unwrap();
    let (weights, _) = part.weights(&part.graph).unwrap();
    assert_eq!(weights.len(), count);
}

const NAMES: [&str; 2] = [
    "model.layers.7.attention.w_kc",
    "model.layers.7.attention.w_vc",
];
const SHAPES: [[usize; 3]; 2] = [[64, 128, 512], [64, 512, 128]];
struct Fixture {
    _dir: tessera_testkit::Scratch,
    offer: super::bailing_offer::SplitOffer,
    bytes: Vec<u8>,
}

fn fixture() -> Fixture {
    use super::bailing_offer::SplitOffer;
    use tessera_bundle_core::testing::St;
    use tessera_checkpoint::File;
    let dir = tessera_testkit::Scratch::new("ling33-views");
    let path = dir.join("model.safetensors");
    let mut st = St::default();
    let bytes: Vec<u8> = (0..64 * 128 * 512)
        .flat_map(|i| tessera_checkpoint::narrow(&((i % 251) as f32)))
        .collect();
    for (name, shape) in NAMES.iter().zip(SHAPES) {
        st.raw(name, "BF16", &shape, &bytes);
    }
    let (norm, bias) = (
        "model.layers.7.attention.indexer.k_norm.weight",
        "model.layers.7.attention.indexer.k_norm.bias",
    );
    for (name, value) in [(norm, 1.0), (bias, 2.0)] {
        let vals = [tessera_checkpoint::narrow(&value); 128].concat();
        st.raw(name, "BF16", &[128], &vals);
    }
    st.write(&path);
    let offer = SplitOffer::new(Box::new(File::open(&path).unwrap())).unwrap();
    Fixture {
        _dir: dir,
        offer,
        bytes,
    }
}
