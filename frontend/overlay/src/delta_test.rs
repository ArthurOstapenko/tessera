use crate::overlay_test::save_f32;
use crate::{OverlayOffer, OverlaySpec};
use tessera_checkpoint::{File, Offer};
use tessera_testkit::Scratch;

type Item<'a> = (&'a str, &'a [usize], &'a [f32]);

/// Values whose merges stay exact in f32.
const M: [f32; 24] = [
    3., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., //
    1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 2., 0.,
];

/// `kron([[1,0],[0,2]], [[1],[1]] [[1,0,2]])` at alpha 0.5 over rank 1.
const LOKR: &[Item] = &[
    ("m.lokr_w1", &[2, 2], &[1., 0., 0., 2.]),
    ("m.lokr_w2_a", &[2, 1], &[1., 1.]),
    ("m.lokr_w2_b", &[1, 3], &[1., 0., 2.]),
    ("m.alpha", &[], &[0.5]),
];

const LOHA: &[Item] = &[
    ("m.hada_w1_a", &[4, 1], &[1., 1., 2., 0.]),
    ("m.hada_w1_b", &[1, 6], &[1., 2., 0., 0., 1., 0.]),
    ("m.hada_w2_a", &[4, 1], &[1., 2., 1., 3.]),
    ("m.hada_w2_b", &[1, 6], &[2., 1., 1., 0., 0., 1.]),
    ("m.alpha", &[], &[0.]),
];

/// PEFT DoRA: row norms 5, 1, 2, 2.
const DORA: &[Item] = &[
    ("m.lora_A.weight", &[1, 6], &[0., 1., 0., 0., 0., 0.]),
    ("m.lora_B.weight", &[4, 1], &[8., 0., 0., 0.]),
    ("m.lora_magnitude_vector", &[4], &[10., 3., 1., 2.]),
];

/// Kohya DoRA on columns, norms 5, 1, 2.
const COLUMNS: &[Item] = &[
    ("n.lora_down.weight", &[1, 3], &[0., 0., 1.]),
    ("n.lora_up.weight", &[2, 1], &[2., 0.]),
    ("n.alpha", &[], &[1.]),
    ("n.dora_scale", &[1, 3], &[10., 2., 1.]),
];

const BIAS: &[Item] = &[
    ("m.lora_down.weight", &[1, 6], &[0.; 6]),
    ("m.lora_up.weight", &[4, 1], &[0.; 4]),
    ("m.lora_up.bias", &[4], &[1., 0., 0., 0.5]),
    ("m.alpha", &[], &[2.]),
];

/// LoKr, LoHa, DoRA and bias merges against hand sums.
#[test]
fn merges_exact() {
    let dir = Scratch::new("overlay-delta");
    let n = [3., 0., 0., 4., 1., 0.];
    let base: [Item; 3] = [
        ("m.weight", &[4, 6], &M),
        ("m.bias", &[4], &[1., 2., 3., 4.]),
        ("n.weight", &[2, 3], &n),
    ];
    save_f32(&dir.join("base.safetensors"), Default::default(), &base);
    let file = |name: &str, scale, items: &[Item]| {
        let path = dir.join(format!("{name}.safetensors"));
        save_f32(&path, Default::default(), items);
        let spec = OverlaySpec::new(path, scale);
        OverlaySpec {
            adapter_config: false,
            ..spec
        }
    };
    let merged = |specs: &[OverlaySpec], name: &str| {
        let base = Box::new(File::open(&dir.join("base.safetensors")).unwrap());
        let offer = OverlayOffer::open(base, specs).map_err(|e| e.to_string())?;
        offer.floats(name).map_err(|e| e.to_string())
    };
    let got = |specs: &[OverlaySpec], name: &str| merged(specs, name).unwrap();
    let (lokr, dora) = (file("lokr", 1., LOKR), file("dora", 0.5, DORA));
    let k = [
        3.5, 0., 1., 0., 0., 0., 0.5, 0., 2., 0., 0., 0., //
        1., 1., 1., 2., 0., 2., 0., 0., 0., 1., 2., 2.,
    ];
    assert_eq!(got(std::slice::from_ref(&lokr), "m.weight"), k);
    let h = [
        5., 2., 0., 0., 0., 0., 4., 4., 1., 0., 0., 0., //
        5., 5., 1., 1., 0., 0., 0., 0., 0., 0., 2., 0.,
    ];
    assert_eq!(got(&[file("loha", 1., LOHA)], "m.weight"), h);
    let d = [
        6., 8., 0., 0., 0., 0., 0., 0., 3., 0., 0., 0., //
        0.5, 0.5, 0.5, 0.5, 0., 0., 0., 0., 0., 0., 2., 0.,
    ];
    assert_eq!(got(std::slice::from_ref(&dora), "m.weight"), d);
    // DoRA norms read the base weight, then rescale the merge.
    let late = [
        7., 8., 2., 0., 0., 0., 1.5, 0., 6., 0., 0., 0., //
        0.5, 0.5, 0.5, 1., 0., 1., 0., 0., 0., 1., 2., 2.,
    ];
    assert_eq!(got(&[lokr, dora], "m.weight"), late);
    assert_eq!(
        got(&[file("columns", 1., COLUMNS)], "n.weight"),
        [6., 0., 1., 8., 2., 0.]
    );
    // A LoRA bias takes the LoRA scale, `diff_b` the file's.
    let diff_b = file("diff_b", 0.25, &[("m.diff_b", &[4], &[2.; 4])]);
    assert_eq!(
        got(&[file("bias", 1., BIAS), diff_b], "m.bias"),
        [3.5, 2.5, 3.5, 5.5]
    );
    let stray = file("stray", 1., &[("n.diff_b", &[2], &[1., 1.])]);
    let err = merged(&[stray], "n.weight").unwrap_err();
    assert!(err.contains("`n` has no bias"), "{err}");
}
