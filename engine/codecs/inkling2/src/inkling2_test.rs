use super::{PATCH, PATCH_DIM, Prepared, lerp_border, pack_batch};

const PAD_NORM: f32 = (-1.0f32 / 255.0 - 0.5) * 2.0;

#[test]
fn pack_and_pad() {
    let im = Prepared {
        vit_h: 2,
        vit_w: 2,
        content_h: 1,
        content_w: 2,
        rgb: vec![0, 255, 128, 10, 20, 30],
    };
    let ts = pack_batch(&[&im], 4);
    assert_eq!(ts[0].shape, [5, PATCH_DIM]);
    assert_eq!(ts[6].shape, [1, 4]);
    let patches = ts[0].floats().unwrap();
    // Row 0 is CLS zeros, row 1 is first pixel.
    assert_eq!(
        &patches[PATCH_DIM..PATCH_DIM + 3],
        &[-1.0, 1.0, (128.0 / 255.0 - 0.5) * 2.0]
    );
    // Out-of-bounds pixel falls back to normalized pad value.
    let p1 = PATCH_DIM + PATCH * 3;
    assert!((patches[p1] - PAD_NORM).abs() < 1e-6);
    let (_, _, w0, w1) = lerp_border(0, 2, 4);
    assert!((w0 + w1 - 1.0).abs() < 1e-6);
}
