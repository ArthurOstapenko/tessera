use super::{
    IMAGE_TOKEN, ImageSpan, MAX_PIXELS, MIN_PIXELS, encode_image, expand_images, fit, mrope_ids,
    pack_text, pack_vision, pos_bilinear,
};
use tessera_codec::{RgbImage, resize_bicubic, smart_resize, synthetic_rgb};

#[test]
fn resize_and_encode() {
    let qwen = fit(MIN_PIXELS, MAX_PIXELS);
    assert_eq!(smart_resize(512, 512, &qwen).unwrap(), (512, 512));
    assert_eq!(smart_resize(16, 16, &qwen).unwrap(), (64, 64));
    let (h, w) = smart_resize(4000, 3000, &qwen).unwrap();
    assert!(h * w <= MAX_PIXELS && h % 32 == 0 && w % 32 == 0);
    assert!(smart_resize(0, 64, &qwen).is_err());
    assert!(smart_resize(10000, 10, &qwen).is_err());
    let resized = resize_bicubic(&vec![64u8; 64 * 64 * 3], 64, 64, 32, 32);
    assert!(resized.len() == 32 * 32 * 3 && resized.iter().all(|&b| b == 64));
    let rgb = RgbImage {
        width: 32,
        height: 32,
        pixels: vec![128u8; 32 * 32 * 3],
    };
    let prep = encode_image(&rgb, MIN_PIXELS, MAX_PIXELS, 48).unwrap();
    assert_eq!((prep.vit_h, prep.vit_w, prep.tokens()), (4, 4, 4));
    let big_enc = encode_image(&synthetic_rgb(640, 480, 3), MIN_PIXELS, MAX_PIXELS, 48).unwrap();
    assert_eq!((big_enc.vit_h, big_enc.vit_w), (30, 40));
    let vis_big = pack_vision(&[&big_enc]);
    assert!(
        vis_big[0].shape == [300, 4, 1536]
            && vis_big[0]
                .floats()
                .unwrap()
                .iter()
                .all(|&v| (-1.0..=1.0).contains(&v))
    );
}

#[test]
fn pack_vision_and_text() {
    let prep = encode_image(&synthetic_rgb(64, 64, 1), MIN_PIXELS, MAX_PIXELS, 48).unwrap();
    let (pos_ids, pos_w) = pos_bilinear(48, 4, 4);
    assert_eq!((pos_ids.len(), pos_w.len()), (64, 64));
    assert!((pos_w[..4].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    let vis = pack_vision(&[&prep]);
    assert_eq!(
        (
            vis.len(),
            vis[0].shape.as_slice(),
            vis[1].shape.as_slice(),
            vis[3].shape.as_slice()
        ),
        (5, &[4, 4, 1536][..], &[4, 4, 4][..], &[4, 4, 2][..])
    );
    let ids = mrope_ids(
        8,
        &[ImageSpan {
            pos: 2,
            vit_h: 4,
            vit_w: 4,
        }],
    );
    assert_eq!(
        (ids[0], ids[2], ids[5], ids[6]),
        ([0, 0, 0], [2, 2, 2], [2, 3, 3], [4, 4, 4])
    );
    let (expanded, got_spans) =
        expand_images(&[10, IMAGE_TOKEN, 20], IMAGE_TOKEN, &[prep]).unwrap();
    assert_eq!(
        expanded,
        [10, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 20]
    );
    let packed = pack_text(&[expanded.as_slice()], &[got_spans.as_slice()]);
    assert_eq!(
        (
            packed.len(),
            packed[0].shape.as_slice(),
            packed[1].shape.as_slice(),
            packed[3].shape.as_slice()
        ),
        (5, &[6][..], &[6, 3][..], &[1][..])
    );
}
