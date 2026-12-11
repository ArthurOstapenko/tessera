use super::step::decode_gray_mask;
use image::{ImageFormat, Rgba, RgbaImage};

/// Encodes a 4x1 RGBA mask as PNG.
fn mask_png(pixels: [[u8; 4]; 4]) -> Vec<u8> {
    let img = RgbaImage::from_fn(4, 1, |x, _| Rgba(pixels[x as usize]));
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png).unwrap();
    out.into_inner()
}

/// Translucent masks mark alpha 0, as OpenAI. Opaque: luma.
#[test]
fn mask_reads_alpha() {
    let (stroke, clear, white_clear) = ([255; 4], [0; 4], [255, 255, 255, 0]);
    let holes = decode_gray_mask(&mask_png([stroke, clear, white_clear, [9, 9, 9, 7]])).unwrap();
    assert_eq!(holes.luma, [0, 255, 255, 0]);
    let opaque = decode_gray_mask(&mask_png([
        stroke,
        [0, 0, 0, 255],
        stroke,
        [0, 0, 255, 255],
    ]));
    assert_eq!(opaque.unwrap().luma, [255, 0, 255, 29]);
}
