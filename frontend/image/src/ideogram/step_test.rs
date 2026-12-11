use super::step::decode_gray_mask;
use image::{ImageFormat, Rgba, RgbaImage};

/// Encodes a 4x1 RGBA mask as PNG.
fn mask_png(pixels: [[u8; 4]; 4]) -> Vec<u8> {
    let img = RgbaImage::from_fn(4, 1, |x, _| Rgba(pixels[x as usize]));
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png).unwrap();
    out.into_inner()
}

/// Masks read as Pillow `convert("L")` does: luma, alpha ignored.
#[test]
fn mask_ignores_alpha() {
    let (stroke, clear) = ([255, 255, 255, 255], [0, 0, 0, 0]);
    let strokes = decode_gray_mask(&mask_png([stroke, clear, stroke, clear])).unwrap();
    assert_eq!(strokes.luma, [255, 0, 255, 0]);
    let (white_clear, half) = ([255, 255, 255, 0], [128, 128, 128, 7]);
    let other = decode_gray_mask(&mask_png([white_clear, half, clear, [0, 0, 255, 255]])).unwrap();
    assert_eq!(other.luma, [255, 128, 0, 29]);
}
