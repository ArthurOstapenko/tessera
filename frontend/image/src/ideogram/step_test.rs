use super::step::{decode_gray_mask, text_rows};
use image::{ImageFormat, Rgba, RgbaImage};
use tessera_tasks::api::MaskMode;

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
    let holes = decode_gray_mask(
        &mask_png([stroke, clear, white_clear, [9, 9, 9, 7]]),
        MaskMode::Auto,
    )
    .unwrap();
    assert_eq!(holes.luma, [0, 255, 255, 0]);
    let opaque = decode_gray_mask(
        &mask_png([stroke, [0, 0, 0, 255], stroke, [0, 0, 255, 255]]),
        MaskMode::Auto,
    );
    assert_eq!(opaque.unwrap().luma, [255, 0, 255, 29]);
}

/// Phone photos turn upright: EXIF orientation 6 swaps the sides.
#[test]
fn exif_turns_photos() {
    let mut jpeg = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(4, 2)
        .write_to(&mut jpeg, ImageFormat::Jpeg)
        .unwrap();
    let tiff = b"Exif\0\0MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
    let mut bytes = jpeg.into_inner();
    bytes.splice(
        2..2,
        [&[0xff, 0xe1, 0, tiff.len() as u8 + 2][..], tiff].concat(),
    );
    let upright = tessera_tasks::vision::decode_image(&bytes).unwrap();
    let size = tessera_tasks::vision::image_size(&bytes).unwrap();
    assert_eq!((size, upright.width, upright.height), ((2, 4), 2, 4));
}

/// Powers of two up to 256 rows, then its multiples.
#[test]
fn text_rows_step() {
    let rows = [1, 64, 65, 200, 256, 257, 1000, 1580, 2048].map(text_rows);
    assert_eq!(rows, [64, 64, 128, 256, 256, 512, 1024, 1792, 2048]);
}

#[test]
fn strict_alpha() {
    use tessera_tasks::vision::RgbImage;
    let input = RgbImage {
        width: 4,
        height: 1,
        pixels: vec![255; 12],
    };
    let mut edited = RgbImage {
        pixels: vec![0; 12],
        ..input.clone()
    };
    let mask = mask_png([[255; 4], [0; 4], [0, 0, 0, 128], [0, 0, 0, 255]]);
    let marks = decode_gray_mask(&mask, MaskMode::Strict).unwrap();
    super::intake::apply_alpha(&mut edited, &input, &marks);
    assert_eq!(
        edited.pixels,
        [255, 255, 255, 0, 0, 0, 128, 128, 128, 255, 255, 255]
    );
    assert_eq!(
        decode_gray_mask(&mask, MaskMode::Luma).unwrap().luma,
        [255, 0, 0, 0]
    );
}
