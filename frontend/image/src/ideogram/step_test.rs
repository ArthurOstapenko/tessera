use super::MaskMode;
use super::step::{decode_gray_mask, text_rows};
use image::{ImageFormat, Rgba, RgbaImage};

/// Encodes `w` by `h` RGBA as PNG, repeating four columns.
fn png(w: u32, h: u32, pixels: [[u8; 4]; 4]) -> Vec<u8> {
    let img = RgbaImage::from_fn(w, h, |x, _| Rgba(pixels[x as usize % 4]));
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png).unwrap();
    out.into_inner()
}

/// Translucent masks mark alpha 0, as OpenAI. Opaque: luma.
#[test]
fn mask_reads_alpha() {
    let (stroke, clear, white_clear) = ([255; 4], [0; 4], [255, 255, 255, 0]);
    let holes = png(4, 1, [stroke, clear, white_clear, [9, 9, 9, 7]]);
    let holes = decode_gray_mask(&holes, MaskMode::Auto).unwrap();
    assert_eq!(holes.luma, [0, 255, 255, 0]);
    let opaque = png(4, 1, [stroke, [0, 0, 0, 255], stroke, [0, 0, 255, 255]]);
    let opaque = decode_gray_mask(&opaque, MaskMode::Auto).unwrap();
    assert_eq!(opaque.luma, [255, 0, 255, 29]);
    assert!(holes.alpha && !opaque.alpha);
}

/// Phone photos turn upright: EXIF orientation 6 swaps the sides.
#[test]
fn exif_turns_photos() {
    let mut jpeg = std::io::Cursor::new(Vec::new());
    let blank = image::RgbImage::new(4, 2);
    blank.write_to(&mut jpeg, ImageFormat::Jpeg).unwrap();
    let tiff = b"Exif\0\0MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
    let mut bytes = jpeg.into_inner();
    bytes.splice(
        2..2,
        [&[0xff, 0xe1, 0, tiff.len() as u8 + 2][..], tiff].concat(),
    );
    let upright = tessera_engine::codec::decode_image(&bytes).unwrap();
    let size = tessera_engine::codec::image_size(&bytes).unwrap();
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
    use super::intake::{Finish, Job};
    use super::request::check;
    use tessera_tasks::api::ImageRequest;
    let rgba = |alpha: [u8; 4]| png(256, 256, alpha.map(|a| [255, 255, 255, a]));
    let strict = super::Extras {
        mask_mode: Some(MaskMode::Strict),
        ..Default::default()
    };
    let req = ImageRequest {
        references: vec![rgba([0, 24, 0, 131])],
        mask: Some(rgba([255, 0, 128, 255])),
        extras: super::request_test::knobs(strict),
        ..Default::default()
    };
    let rules = super::request_test::rules();
    let plan = check(&req, &rules).unwrap();
    let job = Job::prepare(&req, plan, &rules.opts.hive, &rules.opts.magic_mode).unwrap();
    let opaque = ImageRequest {
        opaque: true,
        ..req.clone()
    };
    let p = check(&opaque, &rules).unwrap();
    assert!(Job::prepare(&opaque, p, &rules.opts.hive, &rules.opts.magic_mode).is_err());
    // A clear mask must mark a pixel.
    let mut bad = req.clone();
    (bad.mask, bad.extras) = (Some(rgba([255, 9, 128, 255])), Default::default());
    assert!(Finish::new(&bad, &check(&bad, &rules).unwrap(), &rules.opts.hive).is_err());
    let mut edited = tessera_engine::codec::synthetic_rgb(256, 256, 3);
    edited.pixels.fill(0);
    let out = job.finish.finish(0, &job.pieces[0], edited).unwrap();
    let want = [
        255, 255, 255, 0, 0, 0, 0, 255, 128, 128, 128, 127, 255, 255, 255, 131,
    ];
    assert_eq!(out.rgba[..16], want);
    let mask = png(4, 1, [[255; 4], [0; 4], [0, 0, 0, 128], [0, 0, 0, 255]]);
    let luma = decode_gray_mask(&mask, MaskMode::Luma).unwrap().luma;
    assert_eq!(luma, [255, 0, 0, 0]);
}

/// BF16 `1 + s` snaps to 2^-7 steps, as in PyTorch.
#[test]
fn bf16_modulation() {
    use super::step::{gate, scale};
    let snapped = [1e-3, 0.01, -0.3].map(|s| scale(s, true));
    assert_eq!(snapped, [0.0, 0.0078125, -0.30078125]);
    assert_eq!([scale(0.01, false), gate(0.5, true)], [0.01, 237.0 / 512.0]);
}
