use super::*;

#[test]
fn lanczos_and_row_breaks() {
    // Uniform image remains uniform under Lanczos resampling.
    let out = resize_lanczos(&vec![123u8; 64 * 48 * 3], 64, 48, 32, 32);
    assert!(out.len() == 32 * 32 * 3 && out.iter().all(|&b| b == 123));

    // Row-break interleaving.
    let (mut emb, mut spans) = (Vec::new(), Vec::new());
    let raw = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    append_chunk_embeds(&[(2, 2)], &raw, 2, Some(&[9.0, 9.0]), &mut emb, &mut spans);
    assert_eq!(
        emb,
        [1.0, 2.0, 3.0, 4.0, 9.0, 9.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.0]
    );
    assert_eq!(spans, [(6, 0, 2, 2, 3)]);
}

/// `img` encoded as `format`.
fn encoded(format: image::ImageFormat) -> Vec<u8> {
    let rgb = image::RgbImage::from_fn(64, 48, |x, y| image::Rgb([x as u8 * 4, y as u8 * 5, 90]));
    let mut out = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(rgb)
        .write_to(&mut out, format)
        .unwrap();
    out.into_inner()
}

#[test]
fn truncated_images_fail() {
    use image::ImageFormat::{Gif, Jpeg, Png, WebP};
    for format in [Jpeg, Png, Gif, WebP] {
        let full = encoded(format);
        assert!(load_image(&full).is_ok(), "{format:?}");
        let cut = &full[..full.len() * 6 / 10];
        assert!(load_image(cut).is_err(), "{format:?} cut to 60%");
    }
    let jpeg = encoded(Jpeg);
    assert!(load_image(&jpeg[..jpeg.len() - 2]).is_err(), "no EOI");
    assert!(load_image(&[jpeg.as_slice(), b"trailer"].concat()).is_ok());
}

#[test]
fn jpeg_end_walk() {
    let ends = crate::decode::jpeg_ends;
    // A comment hiding an end marker, then two scans.
    let comment = [0xFF, 0xFE, 0, 4, 0xFF, 0xD9];
    let scan = [0xFF, 0xDA, 0, 3, 7, 0x12, 0xFF, 0x00, 0xFF, 0xD3, 0x34];
    let file = [
        &[0xFF, 0xD8][..],
        &comment,
        &scan,
        &[0xFF, 0xFF],
        &scan,
        &[0xFF, 0xD9],
    ]
    .concat();
    assert!(ends(&file));
    for cut in [file.len() - 1, file.len() - 2, file.len() - 9, 8] {
        assert!(!ends(&file[..cut]), "cut at {cut}");
    }
}

#[test]
fn png_round_trip() {
    for (width, height) in [(1, 1), (7, 5), (128, 130)] {
        let rgba: Vec<u8> = (0..width * height * 4)
            .map(|i| if i % 4 == 3 { 255 } else { (i * 19 + 3) as u8 })
            .collect();
        let dec = decode_image(&encode_png(width, height, &rgba).unwrap()).unwrap();
        assert_eq!((dec.width, dec.height), (width, height));
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| &c[..3])
            .copied()
            .collect();
        assert_eq!(dec.pixels, rgb);
    }
    assert!(encode_png(2, 2, &[0; 4]).is_err());
}
