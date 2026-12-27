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
    // EXIF orientation 8 turns the row into a column.
    use image::ImageEncoder as _;
    let tiff = b"MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x08\0\0\0\0\0\0";
    let mut png = Vec::new();
    let mut enc = image::codecs::png::PngEncoder::new(&mut png);
    enc.set_exif_metadata(tiff.to_vec()).unwrap();
    let rgb = image::ExtendedColorType::Rgb8;
    enc.write_image(&[1, 2, 3, 4, 5, 6], 2, 1, rgb).unwrap();
    let dec = decode_image(&png).unwrap();
    assert_eq!((dec.width, dec.height), (1, 2));
    assert_eq!(dec.pixels, [4, 5, 6, 1, 2, 3]);
}

#[test]
fn room_refuses_overflow() {
    let mut room = Room::new(8);
    room.take(5).unwrap();
    room.take(3).unwrap();
    let err = room.take(1).unwrap_err().to_string();
    assert_eq!(
        err,
        "the images do not fit in the 8 context tokens the text leaves"
    );
}
