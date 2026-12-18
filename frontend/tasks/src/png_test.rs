use crate::api::Image;
use crate::png::encode;

#[test]
fn png_round_trip() {
    let png = |width, height, rgba: Vec<u8>| {
        encode(&Image {
            width,
            height,
            rgba,
        })
    };
    let decode = |bytes: &[u8]| image::load_from_memory(bytes).unwrap().into_rgba8();
    for (width, height) in [(1, 1), (7, 5), (128, 130)] {
        let rgba: Vec<u8> = (0..width * height * 4)
            .map(|i| if i % 4 == 3 { 255 } else { (i * 19 + 3) as u8 })
            .collect();
        let bytes = png(width, height, rgba.clone()).unwrap();
        // Opaque images encode as 3-channel RGB (PNG color type 2).
        assert_eq!(bytes[25], 2);
        let dec = decode(&bytes);
        assert_eq!((dec.width(), dec.height()), (width as u32, height as u32));
        assert_eq!(dec.into_raw(), rgba);
    }
    // Translucent images keep alpha as RGBA (PNG color type 6).
    let mut translucent = vec![128u8; 4 * 4 * 4];
    translucent[3] = 64;
    let bytes = png(4, 4, translucent.clone()).unwrap();
    assert_eq!(bytes[25], 6);
    assert_eq!(decode(&bytes).into_raw(), translucent);
    // Deflated: flat white 256x256 needs under 4 KB.
    assert!(png(256, 256, vec![255; 1 << 18]).unwrap().len() < 4096);
    // A short buffer and an empty image fail.
    assert!(png(2, 2, vec![0; 3]).is_err() && png(0, 0, Vec::new()).is_err());
}
