use crate::api::Image;
use crate::klein::sigmas;
use crate::png::encode;

/// Diffusers' schedule for 512x512 in 4 steps.
#[test]
fn shifted_sigmas() {
    let want = [1.0, 0.958_085, 0.883_982, 0.717_497, 0.0];
    for (got, want) in sigmas(1024, 4).iter().zip(want) {
        assert!((got - want).abs() < 1e-6, "{got} against {want}");
    }
}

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
        let bytes = png(width, height, rgba.clone());
        // Opaque images encode as 3-channel RGB (PNG color type 2).
        assert_eq!(bytes[25], 2);
        let dec = decode(&bytes);
        assert_eq!((dec.width(), dec.height()), (width as u32, height as u32));
        assert_eq!(dec.into_raw(), rgba);
    }
    // Translucent images keep alpha as RGBA (PNG color type 6).
    let mut translucent = vec![128u8; 4 * 4 * 4];
    translucent[3] = 64;
    let bytes = png(4, 4, translucent.clone());
    assert_eq!(bytes[25], 6);
    assert_eq!(decode(&bytes).into_raw(), translucent);
    // Deflated: flat white 256x256 needs under 4 KB.
    assert!(png(256, 256, vec![255; 1 << 18]).len() < 4096);
}
