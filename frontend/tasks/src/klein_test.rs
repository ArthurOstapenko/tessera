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
    for (width, height) in [(1, 1), (7, 5), (128, 130)] {
        let rgba: Vec<u8> = (0..width * height * 4)
            .map(|i| if i % 4 == 3 { 255 } else { (i * 19 + 3) as u8 })
            .collect();
        let bytes = encode(&Image {
            width,
            height,
            rgba: rgba.clone(),
        });
        // Opaque images encode as 3-channel RGB (PNG color type 2).
        assert_eq!(bytes[25], 2);
        let dec = crate::vision::decode_image(&bytes).unwrap();
        assert_eq!((dec.width, dec.height), (width, height));
        assert_eq!(
            dec.pixels,
            rgba.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| &c[..3])
                .copied()
                .collect::<Vec<_>>()
        );
    }
    // Non-opaque images preserve alpha using RGBA (PNG color type 6).
    let mut translucent = vec![128u8; 4 * 4 * 4];
    translucent[3] = 64;
    let bytes = encode(&Image {
        width: 4,
        height: 4,
        rgba: translucent,
    });
    assert_eq!(bytes[25], 6);
    let dec = crate::vision::decode_image(&bytes).unwrap();
    assert_eq!((dec.width, dec.height), (4, 4));
}
