use crate::snapback::*;
use tessera_tasks::vision::RgbImage;

#[test]
fn snapback_preserves_edit() {
    let (w, h) = (64, 64);
    let ref_img = RgbImage {
        width: w,
        height: h,
        pixels: vec![100u8; w * h * 3],
    };
    let mut out_img = ref_img.clone();
    // Unchanged image returns reference verbatim.
    let same = diff_snapback(&out_img, &ref_img, None, None, SnapbackParams::default());
    assert_eq!(same.pixels, ref_img.pixels);

    // Center square stays edited while corners snap back.
    for y in 20..44 {
        for x in 20..44 {
            let i = (y * w + x) * 3;
            out_img.pixels[i] = 240;
            out_img.pixels[i + 1] = 20;
            out_img.pixels[i + 2] = 20;
        }
    }
    let params = SnapbackParams {
        feather: 8.0,
        blur: 2.0,
        shade_match: false,
        ..SnapbackParams::default()
    };
    let blended = diff_snapback(&out_img, &ref_img, None, None, params);
    let center = (32 * w + 32) * 3;
    assert_eq!(&blended.pixels[center..center + 3], &[240, 20, 20]);
    assert_eq!(&blended.pixels[0..3], &[100, 100, 100]);
}

#[test]
fn lab_roundtrip_is_accurate() {
    for &(r, g, b) in &[(0, 0, 0), (255, 255, 255), (200, 40, 90), (12, 180, 220)] {
        let back = lab_to_rgb_u8(rgb_u8_to_lab(r, g, b));
        assert!((back[0] as i32 - r as i32).abs() <= 1);
        assert!((back[1] as i32 - g as i32).abs() <= 1);
        assert!((back[2] as i32 - b as i32).abs() <= 1);
    }
}
