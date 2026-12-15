use crate::snapback::*;
use tessera_engine::codec::RgbImage;

/// Byte levels allowed for targets without fused multiply-add.
const TOL: u64 = 8;

/// Python reference byte sums and position-weighted sums per case.
const SUMS: [(u8, u64, u64); 3] = [
    (b'a', 11_948_581, 1_506_183_265),
    (b'b', 10_714_708, 1_350_268_943),
    (b'c', 18_901_227, 2_381_142_751),
];

/// Python reference pixels as case, x, y and RGB.
const PIXELS: [(u8, usize, usize, [u8; 3]); 12] = [
    (b'a', 95, 75, [150, 182, 211]),
    (b'a', 50, 75, [66, 115, 42]),
    (b'a', 140, 40, [189, 64, 157]),
    (b'a', 5, 150, [6, 240, 15]),
    (b'b', 140, 40, [68, 155, 87]),
    (b'b', 47, 96, [70, 168, 167]),
    (b'b', 110, 40, [144, 71, 26]),
    (b'b', 180, 140, [242, 237, 223]),
    (b'c', 150, 115, [214, 45, 45]),
    (b'c', 90, 115, [97, 142, 79]),
    (b'c', 210, 160, [204, 116, 244]),
    (b'c', 10, 10, [10, 8, 30]),
];

fn mix(x: usize, y: usize, c: usize) -> i32 {
    let v = (x as u32).wrapping_mul(73_856_093)
        ^ (y as u32).wrapping_mul(19_349_663)
        ^ (c as u32).wrapping_mul(83_492_791);
    let v = (v ^ (v >> 13)).wrapping_mul(0x5bd1_e995);
    ((v ^ (v >> 15)) & 255) as i32
}

fn image(w: usize, h: usize, px: Vec<i32>) -> RgbImage {
    RgbImage {
        width: w,
        height: h,
        pixels: px.into_iter().map(|v| v.clamp(0, 255) as u8).collect(),
    }
}

/// Builds reference, output, change reference and mask for one case.
fn golden_case(case: u8) -> (RgbImage, RgbImage, Option<RgbImage>, Option<GrayMask>) {
    let (w, h, shift, seed) = match case {
        b'a' => (192, 160, [5, -3, 2], Some(0)),
        b'b' => (190, 150, [-4, 6, 3], Some(3)),
        _ => (256, 200, [7, 2, -5], None),
    };
    let (mut refp, mut out, mut cref) = (Vec::new(), Vec::new(), Vec::new());
    for y in 0..h {
        for x in 0..w {
            let noise = |c: usize, k: usize| ((x * 13 + y * 29 + c * 17 + k) % 7) as i32 - 3;
            let base: [i32; 3] = if case == b'c' {
                std::array::from_fn(|c| mix(x, y, c))
            } else {
                [
                    x * 255 / (w - 1),
                    y * 255 / (h - 1),
                    (x * 3 + y * 5 + (x * y) % 61) % 256,
                ]
                .map(|v| v as i32)
            };
            let mut o: [i32; 3] =
                std::array::from_fn(|c| base[c] + shift[c] + seed.map_or(0, |k| noise(c, k)));
            let (xi, yi) = (x as i32, y as i32);
            match case {
                b'a' if (60..130).contains(&x) && (50..100).contains(&y) => {
                    o = [250 - xi, 30 + 2 * yi, (xi * yi) % 256];
                }
                b'b' if (xi - 140).pow(2) + (yi - 40).pow(2) < 625 => {
                    o = [20 + xi % 50, 200 - yi, 90];
                }
                b'c' if (100..200).contains(&x) && (80..150).contains(&y) => {
                    o = [mix(y, x, 9), 255 - base[1], 40];
                }
                _ => {}
            }
            refp.extend(base);
            out.extend(o);
            cref.extend((0..3).map(|c| base[c] + noise(c, 5).div_euclid(2)));
        }
    }
    if case != b'b' {
        return (image(w, h, refp), image(w, h, out), None, None);
    }
    let mut luma = Vec::new();
    for y in 0..47 {
        for x in 0..61 {
            let inside = (x - 15) * (x - 15) + (y - 30) * (y - 30) < 100;
            luma.push(if inside {
                255
            } else {
                ((x * 5 + y * 3) % 129) as u8
            });
        }
    }
    let mask = GrayMask {
        width: 61,
        height: 47,
        luma,
        alpha: false,
    };
    (
        image(w, h, refp),
        image(w, h, out),
        Some(image(w, h, cref)),
        Some(mask),
    )
}

#[test]
fn snapback_matches_reference() {
    let params = SnapbackParams::default();
    for (case, sum, weighted) in SUMS {
        let (reference, output, cref, mask) = golden_case(case);
        let same = diff_snapback(&reference, &reference, None, None, params);
        assert_eq!(same.pixels, reference.pixels);

        let res = diff_snapback(&output, &reference, mask.as_ref(), cref.as_ref(), params);
        let mut got = 0u64;
        let mut got_w = 0u64;
        for (i, &v) in res.pixels.iter().enumerate() {
            got += u64::from(v);
            got_w += u64::from(v) * (i as u64 % 251 + 1);
        }
        let name = case as char;
        let near = got.abs_diff(sum) <= TOL;
        assert!(near, "case {name}: sum {got}, want {sum}");
        let near = got_w.abs_diff(weighted) <= TOL * 251;
        assert!(near, "case {name}: weighted {got_w}, want {weighted}");
        for &(_, x, y, want) in PIXELS.iter().filter(|p| p.0 == case) {
            let i = (y * res.width + x) * 3;
            let px = &res.pixels[i..i + 3];
            let near = px.iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= 1);
            assert!(near, "case {name} at ({x}, {y}): {px:?}, want {want:?}");
        }
    }
}

/// A fitted edit restores detail the upscale lost.
#[test]
fn fitted_edits_detail() {
    use tessera_engine::codec::{resize_bicubic as cubic, resize_lanczos as lanczos};
    let (w, h, sw, sh) = (720, 450, 320, 200);
    // Small dark glyph dots on white, as text.
    let ink = |i: usize| i / w % 12 < 9 && i % w % 7 < 5 && mix(i % w, i / w, 0) % 3 == 0;
    let px = (0..w * h).flat_map(|i| [if ink(i) { 30 } else { 250 }; 3]);
    let page = image(w, h, px.collect());
    let fit = |px: Vec<u8>, (w, h)| image(w, h, px.into_iter().map(i32::from).collect());
    let probe = fit(lanczos(&page.pixels, w, h, sw, sh), (sw, sh));
    let mut small = fit(cubic(&page.pixels, w, h, sw, sh), (sw, sh));
    for y in 80..110 {
        small.pixels[(y * sw + 200) * 3..][..120].copy_from_slice(&[230, 20, 20].repeat(40));
    }
    let out = fit(cubic(&small.pixels, sw, sh, w, h), (w, h));
    let kept = |res: &RgbImage| {
        let far = (0..w * h).filter(|i| i % w < 300 || i / w > 360);
        let same = far.filter(|&i| res.pixels[i * 3..][..3] == page.pixels[i * 3..][..3]);
        same.count() as f64 / (w * h - (w - 300) * 361) as f64
    };
    let params = SnapbackParams::default();
    let res = small_snapback(&out, &page, None, (&small, &probe), params);
    let edit = &res.pixels[(214 * w + 495) * 3..][..3];
    assert!(kept(&res) == 1.0 && edit[0] > 200 && edit[1] < 60);
    let full = diff_snapback(&out, &page, None, None, params);
    assert!(kept(&full) < 0.5, "{}", kept(&full));
}

/// Clear masks keep outside pixels. Small parts reach full weight.
#[test]
fn mask_keeps_outside() {
    let (w, h) = (96, 64);
    let part = |i: usize| matches!((i % w, i / w), (20..76, 8..56) | (84..90, 30..36));
    let base = |i: usize| [i % w * 2 + 40, i / w * 3 + 30, 200 - i % w].map(|v| v as i32);
    let reference = image(w, h, (0..w * h).flat_map(base).collect());
    let edited = |i| [[60, 220, 90], base(i).map(|v| v + 9)][usize::from(!part(i))];
    let output = image(w, h, (0..w * h).flat_map(edited).collect());
    let (luma, alpha) = ((0..w * h).map(|i| 255 * u8::from(part(i))).collect(), true);
    let (width, height) = (w, h);
    let mask = GrayMask {
        width,
        height,
        luma,
        alpha,
    };
    let params = SnapbackParams::default();
    let res = diff_snapback(&output, &reference, Some(&mask), None, params);
    let (got, want) = (&res.pixels, &reference.pixels);
    let gap = |i: usize| (0..3).fold(0, |m, c| m.max(got[i * 3 + c].abs_diff(want[i * 3 + c])));
    assert!((0..w * h).all(|i| part(i) || gap(i) == 0));
    // Near the reference at the edge, the edit further in.
    assert!(gap(30 * w + 20) <= 3 && gap(32 * w + 48) >= 60 && gap(33 * w + 87) >= 60);
}
