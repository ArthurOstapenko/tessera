use crate::snapback::*;
use tessera_tasks::vision::RgbImage;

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
        assert!(
            got.abs_diff(sum) <= TOL,
            "case {name}: sum {got}, want {sum}"
        );
        assert!(
            got_w.abs_diff(weighted) <= TOL * 251,
            "case {name}: weighted {got_w}, want {weighted}"
        );
        for &(_, x, y, want) in PIXELS.iter().filter(|p| p.0 == case) {
            let i = (y * res.width + x) * 3;
            let px = &res.pixels[i..i + 3];
            let near = px.iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= 1);
            assert!(near, "case {name} at ({x}, {y}): {px:?}, want {want:?}");
        }
    }
}
