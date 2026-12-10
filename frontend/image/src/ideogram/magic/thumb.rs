//! Pillow `Image.thumbnail` on RGB with its default `reducing_gap`.

use tessera_tasks::vision::{RgbImage, resize_bicubic};

const PRECISION: u32 = 22;
const REDUCING_GAP: f64 = 2.0;

/// Pillow's thumbnail size, or `None` if the image fits.
pub(crate) fn thumbnail_size(w: usize, h: usize, side: usize) -> Option<(usize, usize)> {
    if side >= w && side >= h {
        return None;
    }
    let aspect = w as f64 / h as f64;
    let s = side as f64;
    // Ties pick the floor, as Python `min` does.
    let round = |n: f64, key: &dyn Fn(f64) -> f64| {
        let (lo, hi) = (n.floor(), n.ceil());
        let pick = if key(hi) < key(lo) { hi } else { lo };
        (pick as usize).max(1)
    };
    if 1.0 >= aspect {
        let x = round(s * aspect, &|n| (aspect - n / s).abs());
        return Some((x, side));
    }
    let y = round(s / aspect, &|n| {
        if n == 0.0 {
            0.0
        } else {
            (aspect - s / n).abs()
        }
    });
    Some((side, y))
}

/// `image.thumbnail((side, side))` on an RGB image.
pub(crate) fn thumbnail(im: &RgbImage, side: usize) -> RgbImage {
    let Some((ow, oh)) = thumbnail_size(im.width, im.height, side) else {
        return im.clone();
    };
    let factor =
        |from: usize, to: usize| ((from as f64 / to as f64 / REDUCING_GAP) as usize).max(1);
    let (fx, fy) = (factor(im.width, ow), factor(im.height, oh));
    if fx == 1 && fy == 1 {
        return resized(im, ow, oh);
    }
    let small = reduce(im, fx, fy);
    // Pillow keeps the reduced box in float.
    let box_w = (im.width as f64 / fx as f64) as f32;
    let box_h = (im.height as f64 / fy as f64) as f32;
    if box_w == small.width as f32 && box_h == small.height as f32 {
        return resized(&small, ow, oh);
    }
    let horiz = pass(&small.pixels, small.width, &taps(small.width, box_w, ow));
    let cols = transpose(&horiz, ow, small.height);
    let vert = pass(&cols, small.height, &taps(small.height, box_h, oh));
    RgbImage {
        width: ow,
        height: oh,
        pixels: transpose(&vert, oh, ow),
    }
}

fn resized(im: &RgbImage, ow: usize, oh: usize) -> RgbImage {
    RgbImage {
        width: ow,
        height: oh,
        pixels: resize_bicubic(&im.pixels, im.width, im.height, ow, oh),
    }
}

/// Pillow `Image.reduce`: mean of each block, fixed-point as in `Reduce.c`.
fn reduce(im: &RgbImage, fx: usize, fy: usize) -> RgbImage {
    let (w, h) = (im.width, im.height);
    let (ow, oh) = (w.div_ceil(fx), h.div_ceil(fy));
    let mut out = vec![0u8; ow * oh * 3];
    for oy in 0..oh {
        let rows = oy * fy..((oy + 1) * fy).min(h);
        for ox in 0..ow {
            let cols = ox * fx..((ox + 1) * fx).min(w);
            let n = (rows.len() * cols.len()) as u32;
            let scale = (4_294_967_296.0f32 / (256 * n) as f32) as u32;
            let mut sums = [n / 2; 3];
            for y in rows.clone() {
                for x in cols.clone() {
                    let at = (y * w + x) * 3;
                    for (c, sum) in sums.iter_mut().enumerate() {
                        *sum += u32::from(im.pixels[at + c]);
                    }
                }
            }
            let at = (oy * ow + ox) * 3;
            for (c, sum) in sums.into_iter().enumerate() {
                out[at + c] = ((sum * scale) >> 24) as u8;
            }
        }
    }
    RgbImage {
        width: ow,
        height: oh,
        pixels: out,
    }
}

fn bicubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
    } else {
        0.0
    }
}

/// Pillow `precompute_coeffs` over the box `0..end` of `size` pixels.
fn taps(size: usize, end: f32, out: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = f64::from(end) / out as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let inv = 1.0 / filter_scale;
    let mut all = Vec::with_capacity(out);
    for xx in 0..out {
        let center = (xx as f64 + 0.5) * scale;
        let lo = ((center - support + 0.5) as i64).max(0);
        let hi = ((center + support + 0.5) as i64).min(size as i64);
        let mut w: Vec<f64> = (lo..hi)
            .map(|x| bicubic((x as f64 - center + 0.5) * inv))
            .collect();
        let sum: f64 = w.iter().sum();
        if sum != 0.0 {
            w.iter_mut().for_each(|v| *v /= sum);
        }
        let fixed = w
            .iter()
            .map(|&v| {
                let q = v * f64::from(1u32 << PRECISION);
                (if v < 0.0 { q - 0.5 } else { q + 0.5 }) as i32
            })
            .collect();
        all.push((lo as usize, fixed));
    }
    all
}

/// One 8-bit resampling pass along each row.
fn pass(src: &[u8], width: usize, taps: &[(usize, Vec<i32>)]) -> Vec<u8> {
    let mut out = vec![0u8; src.len() / width * taps.len()];
    for (row, dst) in src
        .chunks_exact(width * 3)
        .zip(out.chunks_exact_mut(taps.len() * 3))
    {
        for (px, (lo, k)) in dst.as_chunks_mut::<3>().0.iter_mut().zip(taps) {
            let mut acc = [1i32 << (PRECISION - 1); 3];
            for (i, &kv) in k.iter().enumerate() {
                let at = (lo + i) * 3;
                for (c, a) in acc.iter_mut().enumerate() {
                    *a += i32::from(row[at + c]) * kv;
                }
            }
            for (o, a) in px.iter_mut().zip(acc) {
                *o = (a >> PRECISION).clamp(0, 255) as u8;
            }
        }
    }
    out
}

/// Swaps rows and columns of a packed RGB image.
fn transpose(src: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    for y in 0..height {
        for x in 0..width {
            let (from, to) = ((y * width + x) * 3, (x * height + y) * 3);
            out[to..to + 3].copy_from_slice(&src[from..from + 3]);
        }
    }
    out
}
