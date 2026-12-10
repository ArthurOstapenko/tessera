//! Pure-Rust Snapback blending for image-to-image editing.

use std::sync::LazyLock;
use tessera_tasks::vision::{RgbImage, resize_lanczos};

const CHANGE_THRESHOLD: f32 = 15.0;
const BLUR_SIGMA: f32 = 8.0;
const FEATHER: f32 = 60.0;
const PARALLEL_PIXELS: usize = 65_536;
const MAX_THREADS: usize = 16;
const LIN_LUT_N: usize = 8192;

static SRGB_TO_LIN: LazyLock<[f32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let u = i as f32 / 255.0;
        if u <= 0.04045 {
            u / 12.92
        } else {
            ((u + 0.055) / 1.055).powf(2.4)
        }
    })
});

static LIN_TO_SRGB_U8: LazyLock<[u8; LIN_LUT_N + 1]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let u = (i as f32 / LIN_LUT_N as f32).clamp(0.0, 1.0);
        let s = if u <= 0.0031308 {
            u * 12.92
        } else {
            1.055 * u.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round().clamp(0.0, 255.0) as u8
    })
});

/// Tunable parameters for [`diff_snapback`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SnapbackParams {
    pub change_thr: f32,
    pub blur: f32,
    pub feather: f32,
    pub shade_match: bool,
}

impl Default for SnapbackParams {
    fn default() -> Self {
        Self {
            change_thr: CHANGE_THRESHOLD,
            blur: BLUR_SIGMA,
            feather: FEATHER,
            shade_match: true,
        }
    }
}

/// Optional grayscale mask where values > 127 mark edited pixels.
pub(crate) struct GrayMask {
    pub width: usize,
    pub height: usize,
    pub luma: Vec<u8>,
}

fn worker_count(pixels: usize, units: usize) -> usize {
    if pixels < PARALLEL_PIXELS || units <= 1 {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(MAX_THREADS)
        .min(units)
}

/// Reflect-101 border index matching OpenCV `BORDER_REFLECT_101`.
#[inline]
fn reflect101(mut i: isize, len: isize) -> usize {
    if len <= 1 {
        return 0;
    }
    while i < 0 || i >= len {
        if i < 0 {
            i = -i;
        }
        if i >= len {
            i = 2 * len - 2 - i;
        }
    }
    i as usize
}

/// Separable Gaussian blur matching `cv2.GaussianBlur(img, (0, 0), sigma)`.
fn gaussian_blur(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let half = ((sigma as f64 * 4.0).round() as usize).max(1);
    let ksize = 2 * half + 1;
    let mut kernel = vec![0.0f32; ksize];
    let inv2s2 = 1.0 / (2.0 * (sigma as f64) * (sigma as f64));
    let mut sum = 0.0f64;
    for (i, slot) in kernel.iter_mut().enumerate().take(ksize) {
        let x = i as isize - half as isize;
        let v = (-(x * x) as f64 * inv2s2).exp();
        *slot = v as f32;
        sum += v;
    }
    for k in &mut kernel {
        *k = (*k as f64 / sum) as f32;
    }

    let wi = w as isize;
    let hi = h as isize;
    let half_i = half as isize;
    let threads = worker_count(w * h, h);
    let rows_per = h.div_ceil(threads);

    let mut tmp = vec![0.0f32; w * h];
    let k_ref = &kernel;
    let blur_horiz = |y0: usize, chunk: &mut [f32]| {
        let left_end = half.min(w);
        let right_start = w.saturating_sub(half).max(left_end);
        for (dy, drow) in chunk.chunks_exact_mut(w).enumerate() {
            let srow = &src[(y0 + dy) * w..(y0 + dy + 1) * w];
            for (x, dst) in drow[..left_end].iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (ki, &kv) in k_ref.iter().enumerate() {
                    let sx = reflect101(x as isize + ki as isize - half_i, wi);
                    acc += srow[sx] * kv;
                }
                *dst = acc;
            }
            for x in left_end..right_start {
                let win = &srow[x - half..x - half + ksize];
                let mut acc = 0.0f32;
                for (&sv, &kv) in win.iter().zip(k_ref) {
                    acc += sv * kv;
                }
                drow[x] = acc;
            }
            for (dx, dst) in drow[right_start..].iter_mut().enumerate() {
                let x = right_start + dx;
                let mut acc = 0.0f32;
                for (ki, &kv) in k_ref.iter().enumerate() {
                    let sx = reflect101(x as isize + ki as isize - half_i, wi);
                    acc += srow[sx] * kv;
                }
                *dst = acc;
            }
        }
    };
    if threads <= 1 {
        blur_horiz(0, &mut tmp);
    } else {
        std::thread::scope(|s| {
            for (ti, chunk) in tmp.chunks_mut(rows_per * w).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || blur_horiz(y0, chunk));
            }
        });
    }

    let mut out = vec![0.0f32; w * h];
    let tmp_ref = &tmp;
    let blur_vert = |y0: usize, chunk: &mut [f32]| {
        for (dy, drow) in chunk.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            for (ki, &kv) in k_ref.iter().enumerate() {
                let sy = reflect101(y as isize + ki as isize - half_i, hi);
                let srow = &tmp_ref[sy * w..(sy + 1) * w];
                for (d, &sv) in drow.iter_mut().zip(srow) {
                    *d += sv * kv;
                }
            }
        }
    };
    if threads <= 1 {
        blur_vert(0, &mut out);
    } else {
        std::thread::scope(|s| {
            for (ti, chunk) in out.chunks_mut(rows_per * w).enumerate() {
                let y0 = ti * rows_per;
                s.spawn(move || blur_vert(y0, chunk));
            }
        });
    }
    out
}

/// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher).
fn edt_1d(f: &[f32], n: usize, v: &mut [usize], z: &mut [f32], out: &mut [f32]) {
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        let qf = q as f32;
        loop {
            let vk = v[k] as f32;
            let s = ((fq + qf * qf) - (f[v[k]] + vk * vk)) / (2.0 * (qf - vk));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    let mut k = 0usize;
    for (q, dst) in out.iter_mut().enumerate().take(n) {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let d = qf - v[k] as f32;
        *dst = d * d + f[v[k]];
    }
}

/// Cache-blocked parallel matrix transpose from `[rows, cols]` to `[cols, rows]`.
fn transpose_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    const TILE: usize = 32;
    let threads = worker_count(rows * cols, cols.div_ceil(TILE));
    let cols_per = cols.div_ceil(threads).next_multiple_of(TILE).max(TILE);
    let work = |c0: usize, out_slice: &mut [f32]| {
        let nc = out_slice.len() / rows;
        for r0 in (0..rows).step_by(TILE) {
            let r1 = (r0 + TILE).min(rows);
            for dc0 in (0..nc).step_by(TILE) {
                let dc1 = (dc0 + TILE).min(nc);
                for r in r0..r1 {
                    let sbase = r * cols + c0;
                    for dc in dc0..dc1 {
                        out_slice[dc * rows + r] = src[sbase + dc];
                    }
                }
            }
        }
    };
    if threads <= 1 {
        work(0, &mut dst);
    } else {
        std::thread::scope(|s| {
            for (ti, chunk) in dst.chunks_mut(cols_per * rows).enumerate() {
                let c0 = ti * cols_per;
                s.spawn(move || work(c0, chunk));
            }
        });
    }
    dst
}

/// Exact O(W*H) L2 distance to the nearest true pixel.
fn distance_to_core(core: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f32 = 1e20;
    let mut trans = vec![0.0f32; w * h];
    for y in 0..h {
        let row = &core[y * w..(y + 1) * w];
        for (x, &is_core) in row.iter().enumerate() {
            trans[x * h + y] = if is_core { 0.0 } else { INF };
        }
    }
    let t_col = worker_count(w * h, w);
    let cols_per = w.div_ceil(t_col);
    let col_pass = |chunk: &mut [f32]| {
        let mut v = vec![0usize; h];
        let mut z = vec![0.0f32; h + 1];
        let mut out = vec![0.0f32; h];
        for col in chunk.chunks_exact_mut(h) {
            edt_1d(col, h, &mut v, &mut z, &mut out);
            col.copy_from_slice(&out);
        }
    };
    if t_col <= 1 {
        col_pass(&mut trans);
    } else {
        std::thread::scope(|s| {
            for chunk in trans.chunks_mut(cols_per * h) {
                s.spawn(move || col_pass(chunk));
            }
        });
    }

    let mut grid = transpose_f32(&trans, w, h);
    let t_row = worker_count(w * h, h);
    let rows_per = h.div_ceil(t_row);
    let row_pass = |chunk: &mut [f32]| {
        let mut v = vec![0usize; w];
        let mut z = vec![0.0f32; w + 1];
        let mut out = vec![0.0f32; w];
        for row in chunk.chunks_exact_mut(w) {
            edt_1d(row, w, &mut v, &mut z, &mut out);
            for (dst, &sq) in row.iter_mut().zip(&out) {
                *dst = sq.sqrt();
            }
        }
    };
    if t_row <= 1 {
        row_pass(&mut grid);
    } else {
        std::thread::scope(|s| {
            for chunk in grid.chunks_mut(rows_per * w) {
                s.spawn(move || row_pass(chunk));
            }
        });
    }
    grid
}

#[inline]
fn linear_to_srgb_u8(u: f32) -> u8 {
    let idx = (u.clamp(0.0, 1.0) * LIN_LUT_N as f32).round() as usize;
    LIN_TO_SRGB_U8[idx]
}

#[inline]
fn lab_f(t: f32) -> f32 {
    const DELTA3: f32 = 0.008_856_452;
    if t > DELTA3 {
        t.cbrt()
    } else {
        7.787_037 * t + 16.0 / 116.0
    }
}

#[inline]
fn lab_inv_f(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    if t > DELTA {
        t * t * t
    } else {
        3.0 * DELTA * DELTA * (t - 4.0 / 29.0)
    }
}

/// Converts sRGB `[0..255]` pixel to CIE L*a*b* (D65).
#[inline]
pub(crate) fn rgb_u8_to_lab(r: u8, g: u8, b: u8) -> [f32; 3] {
    let lut = &*SRGB_TO_LIN;
    let rl = lut[usize::from(r)];
    let gl = lut[usize::from(g)];
    let bl = lut[usize::from(b)];
    let x = (0.412_456_4 * rl + 0.357_576_1 * gl + 0.180_437_5 * bl) / 0.950_456;
    let y = 0.212_672_9 * rl + 0.715_152_2 * gl + 0.072_175_0 * bl;
    let z = (0.019_333_9 * rl + 0.119_192 * gl + 0.950_304_1 * bl) / 1.088_754;
    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Converts CIE L*a*b* (D65) back to sRGB `[0..255]`.
#[inline]
pub(crate) fn lab_to_rgb_u8(lab: [f32; 3]) -> [u8; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let x = 0.950_456 * lab_inv_f(fx);
    let y = lab_inv_f(fy);
    let z = 1.088_754 * lab_inv_f(fz);
    let rl = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    let gl = -0.969_266 * x + 1.876_010_8 * y + 0.041_556_0 * z;
    let bl = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;
    [
        linear_to_srgb_u8(rl),
        linear_to_srgb_u8(gl),
        linear_to_srgb_u8(bl),
    ]
}

fn fit_rgb(img: &RgbImage, w: usize, h: usize) -> Vec<u8> {
    if img.width == w && img.height == h {
        img.pixels.clone()
    } else {
        resize_lanczos(&img.pixels, img.width, img.height, w, h)
    }
}

fn nearest_mask(mask: &GrayMask, w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h {
        let sy = (y * mask.height / h).min(mask.height - 1);
        for x in 0..w {
            let sx = (x * mask.width / w).min(mask.width - 1);
            out[y * w + x] = mask.luma[sy * mask.width + sx] > 127;
        }
    }
    out
}

/// Restores pixels unchanged by the edit from `reference`.
pub(crate) fn diff_snapback(
    output: &RgbImage,
    reference: &RgbImage,
    mask: Option<&GrayMask>,
    change_reference: Option<&RgbImage>,
    params: SnapbackParams,
) -> RgbImage {
    let (w, h) = (output.width, output.height);
    let n = w * h;
    let ref_rgb = fit_rgb(reference, w, h);
    let cref_owned = change_reference.map(|cr| fit_rgb(cr, w, h));
    let cref_rgb = cref_owned.as_deref().unwrap_or(&ref_rgb);

    let mut diff = vec![0.0f32; n];
    for (i, d) in diff.iter_mut().enumerate() {
        let o = &output.pixels[i * 3..i * 3 + 3];
        let c = &cref_rgb[i * 3..i * 3 + 3];
        *d = ((o[0] as f32 - c[0] as f32).abs()
            + (o[1] as f32 - c[1] as f32).abs()
            + (o[2] as f32 - c[2] as f32).abs())
            * (1.0 / 3.0);
    }
    if params.blur > 0.0 {
        diff = gaussian_blur(&diff, w, h, params.blur);
    }
    let mut core: Vec<bool> = diff.iter().map(|&v| v >= params.change_thr).collect();
    if let Some(m) = mask
        && m.width > 0
        && m.height > 0
    {
        let m_bits = nearest_mask(m, w, h);
        for (c, mb) in core.iter_mut().zip(m_bits) {
            *c |= mb;
        }
    }
    if !core.iter().any(|&c| c) {
        return RgbImage {
            width: w,
            height: h,
            pixels: ref_rgb,
        };
    }

    let need_dist = params.feather > 0.0 || params.shade_match;
    let dist = need_dist.then(|| distance_to_core(&core, w, h));
    let alpha: Vec<f32> = if params.feather > 0.0 {
        let inv_f = 1.0 / params.feather;
        dist.as_ref()
            .expect("computed dist")
            .iter()
            .map(|&d| {
                let a = (1.0 - d * inv_f).clamp(0.0, 1.0);
                a * a * (3.0 - 2.0 * a)
            })
            .collect()
    } else {
        core.iter().map(|&c| if c { 1.0 } else { 0.0 }).collect()
    };

    let delta = if params.shade_match {
        let radius = params.feather.round().max(1.0);
        let d_ref = dist.as_ref().expect("computed dist");
        let threads = worker_count(n, h);
        let per = n.div_ceil(threads);
        let reduce = |lo: usize, hi: usize| -> ([f64; 3], [f64; 3], usize) {
            let mut s_out = [0.0f64; 3];
            let mut s_ref = [0.0f64; 3];
            let mut cnt = 0usize;
            for i in lo..hi {
                if !core[i] && d_ref[i] <= radius {
                    let p = i * 3;
                    let lo_lab =
                        rgb_u8_to_lab(output.pixels[p], output.pixels[p + 1], output.pixels[p + 2]);
                    let lr_lab = rgb_u8_to_lab(ref_rgb[p], ref_rgb[p + 1], ref_rgb[p + 2]);
                    for c in 0..3 {
                        s_out[c] += lo_lab[c] as f64;
                        s_ref[c] += lr_lab[c] as f64;
                    }
                    cnt += 1;
                }
            }
            (s_out, s_ref, cnt)
        };
        let (ring_out, ring_ref, ring_cnt) = if threads <= 1 {
            reduce(0, n)
        } else {
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..threads)
                    .map(|ti| {
                        let lo = (ti * per).min(n);
                        let hi = ((ti + 1) * per).min(n);
                        s.spawn(move || reduce(lo, hi))
                    })
                    .collect();
                let mut tot = ([0.0f64; 3], [0.0f64; 3], 0usize);
                for h in handles {
                    let (so, sr, c) = h.join().expect("ring worker");
                    for k in 0..3 {
                        tot.0[k] += so[k];
                        tot.1[k] += sr[k];
                    }
                    tot.2 += c;
                }
                tot
            })
        };
        (ring_cnt > 50).then(|| {
            [
                ((ring_ref[0] - ring_out[0]) / ring_cnt as f64) as f32,
                ((ring_ref[1] - ring_out[1]) / ring_cnt as f64) as f32,
                ((ring_ref[2] - ring_out[2]) / ring_cnt as f64) as f32,
            ]
        })
    } else {
        None
    };

    let mut pixels = vec![0u8; n * 3];
    let threads = worker_count(n, h);
    let per = n.div_ceil(threads);
    let out_px = &output.pixels;
    let ref_px = &ref_rgb;
    let alpha_ref = &alpha;
    let blend = |i0: usize, dst: &mut [u8]| {
        for (di, px) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let i = i0 + di;
            let p = i * 3;
            let a = alpha_ref[i];
            if a <= 0.0 {
                px.copy_from_slice(&ref_px[p..p + 3]);
                continue;
            }
            let src = if let Some(d) = delta {
                let mut lab = rgb_u8_to_lab(out_px[p], out_px[p + 1], out_px[p + 2]);
                lab[0] += d[0];
                lab[1] += d[1];
                lab[2] += d[2];
                lab_to_rgb_u8(lab)
            } else {
                [out_px[p], out_px[p + 1], out_px[p + 2]]
            };
            if a >= 1.0 {
                *px = src;
                continue;
            }
            let ia = 1.0 - a;
            for c in 0..3 {
                let v = ref_px[p + c] as f32 * ia + src[c] as f32 * a;
                px[c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    };
    if threads <= 1 {
        blend(0, &mut pixels);
    } else {
        std::thread::scope(|s| {
            for (ti, chunk) in pixels.chunks_mut(per * 3).enumerate() {
                let i0 = ti * per;
                s.spawn(move || blend(i0, chunk));
            }
        });
    }
    RgbImage {
        width: w,
        height: h,
        pixels,
    }
}
