//! Snapback blending that matches the Python and OpenCV 5.1 reference.

use std::ops::Range;
use std::sync::LazyLock;
use tessera_engine::codec::{RgbImage, resize_lanczos};

const CHANGE_THRESHOLD: f32 = 15.0;
const BLUR_SIGMA: f32 = 8.0;
const FEATHER: f32 = 60.0;
const PARALLEL_PIXELS: usize = 65_536;
const MAX_THREADS: usize = 16;

/// OpenCV `DIST_L2` 5x5 chamfer weights in 16.16 fixed point.
const DT_HV: u32 = 65_536;
const DT_DIAG: u32 = 91_750;
const DT_LONG: u32 = 143_976;
const DT_MAX: u32 = u32::MAX - DT_LONG;
const DT_SCALE: f32 = 1.0 / 65_536.0;

/// Bounds of chamfer over Euclidean distance, with margin.
const CHAMFER_LO: f32 = 0.98;
const CHAMFER_HI: f32 = 1.02;

/// Columns per blur register tile.
const BLUR_TILE: usize = 64;

/// Elements per NumPy reduction buffer.
const NP_BUFSIZE: usize = 8192;

/// Pixels per OpenCV NEON iteration in `Lab2RGBfloat`.
const LAB_BLOCK: usize = 8;

/// OpenCV `sRGB2XYZ_D65`, `XYZ2sRGB_D65` and `D65` as raw doubles.
const RGB2XYZ: [u64; 9] = [
    0x3fda_65a1_4488_c60d,
    0x3fd6_e297_396d_0918,
    0x3fc7_1819_d239_1d58,
    0x3fcb_38cd_a6e7_5ff6,
    0x3fe6_e297_396d_0918,
    0x3fb2_79aa_e6c8_f755,
    0x3f93_cc4a_c6cd_af4b,
    0x3fbe_836e_b4e9_8138,
    0x3fee_6842_7418_d691,
];
const XYZ2RGB: [u64; 9] = [
    0x4009_ec80_4102_ff8f,
    0xbff8_982a_9930_be0e,
    0xbfdf_e7ff_583a_53b9,
    0xbfef_0425_28ae_74f3,
    0x3ffe_040f_2389_7204,
    0x3fa5_46d3_f9e7_b80b,
    0x3fac_7de5_082c_f52c,
    0xbfca_1e14_bdfd_2631,
    0x3ff0_eabe_f06b_3786,
];
const D65: [u64; 3] = [
    0x3fee_6a22_b389_2ee8,
    0x3ff0_0000_0000_0000,
    0x3ff1_6b89_5076_3a19,
];

/// Grid points per axis of the OpenCV Lab table.
const LUT_DIM: usize = 33;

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
    /// Read from transparency: only marked pixels may change.
    pub alpha: bool,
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

/// Runs `f(first_row, rows)` over row chunks of `out`.
pub(crate) fn par_rows<T: Send>(out: &mut [T], row_len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let rows = out.len() / row_len.max(1);
    let threads = worker_count(out.len(), rows);
    if threads <= 1 {
        f(0, out);
        return;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (ti, chunk) in out.chunks_mut(per * row_len).enumerate() {
            let f = &f;
            s.spawn(move || f(ti * per, chunk));
        }
    });
}

/// Maps `f` over ordered ranges of `0..units`.
fn par_ranges<R: Send>(units: usize, work: usize, f: impl Fn(Range<usize>) -> R + Sync) -> Vec<R> {
    let threads = worker_count(work, units);
    if threads <= 1 {
        return vec![f(0..units)];
    }
    let per = units.div_ceil(threads);
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..units)
            .step_by(per)
            .map(|lo| {
                let f = &f;
                s.spawn(move || f(lo..(lo + per).min(units)))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("snapback worker"))
            .collect()
    })
}

/// Fused multiply-add where the target has it, as in OpenCV.
#[inline(always)]
fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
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

/// `cv::getGaussianKernel(n, sigma, CV_32F)` for odd `n`.
fn gaussian_kernel(n: usize, sigma: f64) -> Vec<f32> {
    let half = (n - 1) / 2;
    let scale2 = -0.125 / (sigma * sigma);
    let mut vals = Vec::with_capacity(half);
    let mut sum = 0.0f64;
    for i in 0..half {
        let x = (2 * i + 1) as f64 - n as f64;
        let t = (x * x * scale2).exp();
        vals.push(t);
        sum += t;
    }
    let mul = 1.0 / (sum * 2.0 + 1.0);
    let mut kernel = vec![0.0f32; n];
    for (i, &v) in vals.iter().enumerate() {
        kernel[i] = (v * mul) as f32;
        kernel[n - 1 - i] = kernel[i];
    }
    kernel[half] = mul as f32;
    kernel
}

/// `cv2.GaussianBlur(img, (0, 0), sigma)` for `float32` input.
fn gaussian_blur(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if w == 0 || h == 0 {
        return src.to_vec();
    }
    let ksize = ((f64::from(sigma) * 8.0 + 1.0).round_ties_even() as usize) | 1;
    let kx = gaussian_kernel(if w == 1 { 1 } else { ksize }, f64::from(sigma));
    let ky = gaussian_kernel(if h == 1 { 1 } else { ksize }, f64::from(sigma));

    // Pad `tmp` rows to whole register tiles.
    let ws = w.next_multiple_of(BLUR_TILE);
    let mut tmp = vec![0.0f32; ws * h];
    let hx = kx.len() / 2;
    par_rows(&mut tmp, ws, |y0, chunk| {
        let mut padded = vec![0.0f32; ws + 2 * hx];
        for (dy, drow) in chunk.chunks_exact_mut(ws).enumerate() {
            let srow = &src[(y0 + dy) * w..(y0 + dy + 1) * w];
            for (j, p) in padded[..w + 2 * hx].iter_mut().enumerate() {
                *p = srow[reflect101(j as isize - hx as isize, w as isize)];
            }
            for (x, tile) in drow.as_chunks_mut::<BLUR_TILE>().0.iter_mut().enumerate() {
                let x = x * BLUR_TILE;
                for (a, &s) in tile.iter_mut().zip(&padded[x..]) {
                    *a = s * kx[0];
                }
                for (k, &kv) in kx.iter().enumerate().skip(1) {
                    for (a, &s) in tile.iter_mut().zip(&padded[x + k..x + k + BLUR_TILE]) {
                        *a = fmadd(s, kv, *a);
                    }
                }
            }
        }
    });

    let mut out = vec![0.0f32; w * h];
    let hy = ky.len() / 2;
    par_rows(&mut out, w, |y0, chunk| {
        let mut offs = vec![0usize; 2 * hy + 1];
        for (dy, drow) in chunk.chunks_exact_mut(w).enumerate() {
            let y = (y0 + dy) as isize;
            for (k, o) in offs.iter_mut().enumerate() {
                *o = reflect101(y + k as isize - hy as isize, h as isize) * ws;
            }
            for x in (0..w).step_by(BLUR_TILE) {
                let mut acc = [0.0f32; BLUR_TILE];
                let mid = &tmp[offs[hy] + x..offs[hy] + x + BLUR_TILE];
                for (a, &s) in acc.iter_mut().zip(mid) {
                    *a = s * ky[hy];
                }
                for k in 1..=hy {
                    let below = &tmp[offs[hy + k] + x..offs[hy + k] + x + BLUR_TILE];
                    let above = &tmp[offs[hy - k] + x..offs[hy - k] + x + BLUR_TILE];
                    for ((a, &b), &t) in acc.iter_mut().zip(below).zip(above) {
                        *a = fmadd(b + t, ky[hy + k], *a);
                    }
                }
                let n = BLUR_TILE.min(w - x);
                drow[x..x + n].copy_from_slice(&acc[..n]);
            }
        }
    });
    out
}

/// `cv2.distanceTransform(1 - core, DIST_L2, 5)`.
fn chamfer_distance(core: &[bool], w: usize, h: usize) -> Vec<f32> {
    let stride = w + 4;
    let mut t = vec![DT_MAX; stride * (h + 4)];
    let mut cand = vec![0u32; w];
    for y in 0..h {
        let (above, rest) = t.split_at_mut((y + 2) * stride);
        let (top2, top1) = above[y * stride..].split_at(stride);
        for (j, c) in cand.iter_mut().enumerate() {
            *c = (top2[j + 1] + DT_LONG)
                .min(top2[j + 3] + DT_LONG)
                .min(top1[j] + DT_LONG)
                .min(top1[j + 1] + DT_DIAG)
                .min(top1[j + 2] + DT_HV)
                .min(top1[j + 3] + DT_DIAG)
                .min(top1[j + 4] + DT_LONG);
        }
        let mut left = DT_MAX;
        let cur = &mut rest[2..2 + w];
        for ((v, &c), &is_core) in cur.iter_mut().zip(&cand).zip(&core[y * w..]) {
            *v = if is_core {
                0
            } else {
                c.min(left + DT_HV).min(DT_MAX)
            };
            left = *v;
        }
    }
    let mut dist = vec![0.0f32; w * h];
    for y in (0..h).rev() {
        let (upto, below) = t.split_at_mut((y + 3) * stride);
        let (bot1, bot2) = below.split_at(stride);
        for (j, c) in cand.iter_mut().enumerate() {
            *c = (bot2[j + 3] + DT_LONG)
                .min(bot2[j + 1] + DT_LONG)
                .min(bot1[j + 4] + DT_LONG)
                .min(bot1[j + 3] + DT_DIAG)
                .min(bot1[j + 2] + DT_HV)
                .min(bot1[j + 1] + DT_DIAG)
                .min(bot1[j] + DT_LONG);
        }
        let cur = &mut upto[(y + 2) * stride + 2..(y + 2) * stride + 2 + w];
        let drow = &mut dist[y * w..(y + 1) * w];
        let mut right = DT_MAX;
        for j in (0..w).rev() {
            let mut t0 = cur[j];
            if t0 > DT_HV {
                t0 = t0.min(cand[j]).min(right + DT_HV);
                cur[j] = t0;
            }
            right = t0;
            drow[j] = t0 as f32 * DT_SCALE;
        }
    }
    dist
}

/// Row half-widths of OpenCV `MORPH_ELLIPSE` of size `2r+1`.
fn ellipse_rows(r: usize) -> Vec<usize> {
    let inv_r2 = 1.0 / (r as f64 * r as f64);
    (0..=r)
        .map(|dy| {
            (r as f64 * (((r * r - dy * dy) as f64) * inv_r2).sqrt()).round_ties_even() as usize
        })
        .collect()
}

/// Indices of `cv2.dilate(core, ellipse) & ~core`, in row order.
fn shade_ring(core: &[bool], dist: &[f32], w: usize, h: usize, r: usize) -> Vec<usize> {
    let half = ellipse_rows(r);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut row_runs = Vec::with_capacity(h + 1);
    for row in core.chunks_exact(w) {
        row_runs.push(runs.len());
        let mut x = 0;
        while x < w {
            if row[x] {
                let start = x;
                while x < w && row[x] {
                    x += 1;
                }
                runs.push((start, x - 1));
            } else {
                x += 1;
            }
        }
    }
    row_runs.push(runs.len());
    // Exact test for pixels the chamfer bounds leave open.
    let hits = |x: usize, y: usize| {
        for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
            let span = half[yy.abs_diff(y)];
            let rr = &runs[row_runs[yy]..row_runs[yy + 1]];
            let k = rr.partition_point(|&(_, end)| end + span < x);
            if k < rr.len() && rr[k].0 <= x + span {
                return true;
            }
        }
        false
    };
    let lo = CHAMFER_LO * r as f32;
    let hi = CHAMFER_HI * (r as f32 + 0.5);
    let parts = par_ranges(h, w * h, |ys| {
        let mut idx = Vec::new();
        for y in ys {
            for x in 0..w {
                let i = y * w + x;
                if !core[i] && dist[i] <= hi && (dist[i] <= lo || hits(x, y)) {
                    idx.push(i);
                }
            }
        }
        idx
    });
    parts.concat()
}

/// `numpy` `FLOAT_pairwise_sum` over one reduction buffer.
fn pairwise_sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0f32;
        for &v in a {
            res += v;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [0.0f32; 8];
        r.copy_from_slice(&a[..8]);
        let end = n - n % 8;
        for blk in a[8..end].as_chunks::<8>().0 {
            for (acc, &v) in r.iter_mut().zip(blk) {
                *acc += v;
            }
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &a[end..] {
            res += v;
        }
        return res;
    }
    let n2 = n / 2 - (n / 2) % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// OpenCV `applyGamma` in double precision.
fn srgb_gamma(x: f32) -> f32 {
    let xd = f64::from(x);
    if xd <= 809.0 / 20_000.0 {
        (xd / (323.0 / 25.0)) as f32
    } else {
        ((xd + 11.0 / 200.0) / (1.0 + 11.0 / 200.0)).powf(12.0 / 5.0) as f32
    }
}

/// OpenCV `applyInvGamma` in double precision.
fn srgb_inv_gamma(x: f32) -> f32 {
    let xd = f64::from(x);
    if xd <= 7827.0 / 2_500_000.0 {
        (xd * (323.0 / 25.0)) as f32
    } else {
        (xd.powf(1.0 / (12.0 / 5.0)) * (1.0 + 11.0 / 200.0) - 11.0 / 200.0) as f32
    }
}

/// OpenCV softfloat `cbrt` for positive normal input.
fn cv_cbrt(x: f32) -> f32 {
    const NUM: [u64; 5] = [
        0x4046_a09e_6653_ba70,
        0x4068_08f4_6c61_16e0,
        0x405d_ca97_439c_ae14,
        0x402a_dd70_d282_7500,
        0x3fc4_f15f_83f5_5d2d,
    ];
    const DEN: [u64; 5] = [
        0x402d_9e20_660e_db21,
        0x4062_ff15_c028_5815,
        0x4065_10d0_6a81_12ce,
        0x4040_fecb_c9e2_c375,
        0x3ff0_0000_0000_0000,
    ];
    let bits = x.to_bits();
    let ex = ((bits >> 23) & 0xff) as i32 - 127;
    let mut shx = ex % 3;
    if shx >= 0 {
        shx -= 3;
    }
    let root_ex = (ex - shx) / 3 - 1;
    let fr = f64::from_bits(((shx + 1023) as u64) << 52 | u64::from(bits & 0x7f_ffff) << 29);
    let poly = |c: [u64; 5]| {
        c[1..]
            .iter()
            .fold(f64::from_bits(c[0]), |acc, &k| acc * fr + f64::from_bits(k))
    };
    let fr = poly(NUM) / poly(DEN);
    let frac = ((fr.to_bits() & ((1 << 52) - 1)) >> 29) as u32;
    f32::from_bits((bits & 0x8000_0000) + (((root_ex + 127) as u32) << 23) + frac)
}

/// OpenCV `splineBuild`: cubic spline coefficients over `f`.
fn spline_build(f: &[f32]) -> Vec<f32> {
    let n = f.len() - 1;
    let mut tab = vec![0.0f32; n * 4];
    for i in 1..n {
        let t = (f[i + 1] - f[i] * 2.0 + f[i - 1]) * 3.0;
        let l = 1.0 / (4.0 - tab[(i - 1) * 4]);
        tab[i * 4] = l;
        tab[i * 4 + 1] = (t - tab[(i - 1) * 4 + 1]) * l;
    }
    let mut cn = 0.0f32;
    for i in (0..n).rev() {
        let c = tab[i * 4 + 1] - tab[i * 4] * cn;
        let b = f[i + 1] - f[i] - (cn + c * 2.0) / 3.0;
        let d = (cn - c) / 3.0;
        tab[i * 4..i * 4 + 4].copy_from_slice(&[f[i], b, c, d]);
        cn = c;
    }
    tab
}

/// OpenCV `splineInterpolate` over a 1024-interval table.
#[inline]
fn spline_eval(x: f32, tab: &[f32]) -> f32 {
    let ix = (x as i32).clamp(0, 1023);
    let t = &tab[ix as usize * 4..ix as usize * 4 + 4];
    let x = x - ix as f32;
    fmadd(fmadd(fmadd(t[3], x, t[2]), x, t[1]), x, t[0])
}

/// OpenCV tables for RGB to Lab and back.
struct LabTables {
    /// `RGB2LabLUT_s16` grid, indexed blue-major as in OpenCV.
    grid: Vec<[i32; 3]>,
    /// Grid cell and fraction out of 16 per 8-bit value.
    cell: [(usize, i32); 256],
    /// `Lab2RGBfloat` matrix with white point folded in.
    to_rgb: [f32; 9],
    /// `sRGBInvGammaTab` spline.
    inv_gamma: Vec<f32>,
}

static LAB: LazyLock<LabTables> = LazyLock::new(|| {
    let m = |k: usize| f64::from_bits(RGB2XYZ[k]);
    let wp = D65.map(f64::from_bits);
    let mut s = [0.0f32; 9];
    for i in 0..3 {
        let sw = 1.0 / wp[i];
        for k in 0..3 {
            s[i * 3 + k] = (m(i * 3 + 2 - k) * sw) as f32;
        }
    }
    let lthresh = 216.0f32 / 24389.0;
    let lscale = 841.0f32 / 108.0;
    let lbias = 16.0f32 / 116.0;
    let f9033 = 24389.0f32 / 27.0;
    let fcurve = |v: f32| {
        if v > lthresh {
            cv_cbrt(v)
        } else {
            v.mul_add(lscale, lbias)
        }
    };
    let gamma: Vec<f32> = (0..LUT_DIM).map(|n| srgb_gamma(n as f32 / 32.0)).collect();
    let mut grid = vec![[0i32; 3]; LUT_DIM * LUT_DIM * LUT_DIM];
    for (idx, slot) in grid.iter_mut().enumerate() {
        let (p, q, r) = (
            idx % LUT_DIM,
            idx / LUT_DIM % LUT_DIM,
            idx / (LUT_DIM * LUT_DIM),
        );
        let (c0, c1, c2) = (gamma[p], gamma[q], gamma[r]);
        let x = c0 * s[0] + c1 * s[1] + c2 * s[2];
        let y = c0 * s[3] + c1 * s[4] + c2 * s[5];
        let z = c0 * s[6] + c1 * s[7] + c2 * s[8];
        let (fx, fy, fz) = (fcurve(x), fcurve(y), fcurve(z));
        let l = if y > lthresh {
            116.0 * fy - 16.0
        } else {
            f9033 * y
        };
        let a = 500.0 * (fx - fy);
        let b = 200.0 * (fy - fz);
        *slot = [
            (16384.0 * l / 100.0).round_ties_even() as i32,
            (16384.0 * (a + 128.0) / 256.0).round_ties_even() as i32,
            (16384.0 * (b + 128.0) / 256.0).round_ties_even() as i32,
        ];
    }
    let cell = std::array::from_fn(|v| {
        let i = (v as f32 / 255.0 * 16384.0).round_ties_even() as usize;
        let (c, f) = (i >> 9, ((i >> 5) & 15) as i32);
        if c == LUT_DIM - 1 {
            (c - 1, 16)
        } else {
            (c, f)
        }
    });
    let mut to_rgb = [0.0f32; 9];
    for (k, v) in to_rgb.iter_mut().enumerate() {
        *v = (f64::from_bits(XYZ2RGB[k]) * wp[k % 3]) as f32;
    }
    let ig: Vec<f32> = (0..=1024)
        .map(|i| srgb_inv_gamma(i as f32 / 1024.0))
        .collect();
    LabTables {
        grid,
        cell,
        to_rgb,
        inv_gamma: spline_build(&ig),
    }
});

/// `cv2.cvtColor(rgb / 255, COLOR_RGB2LAB)` for one pixel.
fn rgb_to_lab(px: [u8; 3]) -> [f32; 3] {
    let t = &*LAB;
    let (cb, fb) = t.cell[usize::from(px[2])];
    let (cg, fg) = t.cell[usize::from(px[1])];
    let (cr, fr) = t.cell[usize::from(px[0])];
    let base = cb + LUT_DIM * cg + LUT_DIM * LUT_DIM * cr;
    let mut acc = [0i32; 3];
    for (dr, wr) in [(0, 16 - fr), (1, fr)] {
        for (dg, wg) in [(0, 16 - fg), (1, fg)] {
            for (db, wb) in [(0, 16 - fb), (1, fb)] {
                let g = &t.grid[base + db + LUT_DIM * dg + LUT_DIM * LUT_DIM * dr];
                let wgt = wr * wg * wb;
                for c in 0..3 {
                    acc[c] += g[c] * wgt;
                }
            }
        }
    }
    let v = acc.map(|a| ((a + 2048) >> 12) as f32 / 16384.0);
    [v[0] * 100.0, v[1] * 256.0 - 128.0, v[2] * 256.0 - 128.0]
}

/// `cv2.cvtColor(lab, COLOR_LAB2RGB)` in NEON lanes or the scalar tail.
fn lab_to_rgb(lab: [f32; 3], tail: bool) -> [f32; 3] {
    let t = &*LAB;
    let [li, ai, bi] = lab;
    // Lanes multiply by reciprocals where the tail divides.
    let div = |v: f32, d: f32| if tail { v / d } else { v * (1.0 / d) };
    let (y, fy) = if li <= 8.0 {
        let y = div(li, 903.3);
        (y, fmadd(7.787, y, 16.0 / 116.0))
    } else {
        let fy = div(li + 16.0, 116.0);
        (fy * fy * fy, fy)
    };
    let cube = |f: f32| {
        if f <= 6.0 / 29.0 {
            div(f - 16.0 / 116.0, 7.787)
        } else {
            f * f * f
        }
    };
    let (fx, fz) = if tail {
        (ai / 500.0 + fy, fy - bi / 200.0)
    } else {
        (fmadd(ai, 1.0 / 500.0, fy), fmadd(bi, -1.0 / 200.0, fy))
    };
    let (x, z) = (cube(fx), cube(fz));
    let c = &t.to_rgb;
    std::array::from_fn(|k| {
        let [c0, c1, c2] = [c[k * 3], c[k * 3 + 1], c[k * 3 + 2]];
        let v = if tail {
            fmadd(c2, z, fmadd(c0, x, c1 * y))
        } else {
            fmadd(c0, x, fmadd(c1, y, c2 * z))
        };
        spline_eval(v.clamp(0.0, 1.0) * 1024.0, &t.inv_gamma)
    })
}

/// Reference `_from_lab(_to_lab(px) + delta)` for one pixel.
fn shade_pixel(px: [u8; 3], delta: [f32; 3], tail: bool) -> [u8; 3] {
    let mut lab = rgb_to_lab(px);
    for (v, d) in lab.iter_mut().zip(delta) {
        *v += d;
    }
    lab_to_rgb(lab, tail).map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8)
}

/// Mean Lab shift from output to reference over the ring.
fn shade_delta(out: &[u8], reference: &[u8], ring: &[usize]) -> [f32; 3] {
    let chunks = ring.len().div_ceil(NP_BUFSIZE);
    let parts = par_ranges(chunks, ring.len(), |cs| {
        let mut sums = Vec::with_capacity(cs.len());
        let mut vals: [Vec<f32>; 6] = std::array::from_fn(|_| Vec::with_capacity(NP_BUFSIZE));
        for ci in cs {
            vals.iter_mut().for_each(Vec::clear);
            for &i in &ring[ci * NP_BUFSIZE..((ci + 1) * NP_BUFSIZE).min(ring.len())] {
                let p = i * 3;
                let lo = rgb_to_lab([out[p], out[p + 1], out[p + 2]]);
                let lr = rgb_to_lab([reference[p], reference[p + 1], reference[p + 2]]);
                for c in 0..3 {
                    vals[c].push(lo[c]);
                    vals[c + 3].push(lr[c]);
                }
            }
            sums.push(std::array::from_fn::<f32, 6, _>(|c| pairwise_sum(&vals[c])));
        }
        sums
    });
    let mut tot = [0.0f32; 6];
    for s in parts.iter().flatten() {
        for (t, v) in tot.iter_mut().zip(s) {
            *t += v;
        }
    }
    let n = ring.len() as f64;
    let mean = tot.map(|s| (f64::from(s) / n) as f32);
    [mean[3] - mean[0], mean[4] - mean[1], mean[5] - mean[2]]
}

fn fit_rgb(img: &RgbImage, w: usize, h: usize) -> Vec<u8> {
    if img.width == w && img.height == h {
        img.pixels.clone()
    } else {
        resize_lanczos(&img.pixels, img.width, img.height, w, h)
    }
}

/// Source index per output index of Pillow `resize(NEAREST)`.
fn pil_nearest(src: usize, dst: usize) -> Vec<usize> {
    let scale = src as f64 / dst as f64;
    let mut pos = scale * 0.5;
    let mut out = Vec::with_capacity(dst);
    for _ in 0..dst {
        out.push((pos as usize).min(src - 1));
        pos += scale;
    }
    out
}

/// Pillow `resize(NEAREST)` of a `sw` by `sh` plane.
fn nearest<T: Copy>(plane: &[T], (sw, sh): (usize, usize), w: usize, h: usize) -> Vec<T> {
    let xs = pil_nearest(sw, w);
    let mut out = Vec::with_capacity(w * h);
    for sy in pil_nearest(sh, h) {
        let row = &plane[sy * sw..(sy + 1) * sw];
        out.extend(xs.iter().map(|&sx| row[sx]));
    }
    out
}

fn nearest_mask(mask: &GrayMask, w: usize, h: usize) -> Vec<bool> {
    let luma = nearest(&mask.luma, (mask.width, mask.height), w, h);
    luma.into_iter().map(|v| v > 127).collect()
}

/// Pixels whose blurred mean difference reaches `thr`.
fn changed(out: &[u8], cref: &[u8], w: usize, h: usize, thr: f32, blur: f32) -> Vec<bool> {
    let mut diff = vec![0.0f32; w * h];
    for ((d, o), c) in diff
        .iter_mut()
        .zip(out.as_chunks::<3>().0)
        .zip(cref.as_chunks::<3>().0)
    {
        let sum: u16 = (0..3).map(|k| u16::from(o[k].abs_diff(c[k]))).sum();
        *d = f32::from(sum) / 3.0;
    }
    if blur > 0.0 {
        diff = gaussian_blur(&diff, w, h, blur);
    }
    diff.iter().map(|&v| v >= thr).collect()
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
    let ref_rgb = fit_rgb(reference, w, h);
    let cref_owned = change_reference.map(|cr| fit_rgb(cr, w, h));
    let cref_rgb = cref_owned.as_deref().unwrap_or(&ref_rgb);
    let core = changed(
        &output.pixels,
        cref_rgb,
        w,
        h,
        params.change_thr,
        params.blur,
    );
    restore(output, ref_rgb, core, mask, params)
}

/// [`diff_snapback`], finding changes in `small`: `output` before upscaling.
pub(crate) fn small_snapback(
    output: &RgbImage,
    reference: &RgbImage,
    mask: Option<&GrayMask>,
    (small, cref): (&RgbImage, &RgbImage),
    params: SnapbackParams,
) -> RgbImage {
    let (w, h) = (output.width, output.height);
    let (sw, sh) = (small.width, small.height);
    let cref_rgb = fit_rgb(cref, sw, sh);
    // The same blur in output pixels.
    let scale = ((sw * sh) as f64 / (w * h) as f64).sqrt() as f32;
    let found = changed(
        &small.pixels,
        &cref_rgb,
        sw,
        sh,
        params.change_thr,
        params.blur * scale,
    );
    let core = nearest(&found, (sw, sh), w, h);
    restore(output, fit_rgb(reference, w, h), core, mask, params)
}

/// Blends `output` over `ref_rgb` around `core` and the mask.
fn restore(
    output: &RgbImage,
    ref_rgb: Vec<u8>,
    mut core: Vec<bool>,
    mask: Option<&GrayMask>,
    params: SnapbackParams,
) -> RgbImage {
    let (w, h) = (output.width, output.height);
    if let Some(m) = mask
        && m.width > 0
        && m.height > 0
    {
        if m.alpha {
            return keep_outside(output, ref_rgb, core, nearest_mask(m, w, h), params);
        }
        for (c, mb) in core.iter_mut().zip(nearest_mask(m, w, h)) {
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

    let dist = (params.feather > 0.0 || params.shade_match).then(|| chamfer_distance(&core, w, h));
    let delta = match &dist {
        Some(d) if params.shade_match => shade(output, &ref_rgb, &core, d, params),
        _ => None,
    };
    let feather = params.feather;
    blend(output, ref_rgb, delta, |i| match &dist {
        Some(d) if feather > 0.0 => {
            let a = (1.0 - d[i] / feather).clamp(0.0, 1.0);
            a * a * (3.0 - 2.0 * a)
        }
        _ => f32::from(u8::from(core[i])),
    })
}

/// `output` inside the mask, exact `ref_rgb` outside, feathered inside.
fn keep_outside(
    output: &RgbImage,
    ref_rgb: Vec<u8>,
    mut core: Vec<bool>,
    mut inside: Vec<bool>,
    params: SnapbackParams,
) -> RgbImage {
    let (w, h) = (output.width, output.height);
    // The shade ring avoids both the mask and the changes.
    for (c, &m) in core.iter_mut().zip(&inside) {
        *c |= m;
    }
    let near = params.shade_match.then(|| chamfer_distance(&core, w, h));
    let delta = near.and_then(|d| shade(output, &ref_rgb, &core, &d, params));
    drop(core);
    let outside: Vec<bool> = inside.iter().map(|&m| !m).collect();
    let mut weight = chamfer_distance(&outside, w, h);
    drop(outside);
    band(&mut weight, &mut inside, w, params.feather);
    blend(output, ref_rgb, delta, |i| weight[i])
}

/// Distances to outside pixels as weights, per part of `inside`.
fn band(dist: &mut [f32], inside: &mut [bool], w: usize, feather: f32) {
    let mut part = Vec::new();
    for start in 0..dist.len() {
        if !inside[start] {
            continue;
        }
        inside[start] = false;
        part.clear();
        part.push(start);
        let mut deepest = 0.0f32;
        let mut next = 0;
        while let Some(&i) = part.get(next) {
            next += 1;
            deepest = deepest.max(dist[i]);
            let x = i % w;
            let left = (x > 0).then(|| i - 1);
            let right = (x + 1 < w).then_some(i + 1);
            let up = i.checked_sub(w);
            let down = Some(i + w).filter(|&j| j < dist.len());
            for j in [left, right, up, down].into_iter().flatten() {
                if inside[j] {
                    inside[j] = false;
                    part.push(j);
                }
            }
        }
        // A small part still reaches full weight.
        let width = feather.min(deepest / 2.0);
        for &i in &part {
            let t = (dist[i] / width).min(1.0);
            dist[i] = t * t * (3.0 - 2.0 * t);
        }
    }
}

/// Mean Lab shift on a ring of over 50 pixels.
fn shade(
    output: &RgbImage,
    ref_rgb: &[u8],
    core: &[bool],
    dist: &[f32],
    params: SnapbackParams,
) -> Option<[f32; 3]> {
    let (w, h) = (output.width, output.height);
    let radius = f64::from(params.feather).round_ties_even().max(1.0) as usize;
    let ring = shade_ring(core, dist, w, h, radius);
    (ring.len() > 50).then(|| shade_delta(&output.pixels, ref_rgb, &ring))
}

/// `output`, shaded by `delta`, over `ref_rgb` at each pixel's weight.
fn blend(
    output: &RgbImage,
    ref_rgb: Vec<u8>,
    delta: Option<[f32; 3]>,
    weight: impl Fn(usize) -> f32 + Sync,
) -> RgbImage {
    let (w, h) = (output.width, output.height);
    let mut pixels = vec![0u8; w * h * 3];
    let tail_x = w - w % LAB_BLOCK;
    par_rows(&mut pixels, w * 3, |y0, chunk| {
        for (k, px) in chunk.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let i = y0 * w + k;
            let p = i * 3;
            let a = weight(i);
            if a <= 0.0 {
                px.copy_from_slice(&ref_rgb[p..p + 3]);
                continue;
            }
            let src = [output.pixels[p], output.pixels[p + 1], output.pixels[p + 2]];
            let src = delta.map_or(src, |d| shade_pixel(src, d, i % w >= tail_x));
            if a >= 1.0 {
                *px = src;
                continue;
            }
            let ia = 1.0 - a;
            for c in 0..3 {
                let v = f32::from(ref_rgb[p + c]) * ia + f32::from(src[c]) * a;
                px[c] = v.clamp(0.0, 255.0) as u8;
            }
        }
    });
    RgbImage {
        width: w,
        height: h,
        pixels,
    }
}
