//! Logit-normal flow schedule, size validation, and M-RoPE position packing.

use tessera_tasks::Error;

pub(crate) const AE_SCALE_FACTOR: usize = 8;
const PATCH_SIZE: usize = 2;
const REF_PATCH_SIZE: usize = 4;
pub(crate) const PIXELS_PER_OUTPUT_TOKEN: usize = AE_SCALE_FACTOR * PATCH_SIZE;
pub(crate) const PIXELS_PER_REF_TOKEN: usize = AE_SCALE_FACTOR * REF_PATCH_SIZE;
pub(crate) const MAX_TEXT_TOKENS: usize = 2048;
pub(crate) const MAX_REF_TOKENS: usize = 20_480;
const MIN_IMAGE_SIDE: usize = 256;
const MAX_IMAGE_SIDE: usize = 8192;
const MAX_IMAGE_PIXELS: usize = 4096 * 4096;
const MAX_ASPECT_RATIO: f64 = 6.0;
const IMAGE_POSITION_OFFSET: u32 = 65_536;
pub(crate) const QWEN3_VL_TAPS: [u64; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];

/// Default `V4_6_TURBO_12` sampler preset.
pub(crate) const TURBO_STEPS: usize = 12;
pub(crate) const TURBO_MU: f64 = 1.25;
pub(crate) const TURBO_STD: f64 = 2.25;
pub(crate) const TURBO_ALPHA: f64 = 0.25;

/// Resolution-shifted logit-normal timestep schedule.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LogitNormalSchedule {
    pub mean: f64,
    pub std: f64,
    pub logsnr_min: f64,
    pub logsnr_max: f64,
}

impl LogitNormalSchedule {
    /// Builds the evaluation schedule shifted by resolution relative to 512x512.
    pub fn for_resolution(
        height: usize,
        width: usize,
        known_mean: f64,
        std: f64,
        alpha: f64,
    ) -> Self {
        let num_pixels = (height as f64) * (width as f64);
        let known_pixels = 512.0 * 512.0;
        let mean = known_mean + alpha * (num_pixels / known_pixels).ln();
        Self {
            mean,
            std,
            logsnr_min: -15.0,
            logsnr_max: 18.0,
        }
    }

    /// Evaluates the schedule at uniform `u` in `[0, 1]`.
    pub fn eval(&self, u: f64) -> f32 {
        let t_min = 1.0 / (1.0 + (0.5 * self.logsnr_max).exp());
        let t_max = 1.0 / (1.0 + (0.5 * self.logsnr_min).exp());
        if u <= 0.0 {
            return t_max as f32;
        }
        if u >= 1.0 {
            return t_min as f32;
        }
        let z = ndtri(u);
        let y = self.mean + self.std * z;
        let t_ = 1.0 - expit(y);
        t_.clamp(t_min, t_max) as f32
    }

    /// Returns `num_steps + 1` Euler timesteps ordered from `t_min` toward `t_max`.
    pub fn timesteps(&self, num_steps: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(num_steps + 1);
        for i in (0..=num_steps).rev() {
            let u = (i as f64) / (num_steps.max(1) as f64);
            out.push(self.eval(u));
        }
        out
    }
}

#[inline]
fn expit(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Inverse standard normal CDF (`torch.special.ndtri`) via Acklam rational fit.
fn ndtri(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Validates output or reference image dimensions against Ideogram 4.6 bounds.
fn check_image_size(name: &str, width: usize, height: usize) -> Result<(), Error> {
    let lo = width.min(height);
    let hi = width.max(height);
    if lo < MIN_IMAGE_SIDE
        || hi > MAX_IMAGE_SIDE
        || width.saturating_mul(height) > MAX_IMAGE_PIXELS
        || (hi as f64) > MAX_ASPECT_RATIO * (lo as f64)
    {
        return Err(format!(
            "{name} is {width}x{height}, outside Ideogram 4.6 bounds ({MIN_IMAGE_SIDE}..={MAX_IMAGE_SIDE}, <= {MAX_IMAGE_PIXELS} px, <= 6:1)"
        )
        .into());
    }
    Ok(())
}

/// Snaps `(width, height)` down to multiples of 32 and <= 4096^2.
pub(crate) fn snap_reference_size(width: usize, height: usize) -> (usize, usize) {
    let p = PIXELS_PER_REF_TOKEN;
    let scale = (MAX_IMAGE_PIXELS as f64 / (width.max(1) as f64 * height.max(1) as f64))
        .sqrt()
        .min(1.0);
    let nw = (((width as f64 * scale) as usize / p) * p).max(p);
    let nh = (((height as f64 * scale) as usize / p) * p).max(p);
    (nw, nh)
}

pub(crate) type ResolvedSizes = ((usize, usize), Option<(usize, usize)>);

/// Resolves generation size `(gen_w, gen_h)` and optional final output size.
pub(crate) fn resolve_sizes(
    requested: Option<(usize, usize)>,
    ref_sizes: &[(usize, usize)],
    default_size: (usize, usize),
) -> Result<ResolvedSizes, Error> {
    let (gen_w, gen_h, exact_out) = match requested {
        Some((w, h)) => (w, h, None),
        None if !ref_sizes.is_empty() => {
            let (rw, rh) = ref_sizes[0];
            let (sw, sh) = snap_reference_size(rw, rh);
            let exact = ((sw, sh) != (rw, rh)).then_some((rw, rh));
            (sw, sh, exact)
        }
        None => (default_size.0, default_size.1, None),
    };
    if !gen_w.is_multiple_of(PIXELS_PER_OUTPUT_TOKEN)
        || !gen_h.is_multiple_of(PIXELS_PER_OUTPUT_TOKEN)
    {
        return Err(format!(
            "width and height must be multiples of {PIXELS_PER_OUTPUT_TOKEN}; got {gen_w}x{gen_h}"
        )
        .into());
    }
    check_image_size("the output image", gen_w, gen_h)?;
    let mut ref_tokens = 0usize;
    for (i, &(rw, rh)) in ref_sizes.iter().enumerate() {
        let (sw, sh) = snap_reference_size(rw, rh);
        check_image_size(&format!("reference image {i} ({rw}x{rh})"), sw, sh)?;
        ref_tokens += (sw / PIXELS_PER_REF_TOKEN) * (sh / PIXELS_PER_REF_TOKEN);
    }
    if ref_tokens > MAX_REF_TOKENS {
        return Err(format!(
            "{} reference image(s) need {ref_tokens} tokens, exceeding max {MAX_REF_TOKENS}",
            ref_sizes.len()
        )
        .into());
    }
    Ok(((gen_w, gen_h), exact_out))
}

/// Computes `(t, h, w)` M-RoPE coordinates for reference latent grids.
pub(crate) fn reference_position_ids(
    grids: &[(usize, usize)],
    start_position: u32,
) -> Vec<[u32; 3]> {
    let mut raw = Vec::new();
    let mut next_start = 0u32;
    let mut min_val = u32::MAX;
    for &(gh, gw) in grids {
        let off = next_start + 1;
        min_val = min_val.min(off);
        for h in 0..gh {
            for w in 0..gw {
                raw.push([off, off + h as u32, off + w as u32]);
            }
        }
        next_start = off + gh.max(gw) as u32;
    }
    if raw.is_empty() {
        return raw;
    }
    for p in &mut raw {
        p[0] = p[0] - min_val + start_position;
        p[1] = p[1] - min_val + start_position;
        p[2] = p[2] - min_val + start_position;
    }
    raw
}

/// Computes `(t, h, w)` M-RoPE coordinates for output image tokens.
pub(crate) fn image_position_ids(grid_h: usize, grid_w: usize) -> Vec<[u32; 3]> {
    let mut out = Vec::with_capacity(grid_h * grid_w);
    for h in 0..grid_h {
        for w in 0..grid_w {
            out.push([
                IMAGE_POSITION_OFFSET,
                IMAGE_POSITION_OFFSET + h as u32,
                IMAGE_POSITION_OFFSET + w as u32,
            ]);
        }
    }
    out
}
