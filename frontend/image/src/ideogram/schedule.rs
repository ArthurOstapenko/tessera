//! Logit-normal flow schedule, size validation, and M-RoPE position packing.

use tessera_tasks::Error;

pub(crate) const AE_SCALE_FACTOR: usize = 8;
const PATCH_SIZE: usize = 2;
const REF_PATCH_SIZE: usize = 4;
pub(crate) const PIXELS_PER_OUTPUT_TOKEN: usize = AE_SCALE_FACTOR * PATCH_SIZE;
pub(crate) const PIXELS_PER_REF_TOKEN: usize = AE_SCALE_FACTOR * REF_PATCH_SIZE;
pub(crate) const MAX_TEXT_TOKENS: usize = 2048;
pub(crate) const MAX_REF_TOKENS: usize = 20_480;
pub(crate) const MIN_IMAGE_SIDE: usize = 256;
const MAX_IMAGE_SIDE: usize = 8192;
pub(crate) const MAX_IMAGE_PIXELS: usize = 4096 * 4096;
const MAX_ASPECT_RATIO: f64 = 6.0;
const IMAGE_POSITION_OFFSET: u32 = 65_536;

/// Default `V4_6_TURBO_12` sampler preset.
pub(crate) const TURBO_STEPS: usize = 12;
pub(crate) const TURBO_MU: f64 = 1.25;
pub(crate) const TURBO_STD: f64 = 2.25;
pub(crate) const TURBO_ALPHA: f64 = 0.25;

/// Resolution-shifted logit-normal timestep schedule.
#[derive(Clone, Debug)]
pub(crate) struct LogitNormalSchedule {
    pub times: Option<std::sync::Arc<[f32]>>,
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
            times: None,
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
        let y = self.mean + self.std * ndtri(u);
        (1.0 - expit(y)).clamp(t_min, t_max) as f32
    }

    /// Time at Euler boundary `index` of `num_steps`, rising from `t_min`.
    pub fn at(&self, index: usize, num_steps: usize) -> f32 {
        match &self.times {
            Some(times) => times[index],
            None => self.eval(f64::from(linspace_f32(num_steps - index, num_steps))),
        }
    }
}

/// Element `i` of `torch.linspace(0, 1, n + 1, dtype=float32)`.
fn linspace_f32(i: usize, n: usize) -> f32 {
    let step = 1.0f32 / n as f32;
    if i < n.div_ceil(2) {
        step * i as f32
    } else {
        1.0 - step * (n - i) as f32
    }
}

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn polevl(x: f64, coef: &[f64]) -> f64 {
    let mut acc = 0.0;
    for &c in coef {
        acc = acc * x + c;
    }
    acc
}

/// Inverse normal CDF, ported from Cephes `ndtri` as in torch.
fn ndtri(y0: f64) -> f64 {
    const P0: [f64; 5] = [
        -5.996_335_010_141_079e1,
        9.800_107_541_859_997e1,
        -5.667_628_574_690_703e1,
        1.393_126_093_872_796_8e1,
        -1.239_165_838_673_812_6,
    ];
    const Q0: [f64; 9] = [
        1.0,
        1.954_488_583_381_417_6,
        4.676_279_128_988_815,
        8.636_024_213_908_906e1,
        -2.254_626_878_541_193_7e2,
        2.002_602_123_800_606_6e2,
        -8.203_722_561_683_334e1,
        1.590_562_251_262_117e1,
        -1.183_316_211_213_3,
    ];
    const P1: [f64; 9] = [
        4.055_448_923_059_624,
        3.152_510_945_998_938_7e1,
        5.716_281_922_464_213e1,
        4.408_050_738_932_008e1,
        1.468_495_619_288_580_2e1,
        2.186_633_068_507_902_7,
        -1.402_560_791_713_545e-1,
        -3.504_246_268_278_482e-2,
        -8.574_567_851_546_854e-4,
    ];
    const Q1: [f64; 9] = [
        1.0,
        1.577_998_832_564_667_5e1,
        4.539_076_351_288_792e1,
        4.131_720_382_546_72e1,
        1.504_253_856_929_075e1,
        2.504_649_462_083_094,
        -1.421_829_228_547_877_9e-1,
        -3.808_064_076_915_783e-2,
        -9.332_594_808_954_574e-4,
    ];
    const P2: [f64; 9] = [
        3.237_748_917_769_460_4,
        6.915_228_890_689_842,
        3.938_810_252_924_744_4,
        1.333_034_608_158_075_4,
        2.014_853_895_491_790_8e-1,
        1.237_166_348_178_200_2e-2,
        3.015_815_535_082_354e-4,
        2.658_069_746_867_375_5e-6,
        6.239_745_391_849_833e-9,
    ];
    const Q2: [f64; 9] = [
        1.0,
        6.024_270_393_647_42,
        3.679_835_638_561_608_6,
        1.377_020_994_890_813_3,
        2.162_369_935_944_966_3e-1,
        1.342_040_060_885_431_9e-2,
        3.280_144_646_821_277_4e-4,
        2.892_478_647_453_806_8e-6,
        6.790_194_080_099_813e-9,
    ];
    const S2PI: f64 = 2.506_628_274_631_000_5;
    const EXP_M2: f64 = 0.135_335_283_236_612_7;
    if y0 <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if y0 >= 1.0 {
        return f64::INFINITY;
    }
    let (y, negate) = if y0 > 1.0 - EXP_M2 {
        (1.0 - y0, false)
    } else {
        (y0, true)
    };
    if y > EXP_M2 {
        let y = y - 0.5;
        let y2 = y * y;
        return (y + y * (y2 * polevl(y2, &P0) / polevl(y2, &Q0))) * S2PI;
    }
    let x = (-2.0 * y.ln()).sqrt();
    let x0 = x - x.ln() / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polevl(z, &P1) / polevl(z, &Q1)
    } else {
        z * polevl(z, &P2) / polevl(z, &Q2)
    };
    if negate { x1 - x0 } else { x0 - x1 }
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

/// Output tokens a `--image-size` of `px` plans for.
pub(crate) fn plan_tokens(px: usize) -> Result<usize, Error> {
    let most = MAX_IMAGE_PIXELS.isqrt();
    let p = PIXELS_PER_OUTPUT_TOKEN;
    if !px.is_multiple_of(p) || !(MIN_IMAGE_SIDE..=most).contains(&px) {
        return Err(format!(
            "--image-size {px} must be a multiple of {p} from {MIN_IMAGE_SIDE} to {most}"
        )
        .into());
    }
    Ok((px / p) * (px / p))
}

/// Snaps `(width, height)` down to multiples of 32 and <= 4096^2.
pub(crate) fn snap_reference_size(width: usize, height: usize) -> (usize, usize) {
    snap_size(width, height, MAX_IMAGE_PIXELS)
}

/// A reference scaled by `scale`, snapped, within model bounds.
pub(crate) fn fitted_reference(width: usize, height: usize, scale: f64) -> (usize, usize) {
    let own = snap_reference_size(width, height);
    let p = PIXELS_PER_REF_TOKEN;
    let scale = scale.max(MIN_IMAGE_SIDE as f64 / width.min(height) as f64);
    // The margin keeps 256 from flooring to 224.
    let side = |v: usize| ((v as f64 * scale + 1e-6) as usize / p * p).max(p);
    let (w, h) = within_aspect((side(width), side(height)));
    match w * h < own.0 * own.1 && check_image_size("", w, h).is_ok() {
        true => (w, h),
        false => own,
    }
}

/// Clamps a floored grid to 6:1.
fn within_aspect((width, height): (usize, usize)) -> (usize, usize) {
    let ratio = MAX_ASPECT_RATIO as usize;
    (width.min(ratio * height), height.min(ratio * width))
}

/// Aspect `w:h` within `pixels`, floored to multiples of 16.
pub(crate) fn aspect_size((w, h): (u64, u64), pixels: usize) -> Result<(usize, usize), String> {
    let most = MAX_ASPECT_RATIO as u64;
    if w.max(h) > most.saturating_mul(w.min(h)) {
        return Err(format!(
            "`aspect_ratio` must be between 1:{most} and {most}:1"
        ));
    }
    // Exact integer square roots, floored to the token grid.
    let side = |a: u64, b: u64| {
        let root = (pixels as u128 * u128::from(a) / u128::from(b)).isqrt() as usize;
        (root / PIXELS_PER_OUTPUT_TOKEN * PIXELS_PER_OUTPUT_TOKEN).max(PIXELS_PER_OUTPUT_TOKEN)
    };
    Ok((side(w, h), side(h, w)))
}

/// Scales to `most` pixels, then floors to multiples of 32.
fn snap_size(width: usize, height: usize, most: usize) -> (usize, usize) {
    let p = PIXELS_PER_REF_TOKEN;
    let scale = (most as f64 / (width.max(1) as f64 * height.max(1) as f64))
        .sqrt()
        .min(1.0);
    let nw = (((width as f64 * scale) as usize / p) * p).max(p);
    let nh = (((height as f64 * scale) as usize / p) * p).max(p);
    (nw, nh)
}

pub(crate) type ResolvedSizes = ((usize, usize), Option<(usize, usize)>);

/// The size every prompt's first reference has, as `_size_from_references`.
fn batch_reference_size(firsts: &[Option<(usize, usize)>]) -> Result<(usize, usize), Error> {
    let mut sizes = Vec::with_capacity(firsts.len());
    for first in firsts {
        let Some(size) = first else {
            return Err(
                "width and height are required for prompts without reference images".into(),
            );
        };
        if !sizes.contains(size) {
            sizes.push(*size);
        }
    }
    sizes.sort_unstable();
    match sizes[..] {
        [one] => Ok(one),
        _ => Err(format!(
            "width and height are required when the prompts' first reference images differ in size: {sizes:?}"
        )
        .into()),
    }
}

/// Generation and output sizes. References generate at most `most` pixels.
pub(crate) fn resolve_sizes(
    requested: Option<(usize, usize)>,
    firsts: &[Option<(usize, usize)>],
    default_size: (usize, usize),
    most: usize,
) -> Result<ResolvedSizes, Error> {
    let mut name = "the output image".to_string();
    let (gen_w, gen_h, exact_out) = match requested {
        Some((w, h)) => (w, h, None),
        None if firsts.iter().any(Option::is_some) => {
            let (rw, rh) = batch_reference_size(firsts)?;
            let own = snap_reference_size(rw, rh);
            let (sw, sh) = if own.0 * own.1 <= most {
                own
            } else {
                within_aspect(snap_size(rw, rh, most))
            };
            name = format!("the generated image for a {rw}x{rh} reference under --image-size");
            let out = (rw, rh);
            (sw, sh, (out != (sw, sh)).then_some(out))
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
    check_image_size(&name, gen_w, gen_h)?;
    Ok(((gen_w, gen_h), exact_out))
}

/// Checks one prompt's reference sizes. Returns their tokens.
pub(crate) fn check_references(ref_sizes: &[(usize, usize)]) -> Result<usize, Error> {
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
    Ok(ref_tokens)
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
