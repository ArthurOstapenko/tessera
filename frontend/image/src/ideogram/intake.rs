//! Request images decoded one at a time, at used sizes.

use crate::ideogram::request::Plan;
use crate::ideogram::safety::{HiveKeys, screen_image};
use crate::ideogram::schedule::{fitted_reference, snap_reference_size};
use crate::ideogram::step::{decode_gray_mask, rgb_image_to_rgba};
use crate::snapback::{GrayMask, SnapbackParams, diff_snapback, small_snapback};
use std::sync::Arc;
use tessera_tasks::Error;
use tessera_tasks::api::{Image, ImageRequest, InvalidRequest};
use tessera_tasks::vision::{RgbImage, decode_image, resize_bicubic, resize_lanczos};

type Resize = fn(&[u8], usize, usize, usize, usize) -> Vec<u8>;

/// One prompt's references, at the sizes painting reads.
pub(crate) struct Piece<'a> {
    pub(crate) prompt: &'a str,
    /// Each reference at the size the VAE encodes.
    pub(crate) refs: Vec<Arc<RgbImage>>,
    /// The first reference at the output size, for snapback.
    restore: Option<Arc<RgbImage>>,
    /// The first reference at a fitted generation size.
    probe: Option<RgbImage>,
    /// Linear scale of a fitted first reference, for the others.
    scale: Option<f64>,
}

/// `im` resized to `size` with `resize`.
fn fit(im: &RgbImage, size: (usize, usize), resize: Resize) -> RgbImage {
    RgbImage {
        width: size.0,
        height: size.1,
        pixels: resize(&im.pixels, im.width, im.height, size.0, size.1),
    }
}

impl<'a> Piece<'a> {
    pub(crate) fn new(prompt: &'a str) -> Self {
        Self {
            prompt,
            refs: Vec::new(),
            restore: None,
            probe: None,
            scale: None,
        }
    }

    /// Keeps reference `im` snapped, and first at `restore` size.
    pub(crate) fn keep(&mut self, im: RgbImage, restore: Option<(usize, usize)>, plan: &Plan) {
        let size = (im.width, im.height);
        let first = self.refs.is_empty();
        // A fitted plan scales references as the output, as unfitted.
        let snap = match (first && plan.fitted, self.scale) {
            (true, _) => {
                let area = (plan.size.0 * plan.size.1) as f64 / (size.0 * size.1) as f64;
                self.scale = Some(area.sqrt());
                plan.size
            }
            (false, Some(scale)) => fitted_reference(size.0, size.1, scale),
            (false, None) => snap_reference_size(size.0, size.1),
        };
        let restore = restore.filter(|_| first);
        // Snapback fits its reference with Lanczos, as here.
        let restored = restore.filter(|&r| r != size);
        let restored = restored.map(|r| Arc::new(fit(&im, r, resize_lanczos)));
        if restore.is_some() && plan.fitted {
            self.probe = Some(fit(&im, plan.size, resize_lanczos));
        }
        let snapped = (snap != size).then(|| Arc::new(fit(&im, snap, resize_bicubic)));
        let im = Arc::new(im);
        if restore.is_some() {
            self.restore = Some(restored.unwrap_or_else(|| im.clone()));
        }
        self.refs.push(snapped.unwrap_or(im));
    }
}

/// Decodes and screens reference `i` of a prompt.
pub(crate) fn reference(i: usize, bytes: &[u8], hive: &HiveKeys) -> Result<RgbImage, Error> {
    let what = format!("reference image {i}");
    let im = decode_image(bytes).map_err(|e| InvalidRequest(format!("{what}: {e}")))?;
    screen_image(hive, (&what, "input"), &im)?;
    Ok(im)
}

/// Steps every decoded output of one request goes through.
pub(crate) struct Finish {
    exact_out: Option<(usize, usize)>,
    mask: Option<GrayMask>,
    change_ref: Option<RgbImage>,
    /// `change_ref` at a fitted generation size.
    change_probe: Option<RgbImage>,
    hive: HiveKeys,
}

impl Finish {
    /// Decodes the request's mask and change reference.
    pub(crate) fn new(req: &ImageRequest, plan: &Plan, hive: &HiveKeys) -> Result<Self, Error> {
        let mask = req.mask.as_deref().map(decode_gray_mask).transpose()?;
        let mut change_probe = None;
        let change_ref = match req.change_reference.as_deref() {
            None => None,
            Some(bytes) => {
                let im = decode_image(bytes)
                    .map_err(|e| InvalidRequest(format!("change_reference: {e}")))?;
                if plan.fitted {
                    change_probe = Some(fit(&im, plan.size, resize_lanczos));
                }
                let out = plan.out();
                match (im.width, im.height) == out {
                    true => Some(im),
                    false => Some(fit(&im, out, resize_lanczos)),
                }
            }
        };
        Ok(Self {
            exact_out: plan.exact_out,
            mask,
            change_ref,
            change_probe,
            hive: hive.clone(),
        })
    }

    /// Resizes, restores and screens one decoded image of `piece`.
    pub(crate) fn finish(&self, piece: &Piece, rgb: RgbImage) -> Result<Image, Error> {
        let (small, mut rgb) = match self.exact_out {
            Some(out) => {
                let big = fit(&rgb, out, resize_bicubic);
                (Some(rgb), big)
            }
            None => (None, rgb),
        };
        let params = SnapbackParams::default();
        let mask = self.mask.as_ref();
        rgb = match (&piece.restore, &piece.probe, &small) {
            // Upscaling loses detail: look for changes before it.
            (Some(restore), Some(probe), Some(small)) => {
                let cref = self.change_probe.as_ref().unwrap_or(probe);
                small_snapback(&rgb, restore, mask, (small, cref), params)
            }
            (Some(restore), _, _) => {
                diff_snapback(&rgb, restore, mask, self.change_ref.as_ref(), params)
            }
            (None, _, _) => rgb,
        };
        screen_image(&self.hive, ("output image", "output"), &rgb)?;
        Ok(rgb_image_to_rgba(&rgb))
    }
}
