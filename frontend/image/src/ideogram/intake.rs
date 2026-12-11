//! Request images decoded one at a time, at used sizes.

use crate::ideogram::request::Plan;
use crate::ideogram::safety::{HiveKeys, screen_image};
use crate::ideogram::schedule::snap_reference_size;
use crate::ideogram::step::{decode_gray_mask, rgb_image_to_rgba};
use crate::snapback::{GrayMask, SnapbackParams, diff_snapback};
use std::sync::Arc;
use tessera_tasks::Error;
use tessera_tasks::api::{Image, ImageRequest, InvalidRequest};
use tessera_tasks::vision::{RgbImage, decode_image, resize_bicubic, resize_lanczos};

type Resize = fn(&[u8], usize, usize, usize, usize) -> Vec<u8>;

/// One prompt's references, at the sizes painting reads.
pub(crate) struct Piece<'a> {
    pub(crate) prompt: &'a str,
    /// Each reference at its snapped size, for the VAE.
    pub(crate) refs: Vec<Arc<RgbImage>>,
    /// The first reference at the output size, for snapback.
    restore: Option<Arc<RgbImage>>,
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
        }
    }

    /// Keeps reference `im` snapped, and first at `restore` size.
    pub(crate) fn keep(&mut self, im: RgbImage, restore: Option<(usize, usize)>) {
        let size = (im.width, im.height);
        let snap = snap_reference_size(size.0, size.1);
        let restore = restore.filter(|_| self.refs.is_empty());
        // Snapback fits its reference with Lanczos, as here.
        let restored = restore.filter(|&r| r != size);
        let restored = restored.map(|r| Arc::new(fit(&im, r, resize_lanczos)));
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
    screen_image(hive, &what, &im)?;
    Ok(im)
}

/// Steps every decoded output of one request goes through.
pub(crate) struct Finish {
    exact_out: Option<(usize, usize)>,
    mask: Option<GrayMask>,
    change_ref: Option<RgbImage>,
    hive: HiveKeys,
}

impl Finish {
    /// Decodes the request's mask and change reference.
    pub(crate) fn new(req: &ImageRequest, plan: &Plan, hive: &HiveKeys) -> Result<Self, Error> {
        let mask = req.mask.as_deref().map(decode_gray_mask).transpose()?;
        let change_ref = match req.change_reference.as_deref() {
            None => None,
            Some(bytes) => {
                let im = decode_image(bytes)
                    .map_err(|e| InvalidRequest(format!("change_reference: {e}")))?;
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
            hive: hive.clone(),
        })
    }

    /// Resizes, restores and screens one decoded image of `piece`.
    pub(crate) fn finish(&self, piece: &Piece, rgb: RgbImage) -> Result<Image, Error> {
        let mut rgb = rgb;
        if let Some((ow, oh)) = self.exact_out {
            rgb = RgbImage {
                width: ow,
                height: oh,
                pixels: resize_bicubic(&rgb.pixels, rgb.width, rgb.height, ow, oh),
            };
        }
        if let Some(restore) = &piece.restore {
            rgb = diff_snapback(
                &rgb,
                restore,
                self.mask.as_ref(),
                self.change_ref.as_ref(),
                SnapbackParams::default(),
            );
        }
        screen_image(&self.hive, "output image", &rgb)?;
        Ok(rgb_image_to_rgba(&rgb))
    }
}
