//! Request images, decoded and screened before the queue.

use crate::ideogram::magic::{MagicImages, mode::MagicMode};
use crate::ideogram::request::{Plan, prompts};
use crate::ideogram::safety::{HiveKeys, screen_image, screen_prompt};
use crate::ideogram::schedule::{fitted_reference, snap_reference_size};
use crate::ideogram::step::{decode_gray_mask, rgb_image_to_rgba};
use crate::snapback::{GrayMask, SnapbackParams, diff_snapback, small_snapback};
use std::sync::{Arc, Mutex, PoisonError};
use tessera_tasks::Error;
use tessera_tasks::api::{Image, ImageRequest, InvalidRequest};
use tessera_tasks::vision::{RgbImage, decode_image, resize_bicubic, resize_lanczos};

type Resize = fn(&[u8], usize, usize, usize, usize) -> Vec<u8>;

/// Held while a request image decodes whole.
static DECODING: Mutex<()> = Mutex::new(());

/// One prompt's references, at the sizes painting reads.
pub(crate) struct Piece {
    pub(crate) prompt: String,
    pub(super) magic: MagicImages,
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

impl Piece {
    pub(crate) fn new(prompt: &str) -> Self {
        Self {
            prompt: prompt.to_string(),
            magic: MagicImages::default(),
            refs: Vec::new(),
            restore: None,
            probe: None,
            scale: None,
        }
    }

    /// Keeps `im` snapped, first also at `restore`. Returns the largest.
    pub(crate) fn keep(
        &mut self,
        im: &Arc<RgbImage>,
        restore: Option<(usize, usize)>,
        plan: &Plan,
    ) -> Arc<RgbImage> {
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
        if restore.is_some() && plan.fitted {
            self.probe = Some(fit(im, plan.size, resize_lanczos));
        }
        let at = |to: (usize, usize), resize: Resize| match to == size {
            true => im.clone(),
            false => Arc::new(fit(im, to, resize)),
        };
        let snapped = at(snap, resize_bicubic);
        self.refs.push(snapped.clone());
        // Snapback fits its reference with Lanczos, as here.
        if let Some(r) = restore {
            let whole = at(r, resize_lanczos);
            self.restore = Some(whole.clone());
            return whole;
        }
        snapped
    }
}

/// One request, decoded and screened before it waits.
pub(crate) struct Job {
    pub(crate) plan: Plan,
    pub(crate) n: usize,
    pub(crate) seed: u32,
    pub(crate) pieces: Vec<Piece>,
    pub(crate) finish: Finish,
    pub(crate) expanded: Option<(Vec<Option<super::magic::Expansion>>, std::time::Duration)>,
}

impl Job {
    /// Screens prompts and references, decoding each at used sizes.
    pub(crate) fn prepare(
        req: &ImageRequest,
        plan: Plan,
        hive: &HiveKeys,
        mode: &MagicMode,
    ) -> Result<Job, Error> {
        let all = prompts(req);
        for (prompt, _) in &all {
            screen_prompt(hive, prompt)?;
        }
        if plan.negative_ids.is_some()
            && let Some(prompt) = &req.negative_prompt
        {
            screen_prompt(hive, prompt)?;
        }
        let finish = Finish::new(req, &plan, hive)?;
        let mut pieces = Vec::with_capacity(all.len());
        let hosted = matches!(mode, MagicMode::Hosted { .. });
        for (k, &(prompt, raw)) in all.iter().enumerate() {
            let restore = plan.restores[k].then(|| plan.out());
            let mut piece = Piece::new(prompt);
            for (i, bytes) in raw.iter().enumerate() {
                let what = format!("reference image {i}");
                // One whole decode at a time bounds request memory.
                let lock = DECODING.lock().unwrap_or_else(PoisonError::into_inner);
                let im = decode_image(bytes).map_err(|e| InvalidRequest(format!("{what}: {e}")))?;
                if plan.use_magic {
                    piece.magic.push(bytes, &im, hosted)?;
                }
                let im = Arc::new(im);
                let used = piece.keep(&im, restore, &plan);
                drop((lock, im));
                // Hive sees the largest copy used, not the upload.
                screen_image(hive, (&what, "input"), &used)?;
            }
            pieces.push(piece);
        }
        let (n, seed) = (req.n.max(1), req.seed);
        Ok(Job {
            plan,
            n,
            seed,
            pieces,
            finish,
            expanded: None,
        })
    }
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
        let restore = plan.restores.contains(&true);
        let mask = req
            .mask
            .as_deref()
            .filter(|_| restore)
            .map(decode_gray_mask)
            .transpose()?;
        let mut change_probe = None;
        let change_ref = match req.change_reference.as_deref().filter(|_| restore) {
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
