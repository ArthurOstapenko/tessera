//! Request images, decoded and screened before the queue.

use super::{MaskMode, MaskUse};
use crate::ideogram::magic::{MagicImages, mode::MagicMode};
use crate::ideogram::request::{Plan, Request, change_reference, in_prompt, named, prompts};
use crate::ideogram::safety::{HiveKeys, screen_image, screen_text};
use crate::ideogram::step::{decode_gray_mask, decode_source, rgb_image_to_rgba};
use crate::snapback::{GrayMask, SnapbackParams, diff_snapback, small_snapback};
use std::sync::{Arc, Mutex, PoisonError};
use tessera_engine::codec::{RgbImage, decode_image, resize_bicubic, resize_lanczos};
use tessera_tasks::Error;
use tessera_tasks::api::{Image, ImageRequest, Refused};
use tessera_tasks::png::Format;

type Resize = fn(&[u8], usize, usize, usize, usize) -> Vec<u8>;

/// Held while a request image decodes whole.
static DECODING: Mutex<()> = Mutex::new(());

/// One prompt's references, at the sizes painting reads.
pub(crate) struct Piece {
    pub(crate) prompt: String,
    /// Why Auto mode draws this prompt as written.
    pub(crate) skip: Option<String>,
    pub(super) magic: MagicImages,
    /// Each reference at the size the VAE encodes.
    pub(crate) refs: Vec<Arc<RgbImage>>,
    /// The first reference at the output size, for snapback.
    restore: Option<Arc<RgbImage>>,
    alpha: Option<Vec<u8>>,
    /// The first reference at a fitted generation size.
    probe: Option<RgbImage>,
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
            skip: None,
            magic: MagicImages::default(),
            refs: Vec::new(),
            restore: None,
            alpha: None,
            probe: None,
        }
    }

    /// Keeps `im` snapped, first also at `restore`. Returns the largest.
    pub(crate) fn keep(
        &mut self,
        im: &Arc<RgbImage>,
        restore: Option<(usize, usize)>,
        plan: &Plan,
        prompt_index: usize,
    ) -> Arc<RgbImage> {
        let size = (im.width, im.height);
        let first = self.refs.is_empty();
        let snap = plan.grids[prompt_index][self.refs.len()];
        let restore = restore.filter(|_| first);
        if restore.is_some() && plan.fitted && !plan.strict_mask {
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
    pub(crate) seed: u64,
    pub(crate) pieces: Vec<Piece>,
    pub(crate) finish: Finish,
    pub(crate) tokens: Option<Vec<Vec<u32>>>,
    pub(crate) expanded: Option<(Vec<super::magic::Rewrite>, std::time::Duration)>,
    /// Where a streamed job shows its pictures.
    pub(crate) show: Option<Arc<super::pipeline::Show>>,
}

impl Job {
    /// Screens prompts and references, decoding each at used sizes.
    pub(crate) fn prepare(
        req: &ImageRequest,
        plan: Plan,
        hive: &HiveKeys,
        mode: &MagicMode,
    ) -> Result<Job, Error> {
        let peer = tessera_http::Peer::current();
        let all = prompts(req);
        for (k, &(prompt, _)) in all.iter().enumerate() {
            super::wanted(peer.as_ref())?;
            let what = match all.len() {
                1 => "prompt".into(),
                count => named(k, count),
            };
            screen_text(hive, (&what, "input"), prompt)?;
        }
        if plan.negative_ids.is_some()
            && let Some(prompt) = &req.negative_prompt
        {
            screen_text(hive, ("negative_prompt", "input"), prompt)?;
        }
        super::wanted(peer.as_ref())?;
        let finish = Finish::new(req, &plan, hive)?;
        let mut pieces = Vec::with_capacity(all.len());
        let hosted = matches!(mode, MagicMode::Hosted { .. });
        for (k, &(prompt, raw)) in all.iter().enumerate() {
            let restore = plan.restores[k].then(|| plan.out());
            let mut piece = Piece::new(prompt);
            piece.skip.clone_from(&plan.skips[k]);
            for (i, bytes) in raw.iter().enumerate() {
                let what = in_prompt(k, all.len(), &format!("reference image {i}"));
                // One whole decode at a time bounds request memory.
                let lock = DECODING.lock().unwrap_or_else(PoisonError::into_inner);
                super::wanted(peer.as_ref())?;
                let im = if plan.strict_mask && i == 0 {
                    decode_source(bytes, &mut piece.alpha)
                } else {
                    decode_image(bytes)
                }
                .map_err(|e| Refused(format!("{what}: {e}"), "image"))?;
                super::wanted(peer.as_ref())?;
                if req.opaque
                    && let (Some(alpha), Some(mask)) = (&piece.alpha, &finish.mask)
                    && alpha
                        .iter()
                        .zip(&mask.luma)
                        .any(|(&a, &m)| a < 255 && m < 255)
                {
                    let why = "opaque background conflicts with protected source transparency";
                    return Err(Refused(why.into(), "background").into());
                }
                if let (Format::Jpeg(_), Some(alpha), Some(mask)) =
                    (req.format, &piece.alpha, &finish.mask)
                    && alpha
                        .iter()
                        .zip(&mask.luma)
                        .any(|(&a, &m)| blend(255, a, m) < 255)
                {
                    let why =
                        "a JPEG cannot keep the source's transparent pixels: ask for png or webp";
                    return Err(Refused(why.into(), "output_format").into());
                }
                if plan.use_magic && piece.skip.is_none() {
                    piece.magic.push(bytes, &im, hosted)?;
                }
                if plan.only && hive.visual.is_none() {
                    continue;
                }
                let im = Arc::new(im);
                let used = if plan.only {
                    im.clone()
                } else {
                    piece.keep(&im, restore, &plan, k)
                };
                drop((im, lock));
                // Hive sees the largest copy used, not the upload.
                super::wanted(peer.as_ref())?;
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
            tokens: None,
            expanded: None,
            show: None,
        })
    }
}

/// Steps every decoded output of one request goes through.
pub(crate) struct Finish {
    exact_out: Option<(usize, usize)>,
    mask: Option<GrayMask>,
    strict: bool,
    change_ref: Option<RgbImage>,
    /// `change_ref` at a fitted generation size.
    change_probe: Option<RgbImage>,
    hive: HiveKeys,
    peer: Option<tessera_http::Peer>,
    prompts: usize,
}

impl Finish {
    /// Decodes the request's mask and change reference.
    pub(crate) fn new(req: &ImageRequest, plan: &Plan, hive: &HiveKeys) -> Result<Self, Error> {
        let restore = plan.restores.contains(&true);
        let strict = plan.mask_mode == MaskMode::Strict;
        let changed = Request::read(req)?.change_reference;
        let _decode = (req.mask.is_some() || changed.is_some())
            .then(|| DECODING.lock().unwrap_or_else(PoisonError::into_inner));
        let mask = req
            .mask
            .as_deref()
            .filter(|_| restore)
            .map(|b| decode_gray_mask(b, plan.mask_mode))
            .transpose()?;
        if mask
            .as_ref()
            .is_some_and(|m| m.alpha && !strict && m.luma.iter().all(|&v| v == 0))
        {
            let why = "the mask marks no pixel to edit: alpha 0 marks the edit area";
            return Err(Refused(why.into(), "mask").into());
        }
        let mut change_probe = None;
        let change_ref = match change_reference(changed.filter(|_| restore))? {
            None => None,
            Some(bytes) => {
                let im = decode_image(&bytes)
                    .map_err(|e| Refused(format!("change_reference: {e}"), "change_reference"))?;
                if plan.fitted {
                    change_probe = Some(fit(&im, plan.size, resize_lanczos));
                    None
                } else {
                    let out = plan.out();
                    match (im.width, im.height) == out {
                        true => Some(im),
                        false => Some(fit(&im, out, resize_lanczos)),
                    }
                }
            }
        };
        Ok(Self {
            exact_out: plan.exact_out,
            mask,
            strict,
            change_ref,
            change_probe,
            hive: hive.clone(),
            peer: tessera_http::Peer::current(),
            prompts: req.batch.len() + 1,
        })
    }

    /// How the mask shapes the pictures, if there is one.
    pub(crate) fn mask_use(&self) -> Option<MaskUse> {
        Some(match self.mask.as_ref()? {
            _ if self.strict => MaskUse::Composite,
            m if m.alpha => MaskUse::KeepOutside,
            _ => MaskUse::ChangeMap,
        })
    }

    /// Resizes, restores and screens one decoded image of piece `k`.
    pub(crate) fn finish(&self, k: usize, piece: &Piece, rgb: RgbImage) -> Result<Image, Error> {
        super::wanted(self.peer.as_ref())?;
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
            (Some(restore), _, _) if self.strict => {
                let m = mask.ok_or("strict mask missing")?;
                if (m.width, m.height) != (rgb.width, rgb.height) {
                    let why = "strict mask must match the output size";
                    return Err(Refused(why.into(), "mask").into());
                }
                apply_alpha(&mut rgb, restore, m);
                rgb
            }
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
        super::wanted(self.peer.as_ref())?;
        let what = in_prompt(k, self.prompts, "output image");
        screen_image(&self.hive, (&what, "output"), &rgb)?;
        let mut image = rgb_image_to_rgba(&rgb);
        if let (Some(alpha), Some(mask)) = (&piece.alpha, mask) {
            let pixels = image.rgba.as_chunks_mut::<4>().0;
            for ((p, &src), &w) in pixels.iter_mut().zip(alpha).zip(&mask.luma) {
                p[3] = blend(255, src, w);
            }
        }
        Ok(image)
    }
}

fn blend(new: u8, old: u8, weight: u8) -> u8 {
    let w = u32::from(weight);
    ((u32::from(new) * w + u32::from(old) * (255 - w) + 127) / 255) as u8
}

/// Composites in byte space, preserving unedited pixels exactly.
fn apply_alpha(rgb: &mut RgbImage, original: &RgbImage, mask: &GrayMask) {
    for ((dst, src), &a) in rgb
        .pixels
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(original.pixels.as_chunks::<3>().0)
        .zip(&mask.luma)
    {
        for (c, &s) in dst.iter_mut().zip(src) {
            *c = blend(*c, s, a);
        }
    }
}
