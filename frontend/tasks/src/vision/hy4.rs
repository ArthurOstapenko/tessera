//! Hy4-flash vision preprocessing and tower execution for multimodal chat.

use crate::Error;
use crate::vision::{MERGE, PATCH, decode_image, resize_lanczos, smart_resize};
use std::sync::{Mutex, mpsc};
use tessera_bundle::{DecoderVision, VisionKind};
use tessera_engine::progress::Progress;
use tessera_engine::{Model, Recipe, Settings, Tensor, VisualPrompt, VisualSpan};

const PATCH_DIM: usize = 3 * PATCH * PATCH;

struct PackedBatch {
    total_m: usize,
    patches: Vec<f32>,
    pos_ids: Vec<u32>,
    pos_w: Vec<f32>,
    bounds: Vec<u32>,
}

type VisReply = mpsc::Sender<Result<Vec<f32>, String>>;
type VisJob = (PackedBatch, VisReply);

/// Running Hy4-flash vision tower for multimodal chat prompts.
pub struct Hy4Vision {
    jobs: Mutex<mpsc::Sender<VisJob>>,
    newline: Option<Vec<f32>>,
    pos_grid: usize,
    min_pixels: usize,
    max_pixels: usize,
    image_token: u32,
    max_merged: usize,
}

impl Hy4Vision {
    /// Loads the vision tower on a dedicated worker thread.
    pub fn open(vis: DecoderVision, settings: Settings) -> Result<Self, Error> {
        if vis.kind != VisionKind::Hy4 {
            return Err("expected Hy4 vision descriptor".into());
        }
        let pos_grid = vis.pos_grid;
        let min_pixels = vis.min_pixels;
        let max_pixels = vis.max_pixels;
        let image_token = vis.image_token;
        let max_merged = vis.max_merged;
        let (tx, rx) = mpsc::channel::<VisJob>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<Option<Vec<f32>>, String>>();
        std::thread::Builder::new()
            .name("tessera-vision".into())
            .spawn(move || {
                let loaded = match tessera_bundle::load_vision(&vis) {
                    Ok(l) => l,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                let recipe = Recipe {
                    pins: loaded.pins,
                    ..Recipe::default()
                };
                let mut model = match Model::open_loaded(
                    loaded.graph,
                    &recipe,
                    &settings,
                    &loaded.weights,
                    &Progress::default(),
                ) {
                    Ok(m) => {
                        let _ = ready_tx.send(Ok(loaded.newline));
                        m
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                while let Ok((b, reply)) = rx.recv() {
                    let inputs = vec![
                        Tensor::f32(vec![b.total_m, 4, PATCH_DIM], b.patches),
                        Tensor::u32(vec![b.total_m, 4, 4], b.pos_ids),
                        Tensor::f32(vec![b.total_m, 4, 4], b.pos_w),
                        Tensor::u32(vec![b.total_m, 4, 2], b.bounds),
                    ];
                    let res = model
                        .run(&inputs)
                        .map_err(|e| e.to_string())
                        .and_then(|out| {
                            out[0]
                                .floats()
                                .map(|s| s.to_vec())
                                .map_err(|e| e.to_string())
                        });
                    let _ = reply.send(res);
                }
            })?;
        let newline = ready_rx
            .recv()
            .map_err(|_| "vision worker exited before loading")?
            .map_err(Error::from)?;
        Ok(Self {
            jobs: Mutex::new(tx),
            newline,
            pos_grid,
            min_pixels,
            max_pixels,
            image_token,
            max_merged,
        })
    }

    fn run_batch(&self, inputs: PackedBatch) -> Result<Vec<f32>, Error> {
        let (tx, rx) = mpsc::channel();
        self.jobs
            .lock()
            .map_err(|_| "vision worker poisoned")?
            .send((inputs, tx))
            .map_err(|_| "vision worker stopped")?;
        rx.recv()
            .map_err(|_| "vision worker dropped reply")?
            .map_err(Error::from)
    }

    /// Encodes images and expands placeholder tokens.
    pub fn encode(
        &self,
        prompt: Vec<u32>,
        raw_images: &[Vec<u8>],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let mut prepped = Vec::with_capacity(raw_images.len());
        for bytes in raw_images {
            let im = decode_image(bytes)?;
            let (th, tw) = smart_resize(im.height, im.width, self.min_pixels, self.max_pixels)?;
            let rgb = resize_lanczos(&im.pixels, im.width, im.height, tw, th);
            let (vit_h, vit_w) = (th / PATCH, tw / PATCH);
            let merged = (vit_h / MERGE) * (vit_w / MERGE);
            if merged > self.max_merged {
                return Err(format!(
                    "image needs {merged} merged tokens (max {})",
                    self.max_merged
                )
                .into());
            }
            prepped.push(Prepared { vit_h, vit_w, rgb });
        }

        let mut all_embeds: Vec<f32> = Vec::new();
        let mut hidden = 0usize;
        let mut raw_spans: Vec<(u32, u32, u32, u32, u32)> = Vec::with_capacity(prepped.len());

        let mut start = 0usize;
        while start < prepped.len() {
            let mut end = start;
            let mut chunk_merged = 0usize;
            while end < prepped.len() {
                let m = prepped[end].merged();
                if end > start && chunk_merged + m > self.max_merged {
                    break;
                }
                chunk_merged += m;
                end += 1;
            }
            let inputs = pack_batch(&prepped[start..end], self.pos_grid);
            let floats = self.run_batch(inputs)?;
            let h = floats.len() / chunk_merged.max(1);
            if hidden == 0 {
                hidden = h;
            }
            let mut cursor = 0usize;
            for p in &prepped[start..end] {
                let (mh, mw) = (p.vit_h / MERGE, p.vit_w / MERGE);
                let embed_off = (all_embeds.len() / hidden.max(1)) as u32;
                let row_stride = if self.newline.is_some() { mw + 1 } else { mw };
                for r in 0..mh {
                    let src0 = (cursor + r * mw) * hidden;
                    let src1 = src0 + mw * hidden;
                    all_embeds.extend_from_slice(&floats[src0..src1]);
                    if let Some(nl) = &self.newline {
                        all_embeds.extend_from_slice(nl);
                    }
                }
                cursor += mh * mw;
                let len = (mh * row_stride) as u32;
                raw_spans.push((len, embed_off, mh as u32, mw as u32, row_stride as u32));
            }
            start = end;
        }

        let mut expanded = Vec::with_capacity(prompt.len() + all_embeds.len() / hidden.max(1));
        let mut spans = Vec::with_capacity(raw_spans.len());
        let mut img_i = 0usize;
        for tok in prompt {
            if tok == self.image_token {
                let Some(&(len, embed_off, grid_h, grid_w, row_stride)) = raw_spans.get(img_i)
                else {
                    return Err("more image tokens in prompt than supplied images".into());
                };
                spans.push(VisualSpan {
                    pos: expanded.len() as u32,
                    len,
                    embed_off,
                    grid_h,
                    grid_w,
                    row_stride,
                });
                expanded.resize(expanded.len() + len as usize, self.image_token);
                img_i += 1;
            } else {
                expanded.push(tok);
            }
        }
        if img_i != raw_spans.len() {
            return Err(format!(
                "prompt had {img_i} image placeholders for {} images",
                raw_spans.len()
            )
            .into());
        }
        Ok((
            expanded,
            VisualPrompt {
                embeddings: all_embeds,
                hidden,
                spans,
            },
        ))
    }
}

struct Prepared {
    vit_h: usize,
    vit_w: usize,
    rgb: Vec<u8>,
}

impl Prepared {
    fn merged(&self) -> usize {
        (self.vit_h / MERGE) * (self.vit_w / MERGE)
    }
}

/// Bilinear coordinate matching PyTorch `scale_factor=(n + 0.1) / g, align_corners=False`.
fn pos_lerp(i: usize, n: usize, g: usize) -> (usize, usize, f32) {
    let scale = (n as f64 + 0.1) / g as f64;
    let src = ((i as f64 + 0.5) / scale - 0.5).max(0.0);
    let f = src.floor() as usize;
    let i0 = f.min(g - 1);
    let i1 = (i0 + 1).min(g - 1);
    let w1 = if i0 == i1 {
        0.0
    } else {
        (src - f as f64) as f32
    };
    (i0, i1, w1)
}

/// Packs images into vision tower input tensors.
fn pack_batch(images: &[Prepared], grid: usize) -> PackedBatch {
    let total_m: usize = images.iter().map(Prepared::merged).sum();
    let total_p = total_m * 4;
    let mut patches = vec![0.0f32; total_p * PATCH_DIM];
    let mut pos_ids = Vec::with_capacity(total_p * 4);
    let mut pos_w = Vec::with_capacity(total_p * 4);
    let mut bounds = Vec::with_capacity(total_p * 2);

    let mut p_off = 0usize;
    for im in images {
        let (mh, mw) = (im.vit_h / MERGE, im.vit_w / MERGE);
        let n_p = im.vit_h * im.vit_w;
        let (b0, b1) = (p_off as u32, (p_off + n_p) as u32);
        let img_w = im.vit_w * PATCH;

        let mut p_idx = p_off;
        for mr in 0..mh {
            for mc in 0..mw {
                for (dr, dc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (pr, pc) = (mr * 2 + dr, mc * 2 + dc);
                    let dst = &mut patches[p_idx * PATCH_DIM..(p_idx + 1) * PATCH_DIM];
                    for c in 0..3 {
                        for py in 0..PATCH {
                            let gy = pr * PATCH + py;
                            for px in 0..PATCH {
                                let gx = pc * PATCH + px;
                                let u = im.rgb[(gy * img_w + gx) * 3 + c] as f32;
                                dst[(c * PATCH + py) * PATCH + px] = (u / 255.0 - 0.5) / 0.5;
                            }
                        }
                    }
                    let (y0, y1, wy1) = pos_lerp(pr, im.vit_h, grid);
                    let (x0, x1, wx1) = pos_lerp(pc, im.vit_w, grid);
                    let (wy0, wx0) = (1.0 - wy1, 1.0 - wx1);
                    // +1 skips unused CLS row 0 in position_embedding.
                    pos_ids.extend_from_slice(&[
                        (1 + y0 * grid + x0) as u32,
                        (1 + y0 * grid + x1) as u32,
                        (1 + y1 * grid + x0) as u32,
                        (1 + y1 * grid + x1) as u32,
                    ]);
                    pos_w.extend_from_slice(&[wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1]);
                    bounds.extend_from_slice(&[b0, b1]);
                    p_idx += 1;
                }
            }
        }
        p_off += n_p;
    }

    PackedBatch {
        total_m,
        patches,
        pos_ids,
        pos_w,
        bounds,
    }
}
