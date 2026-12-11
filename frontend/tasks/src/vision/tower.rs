//! Shared vision tower worker thread for multimodal chat models.

use crate::Error;
use crate::vision::{MERGE, PATCH, decode_image, resize_lanczos, smart_resize};
use crate::worker::Stopped;
pub(crate) use scattered_collect::declarative::{gather, scatter};
use std::sync::{Mutex, mpsc};
use tessera_bundle::{DecoderVision, LoadedVision};
use tessera_engine::progress::Progress;
use tessera_engine::{Dtype, Model, Recipe, Settings, Tensor, VisualPrompt, VisualSpan};

const HY4_PATCH_DIM: usize = 3 * PATCH * PATCH;

/// Encoded batch embeddings, hidden width, and placeholder spans.
pub(crate) type EncodedBatch = (Vec<f32>, usize, Vec<RawSpan>);

/// One multimodal vision tower's encoding and prompt markers.
pub(crate) struct VisionCodec {
    pub kind: &'static str,
    pub model_name: &'static str,
    pub image_marks: Option<(&'static str, &'static str)>,
    pub prepend_visual: bool,
    pub encode: fn(&VisionTower, &[Vec<u8>]) -> Result<EncodedBatch, Error>,
}

gather! {
    /// Every vision tower codec registered in this crate.
    #[gather]
    pub(crate) static CODECS: scattered_collect::ScatteredSlice<VisionCodec>;
}

/// Registers a vision tower codec.
macro_rules! codec {
    ($codec:expr) => {
        const _: () = {
            $crate::vision::tower::scatter! {
                #[scatter($crate::vision::tower::CODECS)]
                static CODEC: $crate::vision::tower::VisionCodec = $codec;
            }
        };
    };
}
pub(crate) use codec;

/// Builds vision tower input tensors on the worker thread.
pub(crate) type MakeInputs = Box<dyn FnOnce() -> Vec<Tensor> + Send>;

pub(crate) type ModelReply = mpsc::Sender<Result<Vec<f32>, String>>;
pub(crate) type ModelJob<I> = (I, ModelReply);
pub(crate) type ModelJobs<I> = Mutex<mpsc::Sender<ModelJob<I>>>;

/// Keeps channel failures distinct from model errors.
pub(crate) fn vision_reply(
    jobs: &ModelJobs<MakeInputs>,
    make: MakeInputs,
) -> Result<Vec<f32>, Error> {
    let (tx, rx) = mpsc::channel();
    jobs.lock()
        .map_err(|_| Stopped("vision worker poisoned"))?
        .send((make, tx))
        .map_err(|_| Stopped("vision worker stopped"))?;
    rx.recv()
        .map_err(|_| Stopped("vision worker dropped reply"))?
        .map_err(Error::from)
}

pub(crate) type LoadedParts<M> = (
    tessera_engine::Graph,
    Vec<tessera_engine::Weight>,
    tessera_engine::Pins,
    M,
);

/// Spawns a worker hosting one `Model`. Sizing plans `largest` too.
pub(crate) fn spawn_model_worker<I, M, L, F>(
    thread_name: &str,
    settings: Settings,
    load: L,
    into_tensors: F,
    largest: Option<MakeInputs>,
) -> Result<(ModelJobs<I>, M), Error>
where
    I: Send + 'static,
    M: Send + 'static,
    L: FnOnce() -> Result<LoadedParts<M>, String> + Send + 'static,
    F: Fn(I) -> Vec<Tensor> + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<ModelJob<I>>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<M, String>>();
    // Sizing counts the tower: load in the caller's scopes.
    let open = crate::worker::scoped(move || {
        let (graph, weights, pins, meta) = load()?;
        let mut recipe = Recipe {
            pins,
            ..Recipe::default()
        };
        if recipe.pins.is_native() {
            recipe.dtype.push(Dtype::new(":operand", "f32")?);
            recipe.settle();
        }
        let opened = Model::open_loaded(graph, &recipe, &settings, &weights, &Progress::default());
        let mut model = opened.map_err(|e| e.to_string())?;
        if let Some(make) = largest {
            model.plan_for(&make()).map_err(|e| e.to_string())?;
        }
        Ok((model, meta))
    });
    std::thread::Builder::new()
        .name(thread_name.into())
        .spawn(move || {
            let mut model = match open() {
                Ok((model, meta)) => {
                    let _ = ready_tx.send(Ok(meta));
                    model
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            while let Ok((packed, reply)) = rx.recv() {
                let inputs = into_tensors(packed);
                let res = model
                    .run(&inputs)
                    .map_err(|e| e.to_string())
                    .and_then(|out| {
                        let mut all = Vec::new();
                        for t in &out {
                            all.extend_from_slice(t.floats().map_err(|e| e.to_string())?);
                        }
                        Ok(all)
                    });
                let _ = reply.send(res);
            }
        })?;
    let meta = ready_rx
        .recv()
        .map_err(|_| format!("{thread_name} worker exited before loading"))?
        .map_err(Error::from)?;
    Ok((Mutex::new(tx), meta))
}

/// Running multimodal vision tower for chat prompts.
pub struct VisionTower {
    codec: &'static VisionCodec,
    jobs: ModelJobs<MakeInputs>,
    newline: Option<Vec<f32>>,
    pub(crate) pos_embed: Option<Vec<f32>>,
    pub(crate) max_hw: [usize; 2],
    pub(crate) pos_grid: usize,
    pub(crate) min_pixels: usize,
    pub(crate) max_pixels: usize,
    image_token: u32,
    pub(crate) max_merged: usize,
}

impl VisionTower {
    /// Loads the vision tower on a dedicated worker thread.
    pub fn open(vis: DecoderVision, settings: Settings) -> Result<Self, Error> {
        let desc = vis.clone();
        Self::open_with(vis, settings, move || {
            tessera_bundle::load_vision(&desc).map_err(|e| e.to_string())
        })
    }

    /// Loads the vision tower with a custom weight loader.
    pub fn open_with(
        vis: DecoderVision,
        settings: Settings,
        load: impl FnOnce() -> Result<LoadedVision, String> + Send + 'static,
    ) -> Result<Self, Error> {
        let codec = CODECS
            .iter()
            .find(|c| c.kind == vis.kind)
            .ok_or_else(|| format!("unknown vision kind `{}`", vis.kind))?;
        let max_hw = DecoderVision::parse_image_hw(&vis.json);
        let pos_grid = vis.pos_grid;
        let min_pixels = vis.min_pixels;
        let max_pixels = vis.max_pixels;
        let image_token = vis.image_token;
        let max_merged = vis.max_merged;
        let (jobs, (newline, pos_embed)) = spawn_model_worker(
            "tessera-vision",
            settings,
            move || {
                let l = load()?;
                Ok((l.graph, l.weights, l.pins, (l.newline, l.pos_embed)))
            },
            |f: MakeInputs| f(),
            None,
        )?;
        Ok(Self {
            codec,
            jobs,
            newline,
            pos_embed,
            max_hw,
            pos_grid,
            min_pixels,
            max_pixels,
            image_token,
            max_merged,
        })
    }

    /// Model identifier advertised on `/v1/models`.
    pub fn model_name(&self) -> &'static str {
        self.codec.model_name
    }

    /// Fallback `(image_mark, wrapped_mark)` when a template drops images.
    pub fn image_marks(&self) -> Option<(&'static str, &'static str)> {
        self.codec.image_marks
    }

    pub(crate) fn run_batch(&self, make_inputs: MakeInputs) -> Result<Vec<f32>, Error> {
        vision_reply(&self.jobs, make_inputs)
    }

    /// Encodes images and expands placeholder tokens.
    pub fn encode(
        &self,
        prompt: Vec<u32>,
        raw_images: &[Vec<u8>],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let (all_embeds, hidden, raw_spans) = (self.codec.encode)(self, raw_images)?;
        if self.codec.prepend_visual {
            let total = raw_spans.first().map_or(0, |s| s.0 as usize);
            let text: Vec<u32> = prompt
                .into_iter()
                .filter(|&id| id != self.image_token)
                .collect();
            let mut expanded = Vec::with_capacity(total + text.len());
            expanded.resize(total, self.image_token);
            expanded.extend_from_slice(&text);
            let spans = raw_spans
                .into_iter()
                .map(|(len, embed_off, grid_h, grid_w, row_stride)| VisualSpan {
                    pos: 0,
                    len,
                    embed_off,
                    grid_h,
                    grid_w,
                    row_stride,
                })
                .collect();
            return Ok((
                expanded,
                VisualPrompt {
                    embeddings: all_embeds,
                    hidden,
                    spans,
                },
            ));
        }
        expand_prompt(prompt, self.image_token, raw_spans, all_embeds, hidden)
    }

    pub(crate) fn run_chunks<T>(
        &self,
        prepped: &[T],
        grid: impl Fn(&T) -> (usize, usize),
        pack: impl Fn(&[T]) -> MakeInputs,
    ) -> Result<EncodedBatch, Error> {
        let mut all_embeds = Vec::new();
        let mut hidden = 0usize;
        let mut raw_spans = Vec::with_capacity(prepped.len());
        let mut start = 0usize;
        while start < prepped.len() {
            let mut end = start;
            let mut chunk_merged = 0usize;
            while end < prepped.len() {
                let (mh, mw) = grid(&prepped[end]);
                let m = mh * mw;
                if end > start && chunk_merged + m > self.max_merged {
                    break;
                }
                chunk_merged += m;
                end += 1;
            }
            let floats = self.run_batch(pack(&prepped[start..end]))?;
            let h = floats.len() / chunk_merged.max(1);
            if hidden == 0 {
                hidden = h;
            }
            let grids: Vec<(usize, usize)> = prepped[start..end].iter().map(&grid).collect();
            append_chunk_embeds(
                &grids,
                &floats,
                hidden,
                self.newline.as_deref(),
                &mut all_embeds,
                &mut raw_spans,
            );
            start = end;
        }
        Ok((all_embeds, hidden, raw_spans))
    }
}

pub(crate) type RawSpan = (u32, u32, u32, u32, u32);

/// Interleaves optional per-row newline embeddings into `all_embeds`.
pub(crate) fn append_chunk_embeds(
    grids: &[(usize, usize)],
    floats: &[f32],
    hidden: usize,
    newline: Option<&[f32]>,
    all_embeds: &mut Vec<f32>,
    raw_spans: &mut Vec<RawSpan>,
) {
    let mut cursor = 0usize;
    for &(mh, mw) in grids {
        let embed_off = (all_embeds.len() / hidden.max(1)) as u32;
        let row_stride = if newline.is_some() { mw + 1 } else { mw };
        for r in 0..mh {
            let src0 = (cursor + r * mw) * hidden;
            let src1 = src0 + mw * hidden;
            all_embeds.extend_from_slice(&floats[src0..src1]);
            if let Some(nl) = newline {
                all_embeds.extend_from_slice(nl);
            }
        }
        cursor += mh * mw;
        raw_spans.push((
            (mh * row_stride) as u32,
            embed_off,
            mh as u32,
            mw as u32,
            row_stride as u32,
        ));
    }
}

/// Expands single placeholder tokens into full visual spans.
pub(crate) fn expand_prompt(
    prompt: Vec<u32>,
    image_token: u32,
    raw_spans: Vec<RawSpan>,
    embeddings: Vec<f32>,
    hidden: usize,
) -> Result<(Vec<u32>, VisualPrompt), Error> {
    let mut expanded = Vec::with_capacity(prompt.len() + embeddings.len() / hidden.max(1));
    let mut spans = Vec::with_capacity(raw_spans.len());
    let mut img_i = 0usize;
    for tok in prompt {
        if tok == image_token {
            let Some(&(len, embed_off, grid_h, grid_w, row_stride)) = raw_spans.get(img_i) else {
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
            expanded.resize(expanded.len() + len as usize, image_token);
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
            embeddings,
            hidden,
            spans,
        },
    ))
}

struct Hy4Prepared {
    vit_h: usize,
    vit_w: usize,
    rgb: Vec<u8>,
}

impl Hy4Prepared {
    fn merged(&self) -> usize {
        (self.vit_h / MERGE) * (self.vit_w / MERGE)
    }
}

fn prepare_hy4(
    bytes: &[u8],
    min_pixels: usize,
    max_pixels: usize,
    max_merged: usize,
) -> Result<Hy4Prepared, Error> {
    let im = decode_image(bytes)?;
    let (th, tw) = smart_resize(im.height, im.width, min_pixels, max_pixels)?;
    let rgb = resize_lanczos(&im.pixels, im.width, im.height, tw, th);
    let (vit_h, vit_w) = (th / PATCH, tw / PATCH);
    let merged = (vit_h / MERGE) * (vit_w / MERGE);
    if merged > max_merged {
        return Err(format!("image needs {merged} merged tokens (max {max_merged})").into());
    }
    Ok(Hy4Prepared { vit_h, vit_w, rgb })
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

fn pack_hy4(images: &[Hy4Prepared], grid: usize) -> MakeInputs {
    let total_m: usize = images.iter().map(Hy4Prepared::merged).sum();
    let total_p = total_m * 4;
    let mut patches = vec![0.0f32; total_p * HY4_PATCH_DIM];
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
                    let dst = &mut patches[p_idx * HY4_PATCH_DIM..(p_idx + 1) * HY4_PATCH_DIM];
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

    Box::new(move || {
        vec![
            Tensor::f32(vec![total_m, 4, HY4_PATCH_DIM], patches),
            Tensor::u32(vec![total_m, 4, 4], pos_ids),
            Tensor::f32(vec![total_m, 4, 4], pos_w),
            Tensor::u32(vec![total_m, 4, 2], bounds),
        ]
    })
}

fn encode_hy4(tower: &VisionTower, raw_images: &[Vec<u8>]) -> Result<EncodedBatch, Error> {
    let mut prepped = Vec::with_capacity(raw_images.len());
    for bytes in raw_images {
        prepped.push(prepare_hy4(
            bytes,
            tower.min_pixels,
            tower.max_pixels,
            tower.max_merged,
        )?);
    }
    tower.run_chunks(
        &prepped,
        |p| (p.vit_h / MERGE, p.vit_w / MERGE),
        |slice| pack_hy4(slice, tower.pos_grid),
    )
}

codec!(VisionCodec {
    kind: "hy4",
    model_name: "hy4",
    image_marks: None,
    prepend_visual: false,
    encode: encode_hy4,
});
