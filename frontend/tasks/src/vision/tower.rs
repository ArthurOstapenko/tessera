//! Shared vision tower worker thread for multimodal chat models.

use crate::Error;
use crate::worker::Stopped;
use std::sync::{Mutex, mpsc};
use tessera_bundle::{DecoderVision, LoadedVision};
pub(crate) use tessera_engine::codec::MakeInputs;
use tessera_engine::codec::{Params, RawSpan, Tower, VisionCodec};
use tessera_engine::progress::Progress;
use tessera_engine::{Dtype, Model, Recipe, Settings, Tensor, VisualPrompt, VisualSpan};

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
    codec: &'static dyn VisionCodec,
    jobs: ModelJobs<MakeInputs>,
    params: Params,
    image_token: u32,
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
        let codec = tessera_engine::codec::find(vis.kind)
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
            params: Params {
                pos_embed,
                newline,
                max_hw,
                pos_grid,
                min_pixels,
                max_pixels,
                max_merged,
            },
            image_token,
        })
    }

    /// Model identifier advertised on `/v1/models`.
    pub fn model_name(&self) -> &'static str {
        self.codec.model_name()
    }

    /// Fallback `(image_mark, wrapped_mark)` when a template drops images.
    pub fn image_marks(&self) -> Option<(&'static str, &'static str)> {
        self.codec.image_marks()
    }

    /// Encodes images and expands placeholder tokens.
    pub fn encode(
        &self,
        prompt: Vec<u32>,
        raw_images: &[Vec<u8>],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let (all_embeds, hidden, raw_spans) = self.codec.encode(self, raw_images)?;
        if self.codec.prepend_visual() {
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
}

impl Tower for VisionTower {
    fn run(&self, inputs: MakeInputs) -> Result<Vec<f32>, Error> {
        vision_reply(&self.jobs, inputs)
    }

    fn params(&self) -> &Params {
        &self.params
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
