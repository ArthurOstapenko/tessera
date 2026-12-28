//! Shared vision tower worker thread for multimodal chat models.

use crate::Error;
use crate::api::EncodedImage;
use crate::worker::spawn_ready;
use std::sync::{Mutex, mpsc};
use tessera_bundle::DecoderVision;
pub(crate) use tessera_engine::codec::MakeInputs;
use tessera_engine::codec::{Params, RawSpan, Room, Tower, VisionCodec};
use tessera_engine::progress::Progress;
use tessera_engine::{Compute, Dtype, Graph, Model, Pins, Recipe, Settings, Tensor, VisualPrompt};
use tessera_engine::{VisualSpan, Weight};

pub(crate) type ModelReply = mpsc::Sender<Result<Vec<f32>, String>>;
pub(crate) type ModelJob<I> = (I, ModelReply);
pub(crate) type ModelJobs<I> = Mutex<mpsc::Sender<ModelJob<I>>>;
pub(crate) type LoadedParts<M> = (Graph, Vec<Weight>, Pins, M);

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
    // Sizing counts the tower: load in the caller's scopes.
    let open = crate::worker::scoped(move || {
        let (graph, weights, pins, meta) = load()?;
        let mut model = open_stage((graph, weights, pins), &settings, true, largest.is_none())?;
        if let Some(make) = largest
            && warms_bounds(&settings)
        {
            model.plan_for(&make()).map_err(|e| e.to_string())?;
        }
        Ok::<_, String>((model, meta))
    });
    let meta = spawn_ready(thread_name, open, move |mut model: Model| {
        while let Ok((packed, reply)) = rx.recv() {
            let _ = reply.send(run_floats(&mut model, &into_tensors(packed)));
        }
    })?;
    Ok((Mutex::new(tx), meta))
}

/// Every output of `model` on `inputs`, end to end.
pub(crate) fn run_floats(model: &mut Model, inputs: &[Tensor]) -> Result<Vec<f32>, String> {
    let out = model.run(inputs).map_err(|e| e.to_string())?;
    let mut all = Vec::new();
    for t in &out {
        all.extend_from_slice(t.floats().map_err(|e| e.to_string())?);
    }
    Ok(all)
}

/// Whether opening warms worst-case bounds up front.
pub(crate) fn warms_bounds(settings: &Settings) -> bool {
    tessera_engine::sizer::counting()
        || tessera_engine::check::active()
        || matches!(settings.memory, tessera_engine::Memory::Bytes(_))
}

/// Opens a tower stage, with `f32` operands when asked.
pub(crate) fn open_stage(
    (graph, weights, pins): (Graph, Vec<Weight>, Pins),
    settings: &Settings,
    f32_operands: bool,
    warm: bool,
) -> Result<Model, String> {
    let mut recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    if f32_operands && recipe.pins.is_native() {
        recipe.dtype.push(Dtype::new(":operand", "f32")?);
        recipe.settle();
    }
    // GPU matmuls may round f32 operands to bf16.
    if f32_operands && settings.gpu().is_some() {
        recipe.compute = Compute::Bf16;
    }
    let progress = Progress::default();
    let open = if warm {
        Model::open_loaded
    } else {
        Model::open_loaded_lazy
    };
    open(graph, &recipe, settings, &weights, &progress).map_err(|e| e.to_string())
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
        let codec = tessera_engine::codec::find(vis.kind)
            .ok_or_else(|| format!("unknown vision kind `{}`", vis.kind))?;
        let max_hw = vis.max_hw;
        let pos_grid = vis.pos_grid;
        let min_pixels = vis.min_pixels;
        let max_pixels = vis.max_pixels;
        let image_token = vis.image_token;
        let max_merged = vis.max_merged;
        let (jobs, (newline, pos_embed)) = spawn_model_worker(
            "tessera-vision",
            settings,
            move || {
                let l = tessera_bundle::load_vision(&vis).map_err(|e| e.to_string())?;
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

    /// Encodes one image within `room` tokens for reuse across turns.
    pub fn encode_image(&self, raw_image: &[u8], room: usize) -> Result<EncodedImage, Error> {
        // The codec refuses images past `room` before the tower.
        let room = Room::new(room);
        let (embeddings, hidden, raw_spans) =
            self.codec.encode(self, &[raw_image.to_vec()], room)?;
        let [(len, embed_off, grid_h, grid_w, row_stride)] = raw_spans.as_slice() else {
            return Err(format!("expected one visual span, got {}", raw_spans.len()).into());
        };
        if *embed_off != 0 {
            return Err("unexpected nonzero visual span offset".into());
        }
        Ok(EncodedImage {
            embeddings,
            hidden,
            len: *len,
            grid_h: *grid_h,
            grid_w: *grid_w,
            row_stride: *row_stride,
            image_token: self.image_token,
            prepend: self.codec.prepend_visual(),
        })
    }

    /// Encodes images within `room` tokens and expands placeholders.
    pub fn encode(
        &self,
        prompt: Vec<u32>,
        raw_images: &[Vec<u8>],
        room: usize,
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let (embeddings, hidden, raw_spans) =
            self.codec.encode(self, raw_images, Room::new(room))?;
        if self.codec.prepend_visual() {
            let (expanded, spans) = prepend_spans(prompt, self.image_token, &raw_spans);
            return Ok((
                expanded,
                VisualPrompt {
                    embeddings,
                    hidden,
                    spans,
                },
            ));
        }
        expand_prompt(prompt, self.image_token, raw_spans, embeddings, hidden)
    }
}

impl Tower for VisionTower {
    fn run(&self, inputs: MakeInputs) -> Result<Vec<f32>, Error> {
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

    fn params(&self) -> &Params {
        &self.params
    }
}

// Keeps the impl live when no codec is registered.
const _: () = {
    let _ = <VisionTower as Tower>::run;
    let _ = <VisionTower as Tower>::params;
};

fn prepend_spans(
    prompt: Vec<u32>,
    image_token: u32,
    raw_spans: &[RawSpan],
) -> (Vec<u32>, Vec<VisualSpan>) {
    let total = raw_spans.first().map_or(0, |s| s.0 as usize);
    let text: Vec<u32> = prompt.into_iter().filter(|&id| id != image_token).collect();
    let mut expanded = Vec::with_capacity(total + text.len());
    expanded.resize(total, image_token);
    expanded.extend_from_slice(&text);
    let spans = raw_spans
        .iter()
        .map(|&(len, embed_off, grid_h, grid_w, row_stride)| VisualSpan {
            pos: 0,
            len,
            embed_off,
            grid_h,
            grid_w,
            row_stride,
        })
        .collect();
    (expanded, spans)
}

fn place_spans(
    prompt: Vec<u32>,
    image_token: u32,
    raw_spans: &[RawSpan],
) -> Result<(Vec<u32>, Vec<VisualSpan>), Error> {
    let extra: usize = raw_spans.iter().map(|s| s.0 as usize).sum();
    let mut expanded = Vec::with_capacity(prompt.len() + extra);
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
    Ok((expanded, spans))
}

/// Expands single placeholders using pre-encoded images without copying floats.
pub fn expand_spans(
    prompt: Vec<u32>,
    images: &[&EncodedImage],
) -> Result<(Vec<u32>, Vec<VisualSpan>), Error> {
    let Some(first) = images.first() else {
        return Ok((prompt, Vec::new()));
    };
    let (image_token, prepend) = (first.image_token, first.prepend);
    let mut raw_spans = Vec::with_capacity(images.len());
    let mut total = 0u32;
    for img in images {
        if img.image_token != image_token || img.prepend != prepend || img.hidden != first.hidden {
            return Err("mismatched encoded image layout".into());
        }
        raw_spans.push((img.len, total, img.grid_h, img.grid_w, img.row_stride));
        total = total
            .checked_add(img.len)
            .ok_or("visual token count overflow")?;
    }
    if prepend {
        let merged = if total > 0 {
            vec![(total, 0, 1, total, total)]
        } else {
            Vec::new()
        };
        return Ok(prepend_spans(prompt, image_token, &merged));
    }
    place_spans(prompt, image_token, &raw_spans)
}

/// Concatenates pre-encoded image embeddings into one `VisualPrompt`.
pub fn build_visual(
    images: &[&EncodedImage],
    spans: Vec<VisualSpan>,
) -> Result<VisualPrompt, Error> {
    let hidden = images.first().map_or(0, |i| i.hidden);
    let total: usize = images.iter().map(|i| i.embeddings.len()).sum();
    let mut embeddings = Vec::with_capacity(total);
    for img in images {
        if img.hidden != hidden {
            return Err("mismatched vision hidden size".into());
        }
        embeddings.extend_from_slice(&img.embeddings);
    }
    Ok(VisualPrompt {
        embeddings,
        hidden,
        spans,
    })
}

/// Expands single placeholder tokens into full visual spans.
pub(crate) fn expand_prompt(
    prompt: Vec<u32>,
    image_token: u32,
    raw_spans: Vec<RawSpan>,
    embeddings: Vec<f32>,
    hidden: usize,
) -> Result<(Vec<u32>, VisualPrompt), Error> {
    let (expanded, spans) = place_spans(prompt, image_token, &raw_spans)?;
    Ok((
        expanded,
        VisualPrompt {
            embeddings,
            hidden,
            spans,
        },
    ))
}
