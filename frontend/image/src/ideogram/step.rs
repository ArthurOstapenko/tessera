//! Conditioning, batched AdaLN, and denoising step helpers for Ideogram 4.6.

use crate::ideogram::Rounding;
use crate::ideogram::schedule::{MAX_TEXT_TOKENS, image_position_ids, reference_position_ids};
use crate::snapback::GrayMask;
use std::sync::Arc;
use tessera_engine::codec::RgbImage;
use tessera_engine::ideogram46::{MAX_ADALN_STEPS, REF_CHANNELS, sinusoidal};
use tessera_engine::{Bf16, Handoff, Input, Knobs, Model, Resident, Tensor};
use tessera_tasks::Error;
use tessera_tasks::api::{Image, Refused};

pub(super) const COND_BUCKET: usize = 64;
/// Text encoder rows past this round up to its multiples.
const TEXT_ROW_STEP: usize = 256;

/// Text encoder rows for `n` tokens: few plans, little padding.
pub(super) fn text_rows(n: usize) -> usize {
    let rows = match n <= TEXT_ROW_STEP {
        true => n.next_power_of_two().max(64),
        false => n.next_multiple_of(TEXT_ROW_STEP),
    };
    rows.min(MAX_TEXT_TOKENS)
}

/// Text encoder inputs: ids, positions and bounds, padded.
pub(super) fn text_inputs(ids: &[u32]) -> [Tensor; 3] {
    let (n, b) = (ids.len(), text_rows(ids.len()));
    let mut pad_ids = vec![0u32; b];
    pad_ids[..n].copy_from_slice(ids);
    let mut positions = vec![0u32; b * 3];
    let mut bounds = vec![0u32; b * 2];
    for i in 0..n {
        let p = i as u32;
        positions[i * 3..i * 3 + 3].copy_from_slice(&[p, p, p]);
        bounds[i * 2..i * 2 + 2].copy_from_slice(&[0, n as u32]);
    }
    for i in n..b {
        bounds[i * 2..i * 2 + 2].copy_from_slice(&[n as u32, b as u32]);
    }
    [
        Tensor::u32(vec![b], pad_ids),
        Tensor::u32(vec![b, 3], positions),
        Tensor::u32(vec![b, 2], bounds),
    ]
}

/// Padded conditioning rows, their bucket and pad, and the indicator.
pub(super) type Projected = (usize, usize, Tensor, Tensor);

fn reference_tensor(ref_latents: Vec<f32>, num_ref: usize) -> Tensor {
    match num_ref {
        0 => Tensor::f32(
            vec![1, REF_CHANNELS as usize],
            vec![0.0; REF_CHANNELS as usize],
        ),
        n => Tensor::f32(vec![n, REF_CHANNELS as usize], ref_latents),
    }
}

/// Projects text rows and the references into padded rows.
pub(super) fn project_cond(
    cond_m: &mut Model,
    text: Input<'_>,
    (ref_latents, num_ref): (Vec<f32>, usize),
    hidden: usize,
) -> Result<Projected, Error> {
    let ref_buf = reference_tensor(ref_latents, num_ref);
    let ids = Tensor::u32(vec![2], vec![0, 1]);
    let outs = cond_m.run_inputs(&[text, Input::Host(&ref_buf), Input::Host(&ids)])?;
    let text_h = outs[0].floats()?;
    let ref_h = outs[1].floats()?;
    let img_ind = Tensor::f32(vec![hidden], outs[2].floats()?.to_vec());

    let num_text = outs[0].shape[0];
    let raw_cond = num_text + num_ref;
    let bucket = raw_cond.div_ceil(COND_BUCKET) * COND_BUCKET;
    let pad_len = bucket - raw_cond;
    let mut cond_buf = Vec::with_capacity(bucket * hidden);
    cond_buf.resize(pad_len * hidden, 0.0f32);
    cond_buf.extend_from_slice(text_h);
    cond_buf.extend_from_slice(&ref_h[..num_ref * hidden]);
    Ok((
        bucket,
        pad_len,
        Tensor::f32(vec![bucket, hidden], cond_buf),
        img_ind,
    ))
}

/// Computes batched AdaLN modulations with `tanh` gates for `ts`.
pub(super) fn compute_adaln_mods(
    adaln_m: &mut Model,
    ts: &[f32],
    hidden: usize,
    layers: usize,
    knobs: &Knobs,
) -> Result<Vec<Tensor>, Error> {
    let knob = Rounding::of(knobs);
    let round = [knob.bf16_gates() == 1, knob.bf16_scales() == 1];
    let chunk_max = MAX_ADALN_STEPS as usize;
    let all_mod = (layers * 4 + 1) * hidden;
    let mut out = Vec::with_capacity(ts.len());
    for chunk in ts.chunks(chunk_max) {
        let n = chunk.len();
        let mut t_sin = Vec::with_capacity(n * hidden);
        for &t in chunk {
            // The reference casts `t` to the bf16 weight dtype first.
            t_sin.extend_from_slice(&sinusoidal(f32::from(Bf16::from(t)), hidden));
        }
        let res = adaln_m.run(&[Tensor::f32(vec![n, hidden], t_sin)])?;
        let final_mod = res[layers].floats()?;
        let vals = (res[..layers].iter().map(Tensor::floats)).collect::<Result<Vec<_>, _>>()?;
        let mut bufs: Vec<Vec<f32>> = (0..n).map(|_| vec![0.0f32; all_mod]).collect();
        // One thread per step. Values match the serial loop.
        std::thread::scope(|scope| {
            for (s, buf) in bufs.iter_mut().enumerate() {
                let vals = &vals;
                scope.spawn(move || repack_step(buf, vals, s, hidden, round));
            }
        });
        let f_base = layers * 4 * hidden;
        for (s, mut buf) in bufs.into_iter().enumerate() {
            let last = &final_mod[s * hidden..(s + 1) * hidden];
            for (d, &v) in buf[f_base..].iter_mut().zip(last) {
                *d = scale(v, round[1]);
            }
            out.push(Tensor::f32(vec![all_mod], buf));
        }
    }
    Ok(out)
}

/// Schedules whose modulations stay cached.
const MOD_SCHEDULES: usize = 4;

/// Cached chunks coexist with readback and repacked rows.
pub(super) fn modulation_rows(steps: usize) -> u64 {
    let steps = steps as u64;
    let chunk = MAX_ADALN_STEPS;
    let kept = |n: u64| n.min(MOD_SCHEDULES as u64) * chunk;
    let full = steps / chunk;
    let tail_peak = kept(full) + 2 * (steps % chunk);
    if full == 0 {
        return tail_peak;
    }
    tail_peak.max(kept(full - 1) + 2 * chunk)
}

/// AdaLN modulations by the timesteps they hold, newest last.
#[derive(Default)]
pub(super) struct Mods {
    items: Vec<(Vec<u32>, Arc<[Resident]>)>,
}

impl Mods {
    /// Each step's modulations for timesteps `ts`, computed on a miss.
    pub(super) fn get(
        &mut self,
        adaln_m: &mut Model,
        ts: &[f32],
        hidden: usize,
        layers: usize,
        knobs: &Knobs,
    ) -> Result<Arc<[Resident]>, Error> {
        let key: Vec<u32> = ts.iter().map(|t| t.to_bits()).collect();
        match self.items.iter().position(|(k, _)| *k == key) {
            Some(at) => {
                let hit = self.items.remove(at);
                self.items.push(hit);
            }
            None => {
                let all = compute_adaln_mods(adaln_m, ts, hidden, layers, knobs)?;
                if self.items.len() == MOD_SCHEDULES {
                    self.items.remove(0);
                }
                self.items
                    .push((key, all.into_iter().map(Resident::new).collect()));
            }
        }
        Ok(self.items.last().expect("the entry in use").1.clone())
    }
}

fn bf16(v: f32) -> f32 {
    f32::from(Bf16::from(v))
}

/// The `s` of `x * s + x`, or `bf16(1 + s) - 1`.
pub(super) fn scale(s: f32, round: bool) -> f32 {
    if round { bf16(1.0 + bf16(s)) - 1.0 } else { s }
}

/// `tanh` of a gate, BF16 in and out when rounding.
pub(super) fn gate(g: f32, round: bool) -> f32 {
    if round {
        bf16(bf16(g).tanh())
    } else {
        g.tanh()
    }
}

/// Step `s` of every layer's modulations, with `tanh` gates.
fn repack_step(buf: &mut [f32], vals: &[&[f32]], s: usize, hidden: usize, round: [bool; 2]) {
    for (l, vals) in vals.iter().enumerate() {
        let src = &vals[s * 4 * hidden..(s + 1) * 4 * hidden];
        let dst = &mut buf[l * 4 * hidden..(l + 1) * 4 * hidden];
        for (i, (d, &v)) in dst.iter_mut().zip(src).enumerate() {
            // Gates are the second and fourth quarters.
            *d = match (i / hidden) % 2 {
                1 => gate(v, round[0]),
                _ => scale(v, round[1]),
            };
        }
    }
}

/// Packs 3D MRoPE positions and packed-attention bounds for one step.
pub(super) fn pack_step_meta(
    pad_len: usize,
    num_text: usize,
    ref_grids: &[(usize, usize)],
    cond_bucket: usize,
    grid_h: usize,
    grid_w: usize,
) -> (Tensor, Tensor) {
    let img_rows = grid_h * grid_w;
    let total = cond_bucket + img_rows;
    let mut pos = vec![0u32; total * 3];
    let mut bounds = vec![0u32; total * 2];

    for i in 0..pad_len {
        bounds[i * 2] = 0;
        bounds[i * 2 + 1] = pad_len as u32;
    }
    let real_start = pad_len as u32;
    let real_end = total as u32;
    for i in pad_len..total {
        bounds[i * 2] = real_start;
        bounds[i * 2 + 1] = real_end;
    }
    for i in 0..num_text {
        let row = pad_len + i;
        let p = i as u32;
        pos[row * 3] = p;
        pos[row * 3 + 1] = p;
        pos[row * 3 + 2] = p;
    }
    if !ref_grids.is_empty() {
        let ref_pos = reference_position_ids(ref_grids, num_text as u32);
        let base = pad_len + num_text;
        for (i, p) in ref_pos.iter().enumerate() {
            pos[(base + i) * 3..(base + i + 1) * 3].copy_from_slice(p);
        }
    }
    let img_pos = image_position_ids(grid_h, grid_w);
    for (i, p) in img_pos.iter().enumerate() {
        let row = cond_bucket + i;
        pos[row * 3..(row + 1) * 3].copy_from_slice(p);
    }
    (
        Tensor::u32(vec![total, 3], pos),
        Tensor::u32(vec![total, 2], bounds),
    )
}

/// One prompt's step inputs, resident for a whole request.
pub(super) struct StepConds {
    cond_h: Features,
    img_ind: Resident,
    positions: Resident,
    bounds: Resident,
}

enum Features {
    Host(Resident),
    Projected {
        text: usize,
        refs: usize,
        pad: usize,
    },
}

impl StepConds {
    /// Keep reference projections in the conditioning model.
    pub(super) fn project(
        model: &mut Model,
        text: (&Handoff<'_>, usize),
        refs: (Vec<f32>, usize),
        hidden: usize,
        grids: &[(usize, usize)],
        grid: (usize, usize),
    ) -> Result<Self, Error> {
        let (features, text) = text;
        let (values, refs) = refs;
        let buf = reference_tensor(values, refs);
        let ids = Tensor::u32(vec![2], vec![0, 1]);
        model.launch(&[
            Input::Handoff(features),
            Input::Host(&buf),
            Input::Host(&ids),
        ])?;
        let indicator = model.handoff(2, hidden)?.to_host()?;
        let bucket = (text + refs).next_multiple_of(COND_BUCKET);
        let pad = bucket - text - refs;
        let (positions, bounds) = pack_step_meta(pad, text, grids, bucket, grid.0, grid.1);
        Ok(Self {
            cond_h: Features::Projected { text, refs, pad },
            img_ind: Resident::new(indicator),
            positions: Resident::new(positions),
            bounds: Resident::new(bounds),
        })
    }

    pub(super) fn held<'a>(&self, model: Option<&'a Model>) -> Result<Option<Handoff<'a>>, Error> {
        match self.cond_h {
            Features::Host(_) => Ok(None),
            Features::Projected { text, refs, pad } => {
                let m = model.ok_or("no reference projection")?;
                Ok(Some(m.handoff(0, text)?.stack(m.handoff(1, refs)?, pad)?))
            }
        }
    }

    pub(super) fn new(cond_h: Tensor, img_ind: Tensor, meta: (Tensor, Tensor)) -> Self {
        Self {
            cond_h: Features::Host(Resident::new(cond_h)),
            img_ind: Resident::new(img_ind),
            positions: Resident::new(meta.0),
            bounds: Resident::new(meta.1),
        }
    }
}

/// Runs one Euler denoising step with precomputed AdaLN modulations.
pub(super) fn run_step(
    step_m: &mut Model,
    conds: &StepConds,
    z: &Tensor,
    mod_all: Input<'_>,
    held: Option<&Handoff<'_>>,
    round: bool,
) -> Result<Tensor, Error> {
    let inputs = step_inputs(conds, Input::Host(z), mod_all, held)?;
    let mut velocity = step_m.run_inputs(&inputs)?.swap_remove(0);
    if round {
        let mut view = velocity.view_mut();
        view.as_f32_mut()?.iter_mut().for_each(|v| *v = bf16(*v));
    }
    Ok(velocity)
}

pub(super) fn step_inputs<'a>(
    conds: &'a StepConds,
    z: Input<'a>,
    mod_all: Input<'a>,
    held: Option<&'a Handoff<'a>>,
) -> Result<[Input<'a>; 6], Error> {
    let features = match &conds.cond_h {
        Features::Host(r) => Input::Resident(r),
        Features::Projected { .. } => Input::Handoff(held.ok_or("no conditioning handoff")?),
    };
    Ok([
        features,
        z,
        Input::Resident(&conds.img_ind),
        mod_all,
        Input::Resident(&conds.positions),
        Input::Resident(&conds.bounds),
    ])
}

/// 255 where `alpha` is 0, if any pixel is translucent.
fn transparent(alpha: impl Iterator<Item = u16>, opaque: u16) -> Option<Vec<u8>> {
    let mut seen = false;
    let marks = alpha.map(|a| {
        seen |= a < opaque;
        if a == 0 { 255 } else { 0 }
    });
    let marks = marks.collect();
    seen.then_some(marks)
}

/// Decodes a mask: transparent, else bright, pixels mark changes.
pub(super) fn decode_gray_mask(
    bytes: &[u8],
    mode: tessera_tasks::api::MaskMode,
) -> Result<GrayMask, Error> {
    use image::DynamicImage as Img;
    use tessera_tasks::api::MaskMode;
    let img = tessera_engine::codec::load_image(bytes)
        .map_err(|e| Refused(format!("mask image: {e}"), "mask"))?;
    let (width, height) = (img.width() as usize, img.height() as usize);
    if mode == MaskMode::Strict {
        if !img.color().has_alpha() {
            let why = "strict mask needs an alpha channel";
            return Err(Refused(why.into(), "mask").into());
        }
        let luma = img.into_rgba8().pixels().map(|p| 255 - p[3]).collect();
        return Ok(GrayMask {
            width,
            height,
            luma,
            alpha: true,
        });
    }
    // OpenAI edits: alpha 0 marks the area to edit.
    let clear = match &img {
        _ if mode == MaskMode::Luma => None,
        Img::ImageLumaA8(g) => transparent(g.pixels().map(|p| u16::from(p.0[1])), 255),
        Img::ImageRgba8(g) => transparent(g.pixels().map(|p| u16::from(p.0[3])), 255),
        Img::ImageLumaA16(g) => transparent(g.pixels().map(|p| p.0[1]), u16::MAX),
        Img::ImageRgba16(g) => transparent(g.pixels().map(|p| p.0[3]), u16::MAX),
        _ => None,
    };
    if let Some(luma) = clear {
        return Ok(GrayMask {
            width,
            height,
            luma,
            alpha: true,
        });
    }
    // Pillow `convert("L")` for each layout, as `snapback.py` reads masks.
    let luma = match img {
        Img::ImageLuma8(g) => g.into_raw(),
        Img::ImageLumaA8(g) => g.pixels().map(|p| p.0[0]).collect(),
        Img::ImageLuma16(g) => g.pixels().map(|p| p.0[0].min(255) as u8).collect(),
        Img::ImageLumaA16(g) => g.pixels().map(|p| (p.0[0] >> 8) as u8).collect(),
        wide @ (Img::ImageRgb16(_) | Img::ImageRgba16(_)) => (wide.into_rgb16().pixels())
            .map(|p| pillow_luma(p.0.map(|v| (v >> 8) as u8)))
            .collect(),
        other => other
            .into_rgb8()
            .pixels()
            .map(|p| pillow_luma(p.0))
            .collect(),
    };
    Ok(GrayMask {
        width,
        height,
        luma,
        alpha: false,
    })
}

/// Pillow `rgb2l`: ITU-R 601 luma in 16.16 fixed point.
fn pillow_luma(px: [u8; 3]) -> u8 {
    let [r, g, b] = px.map(u32::from);
    ((r * 19_595 + g * 38_470 + b * 7_471 + 0x8000) >> 16) as u8
}

/// Keeps the original alpha plane for strict compositing.
pub(super) fn decode_source(bytes: &[u8], alpha: &mut Option<Vec<u8>>) -> Result<RgbImage, Error> {
    let image = tessera_engine::codec::load_image(bytes)?;
    if image.color().has_alpha() {
        *alpha = Some(image.to_rgba8().pixels().map(|p| p[3]).collect());
    }
    let rgb = image.into_rgb8();
    Ok(RgbImage {
        width: rgb.width() as usize,
        height: rgb.height() as usize,
        pixels: rgb.into_raw(),
    })
}

/// Converts an RGB image into an opaque RGBA output [`Image`].
pub(super) fn rgb_image_to_rgba(im: &RgbImage) -> Image {
    let mut rgba = Vec::with_capacity(im.width * im.height * 4);
    for px in im.pixels.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    Image {
        width: im.width,
        height: im.height,
        rgba,
    }
}
