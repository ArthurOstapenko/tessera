//! Conditioning, batched AdaLN, and denoising step helpers for Ideogram 4.6.

use crate::ideogram::schedule::{image_position_ids, reference_position_ids};
use crate::snapback::GrayMask;
use tessera_engine::ideogram46::{IN_CHANNELS, MAX_ADALN_STEPS, REF_CHANNELS, sinusoidal};
use tessera_engine::{Bf16, Input, Model, Resident, Tensor};
use tessera_tasks::Error;
use tessera_tasks::api::{Image, InvalidRequest};
use tessera_tasks::vision::RgbImage;

const COND_BUCKET: usize = 64;

/// Projects text and reference embeddings into padded conditioning tokens.
pub(super) fn project_cond(
    cond_m: &mut Model,
    llm_features: &[f32],
    num_text: usize,
    ref_latents: &[f32],
    num_ref: usize,
    hidden: usize,
) -> Result<(usize, usize, Tensor, Tensor), Error> {
    let llm_dim = llm_features.len() / num_text.max(1);
    let ref_rows = num_ref.max(1);
    let ref_buf = if num_ref > 0 {
        ref_latents.to_vec()
    } else {
        vec![0.0f32; REF_CHANNELS as usize]
    };
    let inputs = vec![
        Tensor::f32(vec![num_text, llm_dim], llm_features.to_vec()),
        Tensor::f32(vec![ref_rows, REF_CHANNELS as usize], ref_buf),
        Tensor::u32(vec![2], vec![0, 1]),
    ];
    let outs = cond_m.run(&inputs)?;
    let text_h = outs[0].floats()?;
    let ref_h = outs[1].floats()?;
    let img_ind = Tensor::f32(vec![hidden], outs[2].floats()?.to_vec());

    let raw_cond = num_text + num_ref;
    let bucket = raw_cond.div_ceil(COND_BUCKET) * COND_BUCKET;
    let pad_len = bucket - raw_cond;
    let mut cond_buf = vec![0.0f32; bucket * hidden];
    cond_buf[pad_len * hidden..(pad_len + num_text) * hidden].copy_from_slice(text_h);
    if num_ref > 0 {
        let start = (pad_len + num_text) * hidden;
        cond_buf[start..start + num_ref * hidden].copy_from_slice(&ref_h[..num_ref * hidden]);
    }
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
) -> Result<Vec<Tensor>, Error> {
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
        let mut bufs: Vec<Vec<f32>> = (0..n).map(|_| vec![0.0f32; all_mod]).collect();
        for (l, layer_out) in res[..layers].iter().enumerate() {
            let vals = layer_out.floats()?;
            let dst_base = l * 4 * hidden;
            for (s, buf) in bufs.iter_mut().enumerate() {
                let src = &vals[s * 4 * hidden..(s + 1) * 4 * hidden];
                buf[dst_base..dst_base + hidden].copy_from_slice(&src[..hidden]);
                for (d, &v) in buf[dst_base + hidden..dst_base + 2 * hidden]
                    .iter_mut()
                    .zip(&src[hidden..2 * hidden])
                {
                    *d = v.tanh();
                }
                buf[dst_base + 2 * hidden..dst_base + 3 * hidden]
                    .copy_from_slice(&src[2 * hidden..3 * hidden]);
                for (d, &v) in buf[dst_base + 3 * hidden..dst_base + 4 * hidden]
                    .iter_mut()
                    .zip(&src[3 * hidden..4 * hidden])
                {
                    *d = v.tanh();
                }
            }
        }
        let f_base = layers * 4 * hidden;
        for (s, mut buf) in bufs.into_iter().enumerate() {
            buf[f_base..f_base + hidden].copy_from_slice(&final_mod[s * hidden..(s + 1) * hidden]);
            out.push(Tensor::f32(vec![all_mod], buf));
        }
    }
    Ok(out)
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
    cond_h: Resident,
    img_ind: Resident,
    positions: Resident,
    bounds: Resident,
}

impl StepConds {
    pub(super) fn new(cond_h: Tensor, img_ind: Tensor, meta: (Tensor, Tensor)) -> Self {
        Self {
            cond_h: Resident::new(cond_h),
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
    z: &[f32],
    img_rows: usize,
    mod_all: &Tensor,
) -> Result<Vec<f32>, Error> {
    let z_t = Tensor::f32(vec![img_rows, IN_CHANNELS as usize], z.to_vec());
    let inputs = [
        Input::Resident(&conds.cond_h),
        Input::Host(&z_t),
        Input::Resident(&conds.img_ind),
        Input::Host(mod_all),
        Input::Resident(&conds.positions),
        Input::Resident(&conds.bounds),
    ];
    Ok(step_m.run_inputs(&inputs)?[0].floats()?.to_vec())
}

/// Decodes a mask: transparent or bright pixels mark changes.
pub(super) fn decode_gray_mask(bytes: &[u8]) -> Result<GrayMask, Error> {
    use image::DynamicImage as Img;
    let img = image::load_from_memory(bytes)
        .map_err(|e| InvalidRequest(format!("failed to decode mask image: {e}")))?;
    let (width, height) = (img.width() as usize, img.height() as usize);
    let transparent = img.color().has_alpha() && img.to_rgba8().pixels().any(|p| p.0[3] < 255);
    // Pillow `convert("L")` for each layout, else inverted alpha.
    let luma = match img {
        alpha if transparent => alpha.into_rgba8().pixels().map(|p| 255 - p.0[3]).collect(),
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
    })
}

/// Pillow `rgb2l`: ITU-R 601 luma in 16.16 fixed point.
fn pillow_luma(px: [u8; 3]) -> u8 {
    let [r, g, b] = px.map(u32::from);
    ((r * 19_595 + g * 38_470 + b * 7_471 + 0x8000) >> 16) as u8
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
