//! Transformer latents and pictures, through FLUX.2's VAE.

use crate::flow::Lower;
use std::collections::VecDeque;
use std::path::Path;
use tessera_bundle::Overrides;
use tessera_bundle::family::vae::{decoder, encoder};
use tessera_engine::form::BF16_FORM;
use tessera_engine::progress::Progress;
use tessera_engine::vae::{TAPS, TOKEN, down_neighbours};
use tessera_engine::{Graph, Model, PathSeg, Pins, Settings, Tensor, Weight};
use tessera_tasks::Error;
use tessera_tasks::api::Image;

pub(crate) use tessera_engine::vae::neighbours;

pub struct Pictures {
    model: Model,
    /// Transformer tokens `[height, width]`.
    grid: [usize; 2],
    /// Values per transformer token.
    token: usize,
    /// Precomputed 3x3 neighbour index tensors for each level.
    neighbours: Vec<Tensor>,
    /// Final decoded `[height, width]` in pixels.
    out_size: [usize; 2],
    /// Decoder output to RGBA bytes.
    rgba: fn(&[f32]) -> Vec<u8>,
}

#[inline]
fn to_byte(v: f32) -> u8 {
    ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn from_byte(b: u8) -> f32 {
    b as f32 / 127.5 - 1.0
}

/// Converts RGBA bytes into `[-1, 1]` RGB, bleeding edge colors.
pub(crate) fn rgba_to_rgb(rgba: &[u8], [height, width]: [usize; 2]) -> Vec<f32> {
    let pixels = height * width;
    let mut rgb = vec![0.0f32; pixels * 3];
    let mut seen = vec![false; pixels];
    let mut queue = VecDeque::new();
    let mut transparent = 0usize;
    for i in 0..pixels {
        let p = &rgba[i * 4..i * 4 + 4];
        if p[3] > 0 {
            rgb[i * 3] = from_byte(p[0]);
            rgb[i * 3 + 1] = from_byte(p[1]);
            rgb[i * 3 + 2] = from_byte(p[2]);
            seen[i] = true;
            queue.push_back(i);
        } else {
            transparent += 1;
        }
    }
    if transparent == 0 || queue.is_empty() {
        return rgb;
    }
    while let Some(i) = queue.pop_front() {
        let (r, c) = (i / width, i % width);
        let near = [
            (r > 0).then(|| i - width),
            (r + 1 < height).then(|| i + width),
            (c > 0).then(|| i - 1),
            (c + 1 < width).then(|| i + 1),
        ];
        for n in near.into_iter().flatten() {
            if !seen[n] {
                seen[n] = true;
                rgb[n * 3] = rgb[i * 3];
                rgb[n * 3 + 1] = rgb[i * 3 + 1];
                rgb[n * 3 + 2] = rgb[i * 3 + 2];
                queue.push_back(n);
            }
        }
    }
    rgb
}

/// Converts packed `[-1, 1]` RGB floats into opaque RGBA bytes.
pub(crate) fn rgb_to_rgba(px: &[f32]) -> Vec<u8> {
    let pixels = px.len() / 3;
    let mut rgba = vec![0u8; pixels * 4];
    let (dst4, dst_rem) = rgba.as_chunks_mut::<16>();
    let (src4, src_rem) = px.as_chunks::<12>();
    for (d, s) in dst4.iter_mut().zip(src4) {
        *d = [
            to_byte(s[0]),
            to_byte(s[1]),
            to_byte(s[2]),
            255,
            to_byte(s[3]),
            to_byte(s[4]),
            to_byte(s[5]),
            255,
            to_byte(s[6]),
            to_byte(s[7]),
            to_byte(s[8]),
            255,
            to_byte(s[9]),
            to_byte(s[10]),
            to_byte(s[11]),
            255,
        ];
    }
    for (d, s) in dst_rem
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src_rem.as_chunks::<3>().0)
    {
        *d = [to_byte(s[0]), to_byte(s[1]), to_byte(s[2]), 255];
    }
    rgba
}

/// Packs VAE weights to BF16 and opens the model.
pub(crate) fn open_bf16_vae(
    graph: Graph,
    mut weights: Vec<Weight>,
    lower: &Lower,
    settings: &Settings,
    progress: &Progress,
) -> Result<Model, Error> {
    let mut pins = Pins::default();
    for (meta, weight) in graph.weights.iter().zip(&mut weights) {
        if meta.ty.shape.0.len() >= 2
            && let Weight::Floats(tensor) = weight
        {
            let name = PathSeg::dotted(&meta.path);
            let packed = BF16_FORM.pack(tensor.floats()?);
            *weight = Weight::Packed(BF16_FORM, packed);
            pins = pins.pin(&name, BF16_FORM);
        }
    }
    let recipe = lower.stage_bf16(pins);
    let mut model = Model::open(graph, &recipe, settings)?;
    lower.check("vae", &mut model, progress)?;
    model.load(&weights)?;
    Ok(model)
}

impl Pictures {
    /// The VAE in `dir`, sized for `[height, width]` tokens.
    pub fn open(
        dir: &Path,
        settings: &Settings,
        grid: [usize; 2],
        seqs: usize,
        (config, lower): (&Overrides, &Lower),
        progress: &Progress,
    ) -> Result<Self, Error> {
        let d = decoder(dir, grid.map(|g| g as u64), seqs as u64, config)?;
        let model = open_bf16_vae(d.graph, d.weights, lower, settings, progress)?;
        Self::new(model, grid, TOKEN as usize, &d.sides, rgb_to_rgba)
    }

    /// A decoder with one neighbour list per side in `sides`.
    pub(crate) fn new(
        model: Model,
        grid: [usize; 2],
        token: usize,
        sides: &[[u64; 2]],
        rgba: fn(&[f32]) -> Vec<u8>,
    ) -> Result<Self, Error> {
        let sides: Vec<[usize; 2]> = sides.iter().map(|s| s.map(|v| v as usize)).collect();
        let neighbours = sides
            .iter()
            .map(|&s| Tensor::u32(vec![s[0] * s[1], TAPS as usize], neighbours(s)))
            .collect();
        let out_size = *sides.last().ok_or("a decoder with no levels")?;
        Ok(Self {
            model,
            grid,
            token,
            neighbours,
            out_size,
            rgba,
        })
    }

    /// One picture per block of `height * width` tokens.
    pub fn decode(&mut self, tokens: &[f32]) -> Result<Vec<Image>, Error> {
        let rows = self.grid[0] * self.grid[1];
        let n = tokens.len() / (rows * self.token);
        if n == 0 {
            return Err("no tokens to decode".into());
        }
        let mut inputs = Vec::with_capacity(1 + self.neighbours.len());
        inputs.push(Tensor::f32(vec![n, rows, self.token], tokens.to_vec()));
        inputs.extend(self.neighbours.iter().cloned());
        let out = self.model.run(&inputs)?;
        let px = out[0].floats()?;
        let [height, width] = self.out_size;
        let picture = |px: &[f32]| Image {
            width,
            height,
            rgba: (self.rgba)(px),
        };
        Ok(px.chunks(px.len() / n).map(picture).collect())
    }
}

/// Snaps `[height, width]` pixels to a token grid within `max_tokens`.
pub(crate) fn fit_grid([h, w]: [usize; 2], patch: usize, max_tokens: usize) -> [usize; 2] {
    let mut gh = (h + patch / 2).div_ceil(patch).max(1);
    let mut gw = (w + patch / 2).div_ceil(patch).max(1);
    if gh * gw > max_tokens && max_tokens > 0 {
        let scale = (max_tokens as f64 / (gh * gw) as f64).sqrt();
        gh = ((gh as f64 * scale).floor() as usize).max(1);
        gw = ((gw as f64 * scale).floor() as usize).max(1);
        while gh * gw > max_tokens {
            if gh >= gw && gh > 1 {
                gh -= 1;
            } else if gw > 1 {
                gw -= 1;
            } else {
                break;
            }
        }
    }
    [gh, gw]
}

pub struct Encoder {
    model: Model,
    /// Transformer tokens `[height, width]`.
    grid: [usize; 2],
    /// Precomputed 3x3 and stride-2 neighbour tables.
    neighbours: Vec<Tensor>,
    /// Expected input `[height, width]` in pixels.
    in_size: [usize; 2],
}

impl Encoder {
    /// The VAE encoder in `dir`, sized for `[height, width]` tokens.
    pub fn open(
        dir: &Path,
        settings: &Settings,
        grid: [usize; 2],
        seqs: usize,
        (config, lower): (&Overrides, &Lower),
        progress: &Progress,
    ) -> Result<Self, Error> {
        let e = encoder(dir, grid.map(|g| g as u64), seqs as u64, config)?;
        let model = open_bf16_vae(e.graph, e.weights, lower, settings, progress)?;
        let sides: Vec<[usize; 2]> = e.sides.iter().map(|s| s.map(|v| v as usize)).collect();
        let mut tables: Vec<Tensor> = sides
            .iter()
            .map(|&s| Tensor::u32(vec![s[0] * s[1], TAPS as usize], neighbours(s)))
            .collect();
        for &s in sides[1..].iter().rev() {
            let out = (s[0] / 2) * (s[1] / 2);
            tables.push(Tensor::u32(vec![out, TAPS as usize], down_neighbours(s)));
        }
        let in_size = *sides.last().ok_or("an encoder with no levels")?;
        Ok(Self {
            model,
            grid,
            neighbours: tables,
            in_size,
        })
    }

    /// Encodes `images` of `in_size` into `[height * width * TOKEN]` latents.
    pub fn encode(&mut self, images: &[&Image]) -> Result<Vec<Vec<f32>>, Error> {
        let n = images.len();
        if n == 0 {
            return Err("no images to encode".into());
        }
        let [height, width] = self.in_size;
        let pixels = height * width;
        let mut rgb = Vec::with_capacity(n * pixels * 3);
        for img in images {
            if [img.height, img.width] != self.in_size {
                return Err(format!(
                    "expected {}x{} image, got {}x{}",
                    width, height, img.width, img.height
                )
                .into());
            }
            if img.rgba.len() != pixels * 4 {
                return Err(
                    format!("expected {} RGBA bytes, got {}", pixels * 4, img.rgba.len()).into(),
                );
            }
            rgb.extend(rgba_to_rgb(&img.rgba, self.in_size));
        }
        let mut inputs = Vec::with_capacity(1 + self.neighbours.len());
        inputs.push(Tensor::f32(vec![n, pixels, 3], rgb));
        inputs.extend(self.neighbours.iter().cloned());
        let out = self.model.run(&inputs)?;
        let latents = out[0].floats()?;
        let per = self.grid[0] * self.grid[1] * TOKEN as usize;
        Ok(latents.chunks(per).map(|c| c.to_vec()).collect())
    }
}
