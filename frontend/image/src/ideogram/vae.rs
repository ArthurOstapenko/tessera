//! Cached rectangular BF16 VAE encoder and decoder wrappers.

use crate::ideogram::latent_norm::{LATENT_SCALE, LATENT_SHIFT, pack_ref_latents};
use std::path::Path;
use tessera_bundle::Overrides;
use tessera_bundle::family::vae;
use tessera_engine::form::BF16_FORM;
use tessera_engine::vae::{PatchOrder, TAPS, TOKEN, downsample_ids, neighbours_rect, upsample_ids};
use tessera_engine::{Compute, Graph, Model, PathSeg, Pins, Recipe, Settings, Tensor, Weight};
use tessera_tasks::Error;
use tessera_tasks::vision::RgbImage;

pub(super) struct VaeDecoder {
    model: Model,
    grid: [usize; 2],
    neighbours: Vec<Tensor>,
    out_hw: [usize; 2],
}

impl VaeDecoder {
    pub(super) fn open(
        dir: &Path,
        grid: [usize; 2],
        settings: &Settings,
        overrides: &Overrides,
    ) -> Result<Self, Error> {
        let d = vae::rect_decoder(
            dir,
            [grid[0] as u64, grid[1] as u64],
            1,
            PatchOrder::SpatialFirst,
            Some((&LATENT_SHIFT, &LATENT_SCALE)),
            overrides,
        )?;
        let (recipe, weights) = pack_vae_bf16(&d.graph, d.weights)?;
        let mut model = Model::open(d.graph, &recipe, settings)?;
        model.load(&weights)?;
        let mut neighbours = Vec::with_capacity(d.sizes.len() * 2 - 1);
        for &[h, w] in &d.sizes {
            let (h, w) = (h as usize, w as usize);
            neighbours.push(Tensor::u32(
                vec![h * w, TAPS as usize],
                neighbours_rect([h, w]),
            ));
        }
        for &[h, w] in &d.sizes[..d.sizes.len() - 1] {
            let (h, w) = (h as usize, w as usize);
            neighbours.push(Tensor::u32(
                vec![(2 * h) * (2 * w), TAPS as usize],
                upsample_ids([h, w]),
            ));
        }
        let &[oh, ow] = d.sizes.last().ok_or("VAE decoder has no levels")?;
        Ok(Self {
            model,
            grid,
            neighbours,
            out_hw: [oh as usize, ow as usize],
        })
    }

    pub(super) fn decode(&mut self, tokens: &[f32]) -> Result<RgbImage, Error> {
        let rows = self.grid[0] * self.grid[1];
        let lat = Tensor::f32(vec![1, rows, TOKEN as usize], tokens.to_vec());
        let mut refs = Vec::with_capacity(1 + self.neighbours.len());
        refs.push(&lat);
        refs.extend(self.neighbours.iter());
        let rgb_f = self.model.run_refs(&refs)?[0].floats()?.to_vec();
        let [h, w] = self.out_hw;
        let pixels: Vec<u8> = rgb_f
            .iter()
            .map(|&v| ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8)
            .collect();
        Ok(RgbImage {
            width: w,
            height: h,
            pixels,
        })
    }
}

pub(super) struct VaeEncoder {
    model: Model,
    in_hw: [usize; 2],
    lat_hw: [usize; 2],
    ids: Vec<Tensor>,
}

impl VaeEncoder {
    pub(super) fn open(
        dir: &Path,
        lat_hw: [usize; 2],
        settings: &Settings,
        overrides: &Overrides,
    ) -> Result<Self, Error> {
        let e = vae::encoder(dir, [lat_hw[0] as u64, lat_hw[1] as u64], 1, overrides)?;
        let (recipe, weights) = pack_vae_bf16(&e.graph, e.weights)?;
        let mut model = Model::open(e.graph, &recipe, settings)?;
        model.load(&weights)?;
        let mut ids = Vec::with_capacity(e.sizes.len() * 2 - 1);
        for &[h, w] in &e.sizes {
            let (h, w) = (h as usize, w as usize);
            ids.push(Tensor::u32(
                vec![h * w, TAPS as usize],
                neighbours_rect([h, w]),
            ));
        }
        for &[h, w] in &e.sizes[..e.sizes.len() - 1] {
            let (h, w) = (h as usize, w as usize);
            let ds = downsample_ids([h, w]);
            ids.push(Tensor::u32(vec![(h / 2) * (w / 2), TAPS as usize], ds));
        }
        let &[ih, iw] = e.sizes.first().ok_or("VAE encoder has no levels")?;
        Ok(Self {
            model,
            in_hw: [ih as usize, iw as usize],
            lat_hw,
            ids,
        })
    }

    pub(super) fn encode(&mut self, img: &RgbImage) -> Result<(Vec<f32>, usize, usize), Error> {
        let [ih, iw] = self.in_hw;
        assert_eq!((img.height, img.width), (ih, iw));
        let floats: Vec<f32> = img
            .pixels
            .iter()
            .map(|&u| (u as f32) / 127.5 - 1.0)
            .collect();
        let img_t = Tensor::f32(vec![1, ih * iw, 3], floats);
        let mut refs = Vec::with_capacity(1 + self.ids.len());
        refs.push(&img_t);
        refs.extend(self.ids.iter());
        let mean = self.model.run_refs(&refs)?[0].floats()?.to_vec();
        Ok(pack_ref_latents(&mean, self.lat_hw[0], self.lat_hw[1]))
    }
}

fn pack_vae_bf16(graph: &Graph, weights: Vec<Weight>) -> Result<(Recipe, Vec<Weight>), Error> {
    let mut pins = Pins::default().activations(BF16_FORM);
    let mut out = Vec::with_capacity(weights.len());
    for (meta, w) in graph.weights.iter().zip(weights) {
        if meta.ty.shape.0.len() >= 2
            && let Weight::Floats(tensor) = &w
        {
            let name = PathSeg::dotted(&meta.path);
            let packed = BF16_FORM.pack(tensor.floats()?);
            out.push(Weight::Packed(BF16_FORM, packed));
            pins = pins.pin(&name, BF16_FORM);
        } else {
            out.push(w);
        }
    }
    let recipe = Recipe {
        pins,
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    Ok((recipe, out))
}
