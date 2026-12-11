//! Cached rectangular BF16 VAE encoder and decoder wrappers.

use crate::ideogram::latent_norm::{LATENT_SCALE, LATENT_SHIFT, pack_ref_latents};
use crate::snapback::par_rows;
use std::path::Path;
use tessera_bundle::Overrides;
use tessera_bundle::family::vae;
use tessera_engine::form::BF16_FORM;
use tessera_engine::vae::{PatchOrder, TAPS, TOKEN, downsample_ids, neighbours_rect, upsample_ids};
use tessera_engine::{
    Compute, Graph, Input, Knobs, Model, PathSeg, Pins, Recipe, Resident, Settings, Tensor, Weight,
    is_alloc_oom,
};
use tessera_tasks::Error;
use tessera_tasks::vision::RgbImage;

/// Which VAE half a cached model is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Half {
    Decoder,
    Encoder,
}

/// A cache key: the half and its `[h, w]` grid.
pub(super) type Key = (Half, usize, usize);

/// Models by key in one byte budget, oldest use first.
pub(super) struct Lru<V> {
    items: Vec<(Key, V)>,
    /// Per half, `(cells, bytes)` of its smallest and largest model.
    seen: Vec<(Half, [(u64, u64); 2])>,
}

impl<V> Default for Lru<V> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            seen: Vec::new(),
        }
    }
}

/// Device and host table bytes a cached model holds.
pub(super) trait Held {
    fn held_bytes(&self) -> u64;
}

impl<V: Held> Lru<V> {
    /// The model for `key`, the rest trimmed to `budget`.
    pub(super) fn get(
        &mut self,
        key: Key,
        budget: u64,
        open: impl Fn() -> Result<V, Error>,
    ) -> Result<&mut V, Error> {
        let (half, h, w) = key;
        let cells = (h * w) as u64;
        match self.items.iter().position(|(k, _)| *k == key) {
            Some(at) => {
                let hit = self.items.remove(at);
                self.items.push(hit);
            }
            None => {
                // Make room first: a model allocates as it opens.
                let need = self.need(half, cells).unwrap_or(u64::MAX);
                while !self.items.is_empty() && self.bytes().saturating_add(need) > budget {
                    self.items.remove(0);
                }
                let model = match open() {
                    Ok(m) => m,
                    // Out of memory: retry once with nothing else cached.
                    Err(e) if !self.items.is_empty() && is_alloc_oom(&e) => {
                        self.items.clear();
                        open()?
                    }
                    Err(e) => return Err(e),
                };
                self.saw(half, cells, model.held_bytes());
                self.items.push((key, model));
            }
        }
        // The model in use stays, whatever it holds.
        while self.items.len() > 1 && self.bytes() > budget {
            self.items.remove(0);
        }
        Ok(&mut self.items.last_mut().expect("the model in use").1)
    }

    /// Predicted bytes of a model: fixed plus per cell.
    fn need(&self, half: Half, cells: u64) -> Option<u64> {
        let &(_, [(c0, b0), (c1, b1)]) = self.seen.iter().find(|(k, _)| *k == half)?;
        if c1 > c0 && b1 >= b0 {
            let per = (b1 - b0).div_ceil(c1 - c0);
            return Some(b0.saturating_sub(per * c0) + per * cells);
        }
        // One size seen: scale its bytes.
        Some(b1.max(b0).div_ceil(c1.max(1)) * cells)
    }

    /// Records a `half` model of `cells` holding `bytes`.
    fn saw(&mut self, half: Half, cells: u64, bytes: u64) {
        let at = (cells, bytes);
        match self.seen.iter_mut().find(|(k, _)| *k == half) {
            Some((_, [lo, hi])) => {
                if cells <= lo.0 {
                    *lo = at;
                }
                if cells >= hi.0 {
                    *hi = at;
                }
            }
            None => self.seen.push((half, [at, at])),
        }
    }

    /// Bytes of every cached model.
    pub(super) fn bytes(&self) -> u64 {
        self.items.iter().map(|(_, v)| v.held_bytes()).sum()
    }

    pub(super) fn clear(&mut self) {
        self.items.clear();
    }

    /// Drops every model of `half`.
    pub(super) fn clear_half(&mut self, half: Half) {
        self.items.retain(|(k, _)| k.0 != half);
    }

    /// Drops the model for `key`, as after a failed run.
    pub(super) fn remove(&mut self, key: Key) {
        self.items.retain(|(k, _)| *k != key);
    }
}

/// A cached decoder or encoder.
pub(super) enum Vae {
    Decoder(VaeDecoder),
    Encoder(VaeEncoder),
}

impl Held for Vae {
    fn held_bytes(&self) -> u64 {
        match self {
            Vae::Decoder(d) => d.held_bytes(),
            Vae::Encoder(e) => e.held_bytes(),
        }
    }
}

/// Host bytes of resident `u32` index tables.
fn table_bytes(sizes: &[[u64; 2]]) -> u64 {
    sizes.iter().map(|[h, w]| h * w * 4 * TAPS).sum()
}

pub(super) struct VaeDecoder {
    model: Model,
    grid: [usize; 2],
    neighbours: Vec<Resident>,
    out_hw: [usize; 2],
    /// Host bytes of the index tables.
    tables: u64,
}

impl Held for VaeDecoder {
    fn held_bytes(&self) -> u64 {
        self.model.held_bytes() + self.tables
    }
}

impl VaeDecoder {
    pub(super) fn open(
        dir: &Path,
        grid: [usize; 2],
        settings: &Settings,
        overrides: &Overrides,
        shape: &Knobs,
    ) -> Result<Self, Error> {
        let d = vae::rect_decoder(
            dir,
            [grid[0] as u64, grid[1] as u64],
            1,
            PatchOrder::SpatialFirst,
            Some((&LATENT_SHIFT, &LATENT_SCALE)),
            overrides,
        )?;
        let (recipe, weights) = pack_vae_bf16(&d.graph, d.weights, shape)?;
        let mut model = Model::open(d.graph, &recipe, settings)?;
        model.load(&weights)?;
        let mut neighbours = Vec::with_capacity(d.sizes.len() * 2 - 1);
        for &[h, w] in &d.sizes {
            let (h, w) = (h as usize, w as usize);
            neighbours.push(Resident::new(Tensor::u32(
                vec![h * w, TAPS as usize],
                neighbours_rect([h, w]),
            )));
        }
        for &[h, w] in &d.sizes[..d.sizes.len() - 1] {
            let (h, w) = (h as usize, w as usize);
            neighbours.push(Resident::new(Tensor::u32(
                vec![(2 * h) * (2 * w), TAPS as usize],
                upsample_ids([h, w]),
            )));
        }
        let &[oh, ow] = d.sizes.last().ok_or("VAE decoder has no levels")?;
        Ok(Self {
            model,
            grid,
            neighbours,
            out_hw: [oh as usize, ow as usize],
            tables: table_bytes(&d.sizes) + table_bytes(&d.sizes[1..]),
        })
    }

    pub(super) fn decode(&mut self, tokens: &[f32]) -> Result<RgbImage, Error> {
        let rows = self.grid[0] * self.grid[1];
        let lat = Tensor::f32(vec![1, rows, TOKEN as usize], tokens.to_vec());
        let mut inputs = Vec::with_capacity(1 + self.neighbours.len());
        inputs.push(Input::Host(&lat));
        inputs.extend(self.neighbours.iter().map(Input::Resident));
        let out = self.model.run_inputs(&inputs)?;
        let rgb_f = out[0].floats()?;
        let [h, w] = self.out_hw;
        let mut pixels = vec![0u8; rgb_f.len()];
        par_rows(&mut pixels, w * 3, |row, chunk| {
            let src = &rgb_f[row * w * 3..];
            for (d, &v) in chunk.iter_mut().zip(src) {
                *d = ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
            }
        });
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
    ids: Vec<Resident>,
    /// Host bytes of the index tables.
    tables: u64,
}

impl Held for VaeEncoder {
    fn held_bytes(&self) -> u64 {
        self.model.held_bytes() + self.tables
    }
}

impl VaeEncoder {
    pub(super) fn open(
        dir: &Path,
        lat_hw: [usize; 2],
        settings: &Settings,
        overrides: &Overrides,
        shape: &Knobs,
    ) -> Result<Self, Error> {
        let e = vae::encoder(dir, [lat_hw[0] as u64, lat_hw[1] as u64], 1, overrides)?;
        let (recipe, weights) = pack_vae_bf16(&e.graph, e.weights, shape)?;
        let mut model = Model::open(e.graph, &recipe, settings)?;
        model.load(&weights)?;
        let mut ids = Vec::with_capacity(e.sizes.len() * 2 - 1);
        for &[h, w] in &e.sizes {
            let (h, w) = (h as usize, w as usize);
            ids.push(Resident::new(Tensor::u32(
                vec![h * w, TAPS as usize],
                neighbours_rect([h, w]),
            )));
        }
        for &[h, w] in &e.sizes[..e.sizes.len() - 1] {
            let (h, w) = (h as usize, w as usize);
            let ds = downsample_ids([h, w]);
            let ds = Tensor::u32(vec![(h / 2) * (w / 2), TAPS as usize], ds);
            ids.push(Resident::new(ds));
        }
        let &[ih, iw] = e.sizes.first().ok_or("VAE encoder has no levels")?;
        Ok(Self {
            model,
            in_hw: [ih as usize, iw as usize],
            lat_hw,
            ids,
            tables: table_bytes(&e.sizes) + table_bytes(&e.sizes[1..]),
        })
    }

    pub(super) fn encode(&mut self, img: &RgbImage) -> Result<(Vec<f32>, usize, usize), Error> {
        let [ih, iw] = self.in_hw;
        assert_eq!((img.height, img.width), (ih, iw));
        // The reference feeds BF16 pixels to the encoder.
        let mut floats = vec![0.0f32; img.pixels.len()];
        par_rows(&mut floats, iw * 3, |row, chunk| {
            let src = &img.pixels[row * iw * 3..][..chunk.len()];
            let scaled: Vec<f32> = src.iter().map(|&u| (u as f32) / 127.5 - 1.0).collect();
            chunk.copy_from_slice(&BF16_FORM.roundtrip(&scaled));
        });
        let img_t = Tensor::f32(vec![1, ih * iw, 3], floats);
        let mut inputs = Vec::with_capacity(1 + self.ids.len());
        inputs.push(Input::Host(&img_t));
        inputs.extend(self.ids.iter().map(Input::Resident));
        let mean = self.model.run_inputs(&inputs)?[0].floats()?.to_vec();
        Ok(pack_ref_latents(&mean, self.lat_hw[0], self.lat_hw[1]))
    }
}

fn pack_vae_bf16(
    graph: &Graph,
    weights: Vec<Weight>,
    shape: &Knobs,
) -> Result<(Recipe, Vec<Weight>), Error> {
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
        shape: shape.clone(),
        ..Recipe::default()
    };
    Ok((recipe, out))
}
