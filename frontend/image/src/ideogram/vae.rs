//! Cached rectangular BF16 VAE encoder and decoder wrappers.

use crate::ideogram::latent_norm::{LATENT_SCALE, LATENT_SHIFT, pack_ref_latents};
use crate::snapback::par_rows;
use std::path::Path;
use tessera_bundle::Overrides;
use tessera_bundle::family::vae;
use tessera_engine::codec::RgbImage;
use tessera_engine::form::BF16_FORM;
use tessera_engine::vae::{
    Config, PatchOrder, TAPS, TOKEN, downsample_ids, encode_program, neighbours, program,
    upsample_ids,
};
use tessera_engine::{
    Compute, Graph, Input, Knobs, Model, PathSeg, Pins, Recipe, Resident, Settings, Tensor, Weight,
    is_alloc_oom,
};
use tessera_tasks::Error;

/// Which VAE half a cached model is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Half {
    Decoder,
    Encoder,
}

/// A cache key: the half and its `[h, w]` grid.
pub(super) type Key = (Half, usize, usize);

/// Models by grid and packed weights by half, oldest first.
pub(super) struct Lru<V, P = Packed> {
    items: Vec<(Key, V)>,
    packs: Vec<(Half, P)>,
    shared: bool,
    /// Per half, `(cells, bytes)` of its smallest and largest model.
    seen: Vec<(Half, [(u64, u64); 2])>,
}

impl<V, P> Lru<V, P> {
    pub(super) fn new(shared: bool) -> Self {
        Self {
            items: Vec::new(),
            packs: Vec::new(),
            shared,
            seen: Vec::new(),
        }
    }
}

/// Storage held by a model or its host weights.
pub(super) trait Held {
    fn held_bytes(&self) -> u64;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Budget {
    Shared(u64),
    Separate { models: u64, packs: u64 },
}

impl<V: Held, P: Held> Lru<V, P> {
    /// Count shared memory once, respecting both reserves.
    pub(super) fn budget(
        &self,
        (free, reserve): (Option<u64>, u64),
        (host, margin): (u64, u64),
    ) -> Budget {
        let available =
            |held: u64, free, reserve| held.saturating_add(free).saturating_sub(reserve);
        if let Some(device) = free
            && !self.shared
        {
            return Budget::Separate {
                models: available(self.bytes(), device, reserve),
                packs: available(self.packed_bytes(), host, margin),
            };
        }
        let held = self.bytes() + self.packed_bytes();
        let device = available(held, free.unwrap_or(host), reserve);
        Budget::Shared(device.min(available(held, host, margin)))
    }

    fn trim(&mut self, budget: Budget, need: u64, keep: usize) {
        let (Budget::Shared(models) | Budget::Separate { models, .. }) = budget;
        while self.items.len() > keep && self.bytes().saturating_add(need) > models {
            self.items.remove(0);
        }
        let room = match budget {
            Budget::Shared(all) => all.saturating_sub(self.bytes()).saturating_sub(need),
            Budget::Separate { packs, .. } => packs,
        };
        while self.packed_bytes() > room {
            self.packs.remove(0);
        }
    }

    /// The model for `key`, the rest trimmed to `budget`.
    pub(super) fn get(
        &mut self,
        key: Key,
        budget: Budget,
        open: impl Fn(&mut Option<P>) -> Result<V, Error>,
    ) -> Result<&mut V, Error> {
        let (half, h, w) = key;
        let cells = (h * w) as u64;
        match self.items.iter().position(|(k, _)| *k == key) {
            Some(at) => {
                let hit = self.items.remove(at);
                self.items.push(hit);
            }
            None => {
                let mut pack = self
                    .packs
                    .iter()
                    .position(|(k, _)| *k == half)
                    .map(|at| self.packs.remove(at).1);
                // Unknown sizes use actual bytes after opening.
                self.trim(budget, self.need(half, cells).unwrap_or(0), 0);
                let model = match open(&mut pack) {
                    Ok(m) => m,
                    // Retry once with only the required weights.
                    Err(e)
                        if (!self.items.is_empty() || !self.packs.is_empty())
                            && is_alloc_oom(&e) =>
                    {
                        self.clear();
                        open(&mut pack)?
                    }
                    Err(e) => return Err(e),
                };
                self.saw(half, cells, model.held_bytes());
                self.items.push((key, model));
                if let Some(pack) = pack {
                    self.packs.push((half, pack));
                }
            }
        }
        // Keep the model in use, whatever its size.
        self.trim(budget, 0, 1);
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

    /// Whether the model for `key` is cached.
    pub(super) fn cached(&self, key: Key) -> bool {
        self.items.iter().any(|(k, _)| *k == key)
    }

    /// Bytes of every cached model.
    pub(super) fn bytes(&self) -> u64 {
        self.items.iter().map(|(_, v)| v.held_bytes()).sum()
    }

    pub(super) fn packed_bytes(&self) -> u64 {
        self.packs.iter().map(|(_, p)| p.held_bytes()).sum()
    }

    /// Whether models and packs share one memory budget.
    pub(super) fn shared(&self) -> bool {
        self.shared
    }

    /// Drops the oldest entries until `bytes` are free, models first.
    pub(super) fn shed(&mut self, bytes: u64, models: bool) -> u64 {
        let mut freed = 0u64;
        while models && freed < bytes && !self.items.is_empty() {
            freed = freed.saturating_add(self.items.remove(0).1.held_bytes());
        }
        while freed < bytes && !self.packs.is_empty() {
            freed = freed.saturating_add(self.packs.remove(0).1.held_bytes());
        }
        freed
    }

    /// Moves the entries `keys` need to the newest end.
    pub(super) fn touch(&mut self, keys: &[Key]) {
        self.items.sort_by_key(|(k, _)| keys.contains(k));
        let needed = |half: &Half| keys.iter().any(|k| k.0 == *half);
        self.packs.sort_by_key(|(half, _)| needed(half));
    }

    pub(super) fn clear(&mut self) {
        self.items.clear();
        self.packs.clear();
    }

    /// Drops every model of `half`.
    pub(super) fn clear_half(&mut self, half: Half) {
        self.items.retain(|(k, _)| k.0 != half);
        self.packs.retain(|(k, _)| *k != half);
    }

    /// Drops the model for `key`, as after a failed run.
    pub(super) fn remove(&mut self, key: Key) {
        self.items.retain(|(k, _)| *k != key);
        self.packs.retain(|(k, _)| *k != key.0);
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

/// One pipeline's weights, independent of the image grid.
pub(super) struct Packed {
    config: Config,
    recipe: Recipe,
    weights: Vec<Weight>,
    bytes: u64,
}

impl Held for Packed {
    fn held_bytes(&self) -> u64 {
        self.bytes
    }
}

impl Lru<Vae> {
    pub(super) fn open(
        &mut self,
        key: Key,
        budget: Budget,
        dir: &Path,
        settings: &Settings,
        overrides: &Overrides,
        shape: &Knobs,
    ) -> Result<&mut Vae, Error> {
        let (half, h, w) = key;
        let grid = [h as u64, w as u64];
        let build = match half {
            Half::Decoder => program,
            Half::Encoder => encode_program,
        };
        self.get(key, budget, |slot| {
            let (graph, packed) = match slot {
                Some(p) => {
                    p.config.grid = grid;
                    (build(&p.config), p)
                }
                None => {
                    let (config, graph, weights) = match half {
                        Half::Decoder => {
                            let d = vae::decoder_with(
                                dir,
                                grid,
                                1,
                                PatchOrder::SpatialFirst,
                                Some((&LATENT_SHIFT, &LATENT_SCALE)),
                                overrides,
                            )?;
                            (d.config, d.graph, d.weights)
                        }
                        Half::Encoder => {
                            let e = vae::encoder(dir, grid, 1, overrides)?;
                            (e.config, e.graph, e.weights)
                        }
                    };
                    let packed = pack_vae_bf16(config, &graph, weights, shape)?;
                    (graph, slot.insert(packed))
                }
            };
            let mut model = Model::open(graph, &packed.recipe, settings)?;
            model.load(&packed.weights)?;
            match half {
                Half::Decoder => {
                    VaeDecoder::new(model, [h, w], &packed.config.sides()).map(Vae::Decoder)
                }
                Half::Encoder => {
                    VaeEncoder::new(model, [h, w], &packed.config.enc_sizes()).map(Vae::Encoder)
                }
            }
        })
    }
}

/// A `u32` index table for `pixels` outputs, built when fed.
fn table(pixels: usize, make: impl Fn() -> Vec<u32> + Send + 'static) -> Resident {
    let shape = vec![pixels, TAPS as usize];
    Resident::lazy(shape.clone(), move || Tensor::u32(shape.clone(), make()))
}

pub(super) struct VaeDecoder {
    model: Model,
    grid: [usize; 2],
    neighbours: Vec<Resident>,
    out_hw: [usize; 2],
}

impl Held for VaeDecoder {
    fn held_bytes(&self) -> u64 {
        self.model.held_bytes()
    }
}

impl VaeDecoder {
    fn new(model: Model, grid: [usize; 2], sizes: &[[u64; 2]]) -> Result<Self, Error> {
        let mut tables = Vec::with_capacity(sizes.len() * 2 - 1);
        for &[h, w] in sizes {
            let (h, w) = (h as usize, w as usize);
            tables.push(table(h * w, move || neighbours([h, w])));
        }
        for &[h, w] in &sizes[..sizes.len() - 1] {
            let (h, w) = (h as usize, w as usize);
            tables.push(table(4 * h * w, move || upsample_ids([h, w])));
        }
        let &[oh, ow] = sizes.last().ok_or("VAE decoder has no levels")?;
        Ok(Self {
            model,
            grid,
            neighbours: tables,
            out_hw: [oh as usize, ow as usize],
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
        super::pipeline::finite(rgb_f, "VAE decoder")?;
        let [h, w] = self.out_hw;
        let mut pixels = vec![0u8; rgb_f.len()];
        par_rows(&mut pixels, w * 3, |row, chunk| {
            let src = &rgb_f[row * w * 3..];
            for (d, &v) in chunk.iter_mut().zip(src) {
                *d = ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round_ties_even() as u8;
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
}

impl Held for VaeEncoder {
    fn held_bytes(&self) -> u64 {
        self.model.held_bytes()
    }
}

impl VaeEncoder {
    fn new(model: Model, lat_hw: [usize; 2], sizes: &[[u64; 2]]) -> Result<Self, Error> {
        let mut ids = Vec::with_capacity(sizes.len() * 2 - 1);
        for &[h, w] in sizes {
            let (h, w) = (h as usize, w as usize);
            ids.push(table(h * w, move || neighbours([h, w])));
        }
        for &[h, w] in &sizes[..sizes.len() - 1] {
            let (h, w) = (h as usize, w as usize);
            ids.push(table((h / 2) * (w / 2), move || downsample_ids([h, w])));
        }
        let &[ih, iw] = sizes.first().ok_or("VAE encoder has no levels")?;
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
        super::pipeline::finite(&mean, "VAE encoder")?;
        Ok(pack_ref_latents(&mean, self.lat_hw[0], self.lat_hw[1]))
    }
}

fn pack_vae_bf16(
    config: Config,
    graph: &Graph,
    weights: Vec<Weight>,
    shape: &Knobs,
) -> Result<Packed, Error> {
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
        barred: crate::ideogram::barred(),
        ..Recipe::default()
    };
    let bytes = out
        .iter()
        .map(|w| match w {
            Weight::Floats(t) => t.bytes().len() as u64,
            Weight::Packed(_, v) => v.capacity() as u64,
            Weight::Filed(_, _) => 0,
        })
        .sum();
    Ok(Packed {
        config,
        recipe,
        weights: out,
        bytes,
    })
}
