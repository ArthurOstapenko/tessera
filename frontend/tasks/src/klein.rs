//! FLUX.2 klein: a prompt to a picture.

use crate::Error;
use crate::api::{GenerateImage, Image, Sizes, Tokens};
use crate::features::Features;
use crate::flow::{Flow, Hook, Scripted, euler};
use crate::pictures::Pictures;
use crate::worker::Worker;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::{Path, PathBuf};
use tessera_bundle::family::vae;
use tessera_bundle::{LoraSpec, Overrides};
use tessera_engine::Settings;
use tessera_engine::progress::{Progress, Unit};
use tessera_tokenize::hf::Hf;

/// Channels per latent token.
const LATENT: usize = tessera_engine::flux2::LATENT as usize;

/// Diffusers' fitted shift for `tokens` rows over `steps`.
fn mu(tokens: usize, steps: usize) -> f64 {
    let (a1, b1, a2, b2) = (8.738_095_24e-5, 1.898_333_33, 0.000_169_27, 0.456_666_66);
    let n = tokens as f64;
    if n > 4300.0 {
        return a2 * n + b2;
    }
    let (m200, m10) = (a2 * n + b2, a1 * n + b1);
    let a = (m200 - m10) / 190.0;
    a * steps as f64 + (m200 - 200.0 * a)
}

/// Times from 1 to 0, shifted toward noise.
pub(crate) fn sigmas(tokens: usize, steps: usize) -> Vec<f32> {
    let shift = mu(tokens, steps).exp();
    let mut out: Vec<f32> = (0..steps)
        .map(|i| 1.0 - i as f64 * (1.0 - 1.0 / steps as f64) / (steps - 1).max(1) as f64)
        .map(|s| (shift / (shift + (1.0 / s - 1.0))) as f32)
        .collect();
    out.push(0.0);
    out
}

/// Standard normal values from a seed, by Box-Muller.
pub fn noise(seed: u64, n: usize) -> Vec<f32> {
    let start = splitmix64(seed) | 1;
    let mut out = vec![0.0f32; n];
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    let per = n.div_ceil(threads).max(NOISE_CHUNK);
    std::thread::scope(|s| {
        for (k, chunk) in out.chunks_mut(per).enumerate() {
            // Two uniforms per value, so skip twice the values before.
            let state = xorshift_skip(start, 2 * (k * per) as u64);
            s.spawn(move || normals(state, chunk));
        }
    });
    out
}

/// Values one noise thread draws at least.
const NOISE_CHUNK: usize = 1 << 15;

/// Mixes `seed` over all bits. Sparse xorshift states draw outliers.
pub(crate) fn splitmix64(seed: u64) -> u64 {
    let z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Fills `out` with Box-Muller values from xorshift state `s`.
pub(crate) fn normals(mut s: u64, out: &mut [f32]) {
    let mut uniform = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    for o in out {
        let (r, a) = (
            (-2.0 * uniform().ln()).sqrt(),
            std::f64::consts::TAU * uniform(),
        );
        *o = (r * a.cos()) as f32;
    }
}

/// The xorshift state `steps` draws after `s`.
pub(crate) fn xorshift_skip(s: u64, steps: u64) -> u64 {
    // The step is linear over bits: square its matrix.
    let apply = |m: &[u64; 64], v: u64| {
        let mut out = 0;
        for (j, col) in m.iter().enumerate() {
            out ^= col & 0u64.wrapping_sub((v >> j) & 1);
        }
        out
    };
    let mut step = [0u64; 64];
    for (j, col) in step.iter_mut().enumerate() {
        let mut v = 1u64 << j;
        v ^= v << 13;
        v ^= v >> 7;
        v ^= v << 17;
        *col = v;
    }
    let (mut v, mut k) = (s, steps);
    while k > 0 {
        if k & 1 == 1 {
            v = apply(&step, v);
        }
        step = step.map(|col| apply(&step, col));
        k >>= 1;
    }
    v
}

/// The recipe's `[config.pipeline]` table.
#[derive(Clone)]
struct Pipeline {
    /// The text model's layers the transformer reads.
    layers: Vec<u64>,
    /// Text rows each prompt pads to.
    rows: usize,
    steps: usize,
    /// Classifier-free guidance scale (`1.0` disables CFG).
    guidance: f32,
}

fn is_distilled(dir: &Path, config: &Overrides) -> bool {
    let index = dir.join("model_index.json");
    let path = index.is_file().then_some(index.as_path());
    config
        .read("model_index.json", path, |k| k.or(&["is_distilled"], false))
        .unwrap_or(false)
}

impl Pipeline {
    fn read(dir: &Path, config: &Overrides) -> Result<Self, Error> {
        let distilled = is_distilled(dir, config);
        let default_steps = if distilled { 4 } else { 50 };
        let default_guidance = if distilled { 1.0 } else { 4.0 };
        let read = config.read("pipeline", None, |k| Pipeline {
            layers: k.or(&["text_layers"], vec![9, 18, 27]),
            rows: k.or(&["text_rows"], 512),
            steps: k.or(&["steps"], default_steps),
            guidance: k.or(&["guidance"], default_guidance),
        });
        read.map_err(|e| format!("klein [config.pipeline]:\n{e}").into())
    }
}

/// Total safetensors bytes across text encoder, transformer and VAE.
fn weight_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    for sub in ["text_encoder", "transformer", "vae"] {
        let Ok(entries) = std::fs::read_dir(dir.join(sub)) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "safetensors")
                && let Ok(meta) = entry.metadata()
            {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// The models, loaded once or per stage on small devices.
pub struct Klein {
    /// The diffusers repository, in Hugging Face's layout.
    dir: PathBuf,
    settings: Settings,
    config: Overrides,
    loras: Vec<LoraSpec>,
    pipeline: Pipeline,
    tokenizer: Hf,
    features: Option<Features>,
    flow: Option<Flow>,
    pictures: HashMap<usize, Pictures>,
    /// Drop earlier stages between encode, flow, and decode.
    offload: bool,
    /// Latent tokens a side, at most.
    largest: usize,
    /// Pixels a side per latent token.
    patch: usize,
    pub steps: usize,
    /// Runs around each velocity call.
    pub hook: Option<Box<dyn Hook>>,
}

impl Klein {
    fn open_features(&self, progress: &Progress) -> Result<Features, Error> {
        let words = [self.dir.join("text_encoder"), self.dir.join("tokenizer")];
        let encoding = progress.step("text encoder", Unit::Items, None);
        let seqs = if self.pipeline.guidance > 1.0 { 2 } else { 1 };
        let features = Features::open(
            words.each_ref().map(|d| d.as_path()),
            &self.settings,
            &self.pipeline.layers,
            [seqs, self.pipeline.rows],
            &self.config.under("text_encoder"),
            &encoding.progress(),
        )?;
        encoding.finish();
        Ok(features)
    }

    fn open_flow(&self, progress: &Progress) -> Result<Flow, Error> {
        let sizes = [1, self.pipeline.rows, self.largest * self.largest];
        let flowing = progress.step("transformer", Unit::Items, None);
        let flow = Flow::open(
            &self.dir,
            &self.settings,
            sizes,
            &self.config,
            &self.loras,
            &flowing.progress(),
        )?;
        flowing.finish();
        Ok(flow)
    }

    /// The repository in `dir`, up to `largest` pixels a side.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        largest: usize,
        config: Overrides,
        loras: Vec<LoraSpec>,
        progress: &Progress,
    ) -> Result<Self, Error> {
        let patch = vae::config(&dir, [1, 1], &config)?.scale() as usize;
        let largest = largest / patch;
        let pipeline = Pipeline::read(&dir, &config)?;
        let tokenizer = Hf::open(&dir.join("tokenizer/tokenizer.json"))?;
        let counting = tessera_engine::sizer::counting();
        let platform = tessera_engine::sizer::platform(&settings);
        let bytes = weight_bytes(&dir);
        let offload =
            platform.integrated && bytes > 0 && platform.memory <= bytes.saturating_mul(2);
        if offload && !settings.weight_streaming {
            let memory = platform.memory;
            let why = format!(
                "klein keeps one stage loaded on a device with {memory} bytes. \
                 --allow-weight-streaming loads each stage per picture"
            );
            return Err(why.into());
        }
        let steps = pipeline.steps;
        let mut klein = Self {
            dir,
            settings,
            config,
            loras,
            pipeline,
            tokenizer,
            features: None,
            flow: None,
            pictures: HashMap::new(),
            offload,
            largest,
            patch,
            steps,
            hook: None,
        };
        if offload {
            if counting {
                drop(klein.open_features(progress)?);
                drop(klein.open_flow(progress)?);
                drop(Pictures::open(
                    &klein.dir,
                    &klein.settings,
                    [largest, 1],
                    &klein.config,
                )?);
            }
        } else {
            klein.features = Some(klein.open_features(progress)?);
            klein.flow = Some(klein.open_flow(progress)?);
            if counting {
                let _ = Pictures::open(&klein.dir, &klein.settings, [largest, 1], &klein.config)?;
            }
        }
        Ok(klein)
    }

    /// The text model's tokenizer.
    pub fn tokenizer(&self) -> &Hf {
        &self.tokenizer
    }

    /// A picture `patch * side` pixels a side, from `noise` latents.
    pub fn paint(&mut self, prompt: &str, side: usize, noise: &[f32]) -> Result<Image, Error> {
        let rows = side * side;
        if side > self.largest || noise.len() != rows * LATENT {
            return Err(format!("{} noise values for {rows} tokens", noise.len()).into());
        }
        let quiet = Progress::default();
        if self.offload {
            self.flow = None;
            self.pictures.clear();
        }
        let guidance = self.pipeline.guidance;
        let encode = |f: &mut Features| -> Result<(Vec<f32>, Option<Vec<f32>>), Error> {
            if guidance > 1.0 {
                let mut both = f.encode(&[prompt, ""])?;
                let neg = both.remove(1);
                return Ok((both.remove(0), Some(neg)));
            }
            Ok((f.encode(&[prompt])?.remove(0), None))
        };
        let (text, neg) = match &mut self.features {
            Some(f) => encode(f)?,
            None => {
                let mut f = self.open_features(&quiet)?;
                let pair = encode(&mut f)?;
                if !self.offload {
                    self.features = Some(f);
                }
                pair
            }
        };
        if self.offload {
            self.features = None;
        }
        let mut x = noise.to_vec();
        let flow = match &mut self.flow {
            Some(f) => f,
            None => self.flow.insert(self.open_flow(&quiet)?),
        };
        let hook = self.hook.as_mut().map(|h| h.as_mut() as &mut dyn Hook);
        let velocity = |x: &[f32], t| {
            let pos = flow.velocity(x, &text, side, t)?;
            let Some(neg) = &neg else {
                return Ok(pos);
            };
            let mut base = flow.velocity(x, neg, side, t)?;
            for (b, p) in base.iter_mut().zip(&pos) {
                *b += guidance * (p - *b);
            }
            Ok(base)
        };
        euler(&mut x, &mut sigmas(rows, self.steps), side, hook, velocity)?;
        if self.offload {
            self.flow = None;
        }
        let pictures = match self.pictures.entry(side) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(Pictures::open(
                &self.dir,
                &self.settings,
                [side, 1],
                &self.config,
            )?),
        };
        let image = pictures.decode(&x)?.remove(0);
        if self.offload {
            self.pictures.clear();
        }
        Ok(image)
    }
}

impl Worker<Klein> {
    /// Opens klein on a new thread, with a step script.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        largest: usize,
        config: Overrides,
        loras: Vec<LoraSpec>,
        script: Option<PathBuf>,
        progress: Progress,
    ) -> Result<Self, Error> {
        Worker::spawn(move || {
            // The script runtime is not `Send`, so it opens here.
            let hook = script.as_deref().map(Scripted::open).transpose()?;
            let mut klein = Klein::open(dir, settings, largest, config, loras, &progress)?;
            klein.hook = hook.map(|h| Box::new(h) as Box<dyn Hook>);
            progress.note("klein loaded");
            Ok(klein)
        })
    }
}

impl GenerateImage for Worker<Klein> {
    fn sizes(&self) -> Sizes {
        let (largest, patch) = self
            .run(|k| (k.largest * k.patch, k.patch))
            .unwrap_or((1, 1));
        Sizes {
            step: patch,
            largest,
            default: largest.min(512),
        }
    }

    fn generate(
        &self,
        prompt: &str,
        n: usize,
        seed: u64,
        size: usize,
    ) -> Result<Vec<Image>, Error> {
        let prompt = prompt.to_string();
        self.run(move |k| {
            let side = size / k.patch;
            let one = |i: usize| noise(seed.wrapping_add(i as u64), side * side * LATENT);
            (0..n).map(|i| k.paint(&prompt, side, &one(i))).collect()
        })?
    }
}

impl Tokens for Worker<Klein> {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let text = text.to_string();
        self.run(move |k| k.tokenizer().encode_special(&text))?
    }

    fn decode(&self, ids: &[u32]) -> String {
        let ids = ids.to_vec();
        self.run(move |k| k.tokenizer().decode(&ids))
            .unwrap_or_default()
    }
}
