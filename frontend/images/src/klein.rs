//! FLUX.2 klein: a prompt to a picture.

use crate::features::Features;
use crate::flow::{Flow, Flow3, Hook, Lower, Scripted, euler, guide};
use crate::pictures::Pictures;
use crate::stages::{Repo, Source, Stages, rows};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_bundle::family::vae;
use tessera_bundle::{LoraSpec, Overrides};
use tessera_engine::Settings;
use tessera_engine::flux_host::{Kind, Pipeline, shifted, sigmas};
use tessera_engine::progress::{Progress, Unit};
use tessera_tasks::Error;
use tessera_tasks::api::{GenerateImage, Image, Sizes, Tokens};
use tessera_tasks::worker::Worker;
use tessera_tokenize::hf::Hf;

/// Channels per latent token.
const LATENT: usize = tessera_engine::flux2::LATENT as usize;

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

fn is_distilled(dir: &Path, config: &Overrides) -> bool {
    let index = dir.join("model_index.json");
    let path = index.is_file().then_some(index.as_path());
    config
        .read("model_index.json", path, |k| k.or(&["is_distilled"], false))
        .unwrap_or(false)
}

/// The recipe's `[config.pipeline]` table, for the generation in `dir`.
pub(crate) fn pipeline(dir: &Path, config: &Overrides) -> Result<Pipeline, Error> {
    const FILE: &str = "transformer/config.json";
    let path = dir.join(FILE);
    let class = config.read(FILE, Some(&path), |k| k.need::<String>(&["_class_name"]))?;
    let kind = Kind::of(&class);
    let distilled = kind == Kind::Two && is_distilled(dir, config);
    let read = config.read("pipeline", None, |k| Pipeline::read(k, kind, distilled));
    read.map_err(|e| format!("klein [config.pipeline]:\n{e}").into())
}

/// The transformer of either generation.
pub(crate) enum Field {
    Two(Flow),
    Three(Flow3),
}

impl Field {
    fn velocity(
        &mut self,
        x: &[f32],
        text: &[f32],
        grid: [usize; 2],
        at: [f32; 2],
    ) -> Result<Vec<f32>, Error> {
        match self {
            Field::Two(f) => f.velocity(x, text, grid, at[0]),
            Field::Three(f) => f.velocity(x, text, grid, at),
        }
    }
}

/// The folder holding the tokenizer.
fn words(dir: &Path) -> PathBuf {
    let own = dir.join("tokenizer");
    if own.is_dir() {
        own
    } else {
        dir.join("text_encoder")
    }
}

impl Source for Repo<(Pipeline, Vec<LoraSpec>)> {
    type Text = Features;
    type Flow = Field;
    type Pictures = Pictures;

    fn text(&self, progress: &Progress) -> Result<Features, Error> {
        let words = [self.dir.join("text_encoder"), words(&self.dir)];
        let encoding = progress.step("text encoder", Unit::Items, None);
        let seqs = if self.plan.0.guidance > 1.0 { 2 } else { 1 };
        let mut features = Features::open(
            words.each_ref().map(|d| d.as_path()),
            &self.settings,
            &self.plan.0.layers,
            [seqs, self.plan.0.rows],
            (&self.config.under("text_encoder"), &self.lower),
            &encoding.progress(),
        )?;
        encoding.finish();
        if self.plan.0.kind == Kind::Three {
            features.multiple = Some(self.plan.0.multiple);
            // The reference model gives pad rows position one.
            features.pad_position = Some(1);
        }
        Ok(features)
    }

    fn flow(&self, progress: &Progress) -> Result<Field, Error> {
        let seqs = if self.plan.0.kind == Kind::Two && self.plan.0.guidance > 1.0 {
            2
        } else {
            1
        };
        let sizes = [seqs, self.plan.0.rows, self.largest * self.largest];
        let flowing = progress.step("transformer", Unit::Items, None);
        let (dir, settings, pair, prog) = (
            &self.dir,
            &self.settings,
            (&self.config, &self.lower),
            &flowing.progress(),
        );
        let flow = match self.plan.0.kind {
            Kind::Two => Field::Two(Flow::open(dir, settings, sizes, pair, &self.plan.1, prog)?),
            Kind::Three => Field::Three(Flow3::open(dir, settings, sizes, pair, prog)?),
        };
        flowing.finish();
        Ok(flow)
    }

    fn pictures(&self, grid: [usize; 2], progress: &Progress) -> Result<Pictures, Error> {
        let pair = (&self.config, &self.lower);
        Pictures::open(&self.dir, &self.settings, grid, 1, pair, progress)
    }
}

/// The models, loaded once or per stage on small devices.
pub struct Klein {
    stages: Stages<Repo<(Pipeline, Vec<LoraSpec>)>>,
    tokenizer: Arc<Hf>,
    /// Pixels a side per latent token.
    patch: usize,
    pub steps: usize,
    /// Runs around each velocity call.
    pub hook: Option<Box<dyn Hook>>,
}

impl Klein {
    /// The repository in `dir`, up to `largest` pixels a side.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        largest: usize,
        (config, lower): (Overrides, Lower),
        loras: Vec<LoraSpec>,
        progress: &Progress,
    ) -> Result<Self, Error> {
        if largest == 0 {
            return Err("--image-size must be positive".into());
        }
        let patch = vae::config(&dir, [1, 1], 1, &config)?.scale() as usize;
        let largest = largest / patch;
        if largest == 0 {
            return Err("--image-size is smaller than one latent token".into());
        }
        let pipeline = pipeline(&dir, &config)?;
        if pipeline.kind == Kind::Three && !loras.is_empty() {
            return Err("FLUX.3 klein rejects LoRA adapters".into());
        }
        let tokenizer = Hf::open(&words(&dir).join("tokenizer.json"))?;
        let (offload, memory) = tessera_engine::diffusers_offload(&dir, &settings);
        if offload && !settings.weight_streaming {
            let why = format!(
                "klein keeps one stage loaded on a device with {memory} bytes. \
                 --allow-weight-streaming loads each stage per picture"
            );
            return Err(why.into());
        }
        let steps = pipeline.steps;
        let repo = Repo::new((dir, settings), (config, lower), largest, (pipeline, loras));
        Ok(Self {
            stages: Stages::open(repo, offload, largest, progress)?,
            tokenizer: Arc::new(tokenizer),
            patch,
            steps,
            hook: None,
        })
    }

    /// A picture of `grid` (`[height, width]`) latent tokens from `noise`.
    pub fn paint(&mut self, prompt: &str, grid: [usize; 2], noise: &[f32]) -> Result<Image, Error> {
        let (largest, pipeline) = (self.stages.source.largest, &self.stages.source.plan.0);
        let rows = rows(grid, largest, noise, LATENT)?;
        let (guidance, kind) = (pipeline.guidance, pipeline.kind);
        let mut times = match kind {
            Kind::Two => sigmas(rows, self.steps),
            Kind::Three => shifted(pipeline.shift, self.steps),
        };
        let (text, neg) = self.stages.text(|f| {
            if guidance > 1.0 {
                let mut both = f.encode(&[prompt, ""])?;
                let neg = both.remove(1);
                return Ok((both.remove(0), Some(neg)));
            }
            Ok((f.encode(&[prompt])?.remove(0), None))
        })?;
        let mut x = noise.to_vec();
        let hook = self.hook.as_mut().map(|h| h.as_mut() as &mut dyn Hook);
        let batch_cfg = kind == Kind::Two && neg.is_some();
        let both_text = batch_cfg.then(|| {
            let n = neg.as_ref().expect("neg");
            let mut v = Vec::with_capacity(text.len() + n.len());
            v.extend_from_slice(&text);
            v.extend_from_slice(n);
            v
        });
        self.stages.flow(|flow| {
            let velocity = |x: &[f32], at| {
                if let Some(bt) = &both_text {
                    let mut bx = Vec::with_capacity(x.len() * 2);
                    bx.extend_from_slice(x);
                    bx.extend_from_slice(x);
                    let out = flow.velocity(&bx, bt, grid, at)?;
                    let (pos, neg_v) = out.split_at(x.len());
                    return Ok(guide(pos, neg_v.to_vec(), guidance));
                }
                let pos = flow.velocity(x, &text, grid, at)?;
                match &neg {
                    Some(neg) => Ok(guide(&pos, flow.velocity(x, neg, grid, at)?, guidance)),
                    None => Ok(pos),
                }
            };
            euler(&mut x, &mut times, grid, hook, velocity)
        })?;
        Ok(self.stages.pictures(grid, |p| p.decode(&x))?.remove(0))
    }
}

impl Painting<Klein> {
    /// Opens klein on a new thread, with a step script.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        largest: usize,
        (config, lower): (Overrides, Lower),
        loras: Vec<LoraSpec>,
        script: Option<PathBuf>,
        progress: Progress,
    ) -> Result<Self, Error> {
        let open = move || {
            // The script runtime is not `Send`, so it opens here.
            let hook = script.as_deref().map(Scripted::open).transpose()?;
            let mut klein = Klein::open(dir, settings, largest, (config, lower), loras, &progress)?;
            klein.hook = hook.map(|h| Box::new(h) as Box<dyn Hook>);
            progress.note("klein loaded");
            Ok(klein)
        };
        Painting::spawn(open, sizes)
    }
}

/// A picture model on its own thread, and its tokenizer.
pub struct Painting<T> {
    pub(crate) worker: Worker<T>,
    words: Arc<Hf>,
    pub(crate) sizes: Sizes,
}

impl<T: 'static> Painting<T> {
    /// Runs `open` on a new thread, then asks `sizes`.
    pub(crate) fn spawn(
        open: impl FnOnce() -> Result<T, Error> + Send + 'static,
        sizes: fn(&T) -> (Arc<Hf>, Sizes),
    ) -> Result<Self, Error> {
        let worker = Worker::spawn(open)?;
        let (words, sizes) = worker.run(move |model| sizes(model))?;
        Ok(Self {
            worker,
            words,
            sizes,
        })
    }
}

impl<T> Tokens for Painting<T> {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.words.encode_special(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.words.decode(ids)
    }
}

/// A pipeline that paints pictures from prompts.
pub(crate) trait Paint: 'static {
    fn words(&self) -> Arc<Hf>;
    /// Pixels a token, most tokens a side, default size.
    fn extent(&self) -> [usize; 3];
    /// Tokens a side per size step.
    const STEP: usize;
    /// Values per latent token.
    const WIDTH: usize;
    /// Whether non-square sizes are accepted.
    const RECTANGULAR: bool;
    fn picture(&mut self, prompt: &str, grid: [usize; 2], noise: &[f32]) -> Result<Image, Error>;
}

impl Paint for Klein {
    fn words(&self) -> Arc<Hf> {
        self.tokenizer.clone()
    }

    const STEP: usize = 1;
    const WIDTH: usize = LATENT;
    const RECTANGULAR: bool = true;

    fn extent(&self) -> [usize; 3] {
        [self.patch, self.stages.source.largest, 512]
    }

    fn picture(&mut self, prompt: &str, grid: [usize; 2], noise: &[f32]) -> Result<Image, Error> {
        self.paint(prompt, grid, noise)
    }
}

/// The tokenizer and the sizes of a pipeline.
pub(crate) fn sizes<T: Paint>(p: &T) -> (Arc<Hf>, Sizes) {
    let [patch, largest, size] = p.extent();
    let largest = largest * patch;
    let sizes = Sizes {
        step: patch * T::STEP,
        largest,
        default: largest.min(size),
        rectangular: T::RECTANGULAR,
    };
    (p.words(), sizes)
}

impl<T: Paint> GenerateImage for Painting<T> {
    fn sizes(&self) -> Sizes {
        self.sizes
    }

    fn generate(
        &self,
        prompt: &str,
        n: usize,
        seed: u64,
        [width, height]: [usize; 2],
    ) -> Result<Vec<Image>, Error> {
        let prompt = prompt.to_string();
        self.worker.run(move |p| {
            let patch = p.extent()[0];
            let grid = [height / patch, width / patch];
            let rows = grid[0] * grid[1];
            let one = |i: usize| noise(seed.wrapping_add(i as u64), rows * T::WIDTH);
            (0..n).map(|i| p.picture(&prompt, grid, &one(i))).collect()
        })?
    }
}
