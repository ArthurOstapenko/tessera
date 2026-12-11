//! FLUX.2's VAE encoder and decoder from a diffusers directory.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::Overrides;
use tessera_bundle_core::arch::{Arch, Spot};
use tessera_bundle_core::parts::{Cut, Part};
use tessera_checkpoint::File;
use tessera_engine::DimName::{Rows, Seqs};
use tessera_engine::vae::{Config, PatchOrder, encode_program, program};
use tessera_engine::{Graph, PathSeg, Pins, Tensor, Weight, bind};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    // Rows count latent tokens, the transformer's output rows.
    let rows = cut.at(Rows, 256);
    let side = rows.isqrt();
    if side * side != rows {
        return Err(format!("{rows} rows do not make a square").into());
    }
    let root = cut.root();
    let c = config(&root, [side, cut.at(Seqs, 1)], &Overrides::default())?;
    let eps = c.bn_eps;
    Ok(Part::new(program(&c), move |g| {
        Ok((weights(&root, eps, None, g)?, Pins::default()))
    }))
}

tessera_bundle_core::arch!("vae", [Spot::Class("AutoencoderKLFlux2")], part: part);

pub struct Decoder {
    pub config: Config,
    pub graph: Graph,
    pub weights: Vec<Weight>,
    /// Pixels a side at each level, square callers only.
    pub sides: Vec<u64>,
    /// `[h, w]` at each level, latent first.
    pub sizes: Vec<[u64; 2]>,
}

pub struct Encoder {
    pub config: Config,
    pub graph: Graph,
    pub weights: Vec<Weight>,
    /// `[h, w]` at each level, RGB image first.
    pub sizes: Vec<[u64; 2]>,
}

/// `[out, in, k, k]` kernels as `[out, k, k, in]`.
fn taps(v: &[f32], shape: &[usize]) -> Vec<f32> {
    let [out, cin, kh, kw] = shape[..] else {
        return v.to_vec();
    };
    let mut t = vec![0.0; v.len()];
    for o in 0..out {
        for c in 0..cin {
            for k in 0..kh * kw {
                t[(o * kh * kw + k) * cin + c] = v[(o * cin + c) * kh * kw + k];
            }
        }
    }
    t
}

/// Square `dir/vae` decoder, `side` tokens a side, `seqs` per launch.
pub fn decoder(dir: &Path, sizes: [u64; 2], overrides: &Overrides) -> Result<Decoder> {
    let [side, seqs] = sizes;
    rect_decoder(
        dir,
        [side, side],
        seqs,
        PatchOrder::ChannelFirst,
        None,
        overrides,
    )
}

/// Rectangular `dir/vae` decoder with optional custom latent norm vectors.
pub fn rect_decoder(
    dir: &Path,
    grid: [u64; 2],
    seqs: u64,
    order: PatchOrder,
    norm: Option<(&[f32], &[f32])>,
    overrides: &Overrides,
) -> Result<Decoder> {
    let config = rect_config(dir, grid, seqs, order, overrides)?;
    let graph = program(&config);
    let weights = weights(dir, config.bn_eps, norm, &graph)?;
    let sides = config.sides();
    let sizes = config.sizes();
    Ok(Decoder {
        config,
        graph,
        weights,
        sides,
        sizes,
    })
}

/// Rectangular `dir/vae` encoder for `[lat_h, lat_w]` latent pixels.
pub fn encoder(dir: &Path, latent: [u64; 2], seqs: u64, overrides: &Overrides) -> Result<Encoder> {
    const FILE: &str = "vae/config.json";
    let config = overrides.read(FILE, Some(&dir.join(FILE)), |k| {
        Config::read_encode(k, latent, seqs)
    })?;
    let graph = encode_program(&config);
    let weights = weights(dir, config.bn_eps, None, &graph)?;
    let sizes = config.enc_sizes();
    Ok(Encoder {
        config,
        graph,
        weights,
        sizes,
    })
}

/// The square decoder `dir/vae/config.json` describes.
pub fn config(dir: &Path, [side, seqs]: [u64; 2], overrides: &Overrides) -> Result<Config> {
    rect_config(dir, [side, side], seqs, PatchOrder::ChannelFirst, overrides)
}

/// Rectangular decoder config from `dir/vae/config.json`.
fn rect_config(
    dir: &Path,
    grid: [u64; 2],
    seqs: u64,
    order: PatchOrder,
    overrides: &Overrides,
) -> Result<Config> {
    const FILE: &str = "vae/config.json";
    overrides.read(FILE, Some(&dir.join(FILE)), |k| {
        Config::read_rect(k, grid, order, seqs)
    })
}

/// Weights `graph` reads from `dir/vae`, with optional `(mean, std)` override.
pub fn weights(
    dir: &Path,
    bn_eps: f32,
    norm: Option<(&[f32], &[f32])>,
    graph: &Graph,
) -> Result<Vec<Weight>> {
    let file = File::open(&dir.join("vae/diffusion_pytorch_model.safetensors"))?;
    let find = |p: &[PathSeg]| {
        let name = PathSeg::dotted(p);
        let v = match name.as_str() {
            "bn.running_mean" if norm.is_some() => norm?.0.to_vec(),
            "bn.std" if norm.is_some() => norm?.1.to_vec(),
            "bn.std" => (file.floats("bn.running_var").ok()?.iter())
                .map(|v| (v + bn_eps).sqrt())
                .collect(),
            _ => taps(&file.floats(&name).ok()?, file.shape(&name)?),
        };
        Some(Tensor::f32(vec![v.len()], v))
    };
    let weights = bind(graph, find)?;
    Ok(weights.into_iter().map(Weight::Floats).collect())
}
