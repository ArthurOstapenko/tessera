//! `image`: pictures from a prompt, as PNG files.

use super::{Run, Sink, Task, Usage};
use crate::Error;
use crate::api::{ImageRequest, MaskMode, Model, seed_text};
use crate::png;
use std::path::PathBuf;

/// Make PNG pictures from a prompt.
#[derive(Task)]
#[task(kind = "image", example = "draw two pictures of a red bicycle")]
pub struct Image {
    /// The subject of the pictures.
    #[arg(positional, min = 1, max = 500, example = "a red bicycle")]
    pub prompt: String,
    /// How many pictures to make.
    #[arg(value = "<k>", min = 1, max = 8, example = 2)]
    pub n: Option<usize>,
    /// The seed that repeats pictures. -1 picks a fresh one.
    #[arg(value = "<s>", cli_only)]
    pub seed: Option<String>,
    /// Pixels a side, and the largest size the load plans.
    #[arg(flag = "--image-size", value = "<px>", load, cli_only)]
    pub size: Option<usize>,
    /// Output image width in pixels for rectangular pipelines.
    #[arg(flag = "--width", value = "<px>", cli_only)]
    pub width: Option<usize>,
    /// Output image height in pixels for rectangular pipelines.
    #[arg(flag = "--height", value = "<px>", cli_only)]
    pub height: Option<usize>,
    /// Reference image path(s) for image-to-image editing.
    #[arg(flag = "--ref", value = "<path>", cli_only)]
    pub refs: Vec<PathBuf>,
    /// Snapback mask: transparent (OpenAI), else bright, pixels mark changes.
    #[arg(flag = "--mask", value = "<path>", cli_only)]
    pub mask: Option<PathBuf>,
    /// Optional alternate reference image path for snapback change detection.
    #[arg(flag = "--change-ref", value = "<path>", cli_only)]
    pub change_ref: Option<PathBuf>,
    /// Flags the image pipelines own, passed to the load.
    #[arg(extra)]
    pub pipeline: Vec<String>,
    /// Return the expanded prompt without rendering.
    #[arg(flag = "--expand-only", cli_only)]
    pub expand_only: bool,
    /// Keep the full reference grid.
    #[arg(flag = "--exact-grid", cli_only)]
    pub exact_grid: bool,
    /// Mask interpretation: auto, luma or strict alpha.
    #[arg(flag = "--mask-mode", value = "<mode>", cli_only)]
    pub mask_mode: Option<String>,
    /// Named adapters as a JSON list.
    #[arg(flag = "--loras", value = "<json>", cli_only)]
    pub loras: Option<String>,
    /// Adapter execution policy.
    #[arg(flag = "--lora-mode", value = "<mode>", cli_only)]
    pub lora_mode: Option<String>,
    /// Euler time boundaries as a JSON list.
    #[arg(flag = "--times", value = "<json>", cli_only)]
    pub times: Option<String>,
    /// Negative text. Needs a --guidance other than 1.
    #[arg(flag = "--negative-prompt", value = "<text>", cli_only)]
    pub negative_prompt: Option<String>,
    /// The PNG path. More pictures add a number to it.
    #[arg(flag = "-o", value = "<path>", cli_only)]
    pub out: Option<PathBuf>,
}

/// Where picture `i` of `n` goes.
pub fn path(out: &Option<PathBuf>, seed: u64, i: usize, n: usize) -> PathBuf {
    let Some(out) = out else {
        let suffix = if n > 1 {
            format!("-{}", i + 1)
        } else {
            String::new()
        };
        return format!("image-{seed}{suffix}.png").into();
    };
    if n == 1 {
        return out.clone();
    }
    let stem = out.file_stem().unwrap_or_default().to_string_lossy();
    out.with_file_name(format!("{stem}-{}.png", i + 1))
}

impl Run<&Model> for Image {
    fn run(self, model: &Model, sink: &mut dyn Sink) -> Result<(), Error> {
        let (prompt, n) = (self.prompt.trim(), self.n.unwrap_or(1));
        if prompt.is_empty() || n == 0 {
            return Err(Usage("image needs a prompt and an --n above 0".into()).into());
        }
        if self.times.is_some()
            && self
                .pipeline
                .iter()
                .any(|flag| matches!(flag.as_str(), "--steps" | "--mu" | "--alpha" | "--std"))
        {
            return Err(Usage("--times conflicts with sampler flags".into()).into());
        }
        let image = model.image.as_ref();
        let image = image.ok_or("the model cannot make pictures")?;
        if !image.supports_edits() && (self.mask.is_some() || self.change_ref.is_some()) {
            return Err(Usage("mask and change-ref require an editing model".into()).into());
        }
        if !image.supports_rect() && (self.loras.is_some() || self.lora_mode.is_some()) {
            return Err(Usage("these flags need an adapter catalog".into()).into());
        }
        let sizes = image.sizes();
        let seed = seed_text(self.seed.as_deref().unwrap_or("-1")).map_err(Usage)?;
        let read_file = |p: &PathBuf| -> Result<Vec<u8>, Error> {
            std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()).into())
        };
        let pictures = if image.supports_rect()
            || self.width.is_some()
            || self.height.is_some()
            || !self.refs.is_empty()
            || self.mask.is_some()
            || self.change_ref.is_some()
            || self.expand_only
            || self.exact_grid
            || self.mask_mode.is_some()
            || self.times.is_some()
            || self.negative_prompt.is_some()
        {
            let target_size = match (self.width, self.height, self.size) {
                (Some(w), Some(h), _) => Some((w, h)),
                (Some(_), None, _) | (None, Some(_), _) => {
                    return Err(Usage("pass both --width and --height, or neither".into()).into());
                }
                (None, None, _) if !self.refs.is_empty() => None,
                (None, None, Some(s)) => Some((s, s)),
                (None, None, None) => Some((sizes.default, sizes.default)),
            };
            let references = self
                .refs
                .iter()
                .map(read_file)
                .collect::<Result<Vec<_>, _>>()?;
            let mask = self.mask.as_ref().map(read_file).transpose()?;
            let change_reference = self.change_ref.as_ref().map(read_file).transpose()?;
            let mask_mode = match self.mask_mode.as_deref() {
                None | Some("auto") => MaskMode::Auto,
                Some("luma") => MaskMode::Luma,
                Some("strict") => MaskMode::Strict,
                Some(m) => return Err(Usage(format!("unknown --mask-mode {m}")).into()),
            };
            let req = ImageRequest {
                loras: self
                    .loras
                    .as_deref()
                    .map(serde_json::from_str)
                    .transpose()?
                    .unwrap_or_default(),
                lora_mode: self
                    .lora_mode
                    .map(|s| serde_json::from_value(s.into()))
                    .transpose()?
                    .unwrap_or_default(),
                mask_mode,
                exact_grid: self.exact_grid,
                times: self
                    .times
                    .as_deref()
                    .map(serde_json::from_str)
                    .transpose()?,
                prompt: prompt.to_string(),
                n,
                seed,
                size: target_size,
                references,
                negative_prompt: self.negative_prompt,
                mask,
                change_reference,
                ..ImageRequest::default()
            };
            if self.expand_only {
                for revision in image.expand(&req)? {
                    sink.record(serde_json::to_value(revision)?);
                }
                return Ok(());
            }
            if !image.supports_rect()
                && (req.exact_grid || req.times.is_some() || self.mask_mode.is_some())
            {
                return Err(Usage("these flags need a rectangular image model".into()).into());
            }
            image.generate_request(&req)?
        } else {
            let size = sizes.square(self.size.unwrap_or(sizes.default))?;
            image.generate(prompt, n, seed, size)?
        };
        for (i, picture) in pictures.iter().enumerate() {
            let to = path(&self.out, seed, i, n);
            let wrote = std::fs::write(&to, png::encode(picture)?);
            wrote.map_err(|e| format!("{}: {e}", to.display()))?;
            sink.file(&to);
        }
        Ok(())
    }
}
