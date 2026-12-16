//! `image`: pictures from prompts, as PNG, JPEG or WebP files.

#[cfg(test)]
mod image_test;

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use tessera_image::fields::{DEFAULT_COMPRESSION, Prompts, format_named, seed_text};
use tessera_image::ideogram::{Extras, MaskMode};
use tessera_tasks::Error;
use tessera_tasks::api::{ImageRequest, Model, Painted};
use tessera_tasks::png::{Format, encode_as, encode_tagged};
use tessera_tasks::task::{Run, Sink, Task, Usage};

/// Make pictures from a prompt, or from many.
#[derive(Task)]
#[task(kind = "image", example = "draw two pictures of a red bicycle")]
pub struct Image {
    /// The subject of the pictures.
    #[arg(positional, min = 1, max = 500, example = "a red bicycle")]
    pub prompt: String,
    /// More prompts, a line each: blank skips, `{` starts JSON.
    #[arg(flag = "--prompt-file", value = "<path>", cli_only)]
    pub prompt_file: Option<PathBuf>,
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
    /// JPEG quality 0 to 100, as output_compression: default 100.
    #[arg(flag = "--compression", value = "<0-100>", cli_only)]
    pub compression: Option<u64>,
    /// A .png, .jpg, .jpeg or .webp file. Batches add numbers.
    #[arg(flag = "-o", value = "<path>", cli_only)]
    pub out: Option<PathBuf>,
}

/// Where picture `i` of `n` goes, as `format`.
pub fn path(out: &Option<PathBuf>, seed: u64, (i, n): (usize, usize), format: Format) -> PathBuf {
    let suffix = match n {
        1 => String::new(),
        _ => format!("-{}", i + 1),
    };
    let Some(out) = out else {
        return format!("image-{seed}{suffix}.{}", format.name()).into();
    };
    let (stem, ext) = (out.file_stem().unwrap_or_default(), out.extension());
    let ext = ext.map(|e| format!(".{}", e.to_string_lossy()));
    out.with_file_name(format!(
        "{}{suffix}{}",
        stem.to_string_lossy(),
        ext.unwrap_or_default()
    ))
}

/// The file format of `-o` and `--compression`.
fn file_format(out: Option<&Path>, compression: Option<u64>) -> Result<Format, Usage> {
    let ext = out.map(|o| {
        o.extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
    });
    let name = match ext.as_ref().map(Option::as_deref) {
        None | Some(Some("png")) => "png",
        Some(Some("jpg" | "jpeg")) => "jpeg",
        Some(Some("webp")) => "webp",
        Some(_) => return Err(Usage("-o needs a .png, .jpg, .jpeg or .webp file".into())),
    };
    let named = format_named(name, compression.unwrap_or(DEFAULT_COMPRESSION));
    named.map_err(|(message, _)| Usage(message.replace("`output_compression`", "--compression")))
}

/// The prompts of the run: the words, then `--prompt-file` lines.
fn prompts(first: &str, file: Option<&Path>) -> Result<Vec<String>, Error> {
    let mut all = vec![first.trim().to_string()];
    let Some(file) = file else {
        return Ok(all);
    };
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    for (k, line) in text.lines().enumerate() {
        let line = line.trim();
        let at = || format!("{} line {}", file.display(), k + 1);
        if line.starts_with('{') {
            let caption: Prompts =
                serde_json::from_str(line).map_err(|e| format!("{}: {e}", at()))?;
            all.extend(caption.list().map_err(|e| format!("{}: {e}", at()))?);
        } else if !line.is_empty() {
            all.push(line.to_string());
        }
    }
    Ok(all)
}

/// The steps of `--steps` among the pipeline flags.
fn steps_flag(flags: &[String]) -> Result<Option<usize>, Usage> {
    let Some(at) = flags.iter().position(|f| f == "--steps") else {
        return Ok(None);
    };
    let value = flags.get(at + 1).and_then(|v| v.parse().ok());
    value
        .map(Some)
        .ok_or_else(|| Usage("--steps takes a count".into()))
}

/// PNG text of one picture: prompt, caption, seed, render.
fn tags(prompt: &str, painted: &Painted, seed: u64) -> Vec<(&'static str, String)> {
    let mut tags = vec![("prompt", prompt.to_string()), ("seed", seed.to_string())];
    for (tag, key) in [("caption", "revised_prompt"), ("brief", "brief")] {
        if let Some(Value::String(text)) = painted.info.get(key) {
            tags.push((tag, text.clone()));
        }
    }
    if let Some(render) = painted.info.get("render") {
        tags.push(("render", render.to_string()));
    }
    tags
}

impl Run<&Model> for Image {
    fn run(self, model: &Model, sink: &mut dyn Sink) -> Result<(), Error> {
        let n = self.n.unwrap_or(1);
        let all = prompts(&self.prompt, self.prompt_file.as_deref())?;
        if all.iter().any(String::is_empty) || n == 0 {
            return Err(Usage("image needs a prompt and an --n above 0".into()).into());
        }
        let format = file_format(self.out.as_deref(), self.compression)?;
        let conflicts = ["--mu", "--alpha", "--std"];
        if self.times.is_some()
            && self
                .pipeline
                .iter()
                .any(|f| conflicts.contains(&f.as_str()))
        {
            return Err(Usage("--times conflicts with --mu, --alpha and --std".into()).into());
        }
        let image = model.image.as_ref();
        let image = image.ok_or("the model cannot make pictures")?;
        if !image.supports_edits() && (self.mask.is_some() || self.change_ref.is_some()) {
            return Err(Usage("mask and change-ref require an editing model".into()).into());
        }
        if !image.takes_requests() && (self.loras.is_some() || self.lora_mode.is_some()) {
            return Err(Usage("these flags need an adapter catalog".into()).into());
        }
        let sizes = image.sizes();
        let seed = seed_text(self.seed.as_deref().unwrap_or("-1")).map_err(Usage)?;
        let read_file = |p: &PathBuf| -> Result<Vec<u8>, Error> {
            std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()).into())
        };
        let rect = image.takes_requests()
            || self.width.is_some()
            || self.height.is_some()
            || !self.refs.is_empty()
            || self.mask.is_some()
            || self.change_ref.is_some()
            || self.expand_only
            || self.exact_grid
            || self.mask_mode.is_some()
            || self.times.is_some()
            || self.negative_prompt.is_some();
        let mut req = ImageRequest {
            n,
            seed,
            format,
            ..ImageRequest::default()
        };
        if rect {
            req.size = match (self.width, self.height, self.size) {
                (Some(w), Some(h), _) => Some((w, h)),
                (Some(_), None, _) | (None, Some(_), _) => {
                    return Err(Usage("pass both --width and --height, or neither".into()).into());
                }
                (None, None, _) if !self.refs.is_empty() => None,
                (None, None, Some(s)) => Some((s, s)),
                (None, None, None) => Some((sizes.default, sizes.default)),
            };
            req.references = self.refs.iter().map(read_file).collect::<Result<_, _>>()?;
            req.mask = self.mask.as_ref().map(read_file).transpose()?;
            let change = self.change_ref.as_ref().map(read_file).transpose()?;
            let mask_mode = match self.mask_mode.as_deref() {
                None => None,
                Some("auto") => Some(MaskMode::Auto),
                Some("luma") => Some(MaskMode::Luma),
                Some("strict") => Some(MaskMode::Strict),
                Some(m) => return Err(Usage(format!("unknown --mask-mode {m}")).into()),
            };
            let loras = self
                .loras
                .as_deref()
                .map(serde_json::from_str)
                .transpose()?;
            let mode = self.lora_mode.map(|s| serde_json::from_value(s.into()));
            let x = Extras {
                loras: loras.unwrap_or_default(),
                lora_mode: mode.transpose()?.unwrap_or_default(),
                times: self
                    .times
                    .as_deref()
                    .map(serde_json::from_str)
                    .transpose()?,
                exact_grid: self.exact_grid.then_some(true),
                mask_mode,
                ..Extras::default()
            };
            // As over HTTP: `times` checks against `steps`.
            if x.times.is_some() {
                req.steps = steps_flag(&self.pipeline)?;
            }
            req.negative_prompt = self.negative_prompt;
            if !image.takes_requests()
                && (self.exact_grid || x.times.is_some() || self.mask_mode.is_some())
            {
                let why = "these flags need a model that takes full image requests";
                return Err(Usage(why.into()).into());
            }
            req.extras = x.into_extras(change.as_deref())?;
        }
        let total = all.len() * n;
        for (k, prompt) in all.iter().enumerate() {
            // Seeds as in one batch request: `seed + k * n`.
            req.prompt.clone_from(prompt);
            req.seed = seed.wrapping_add((k * n) as u64);
            if self.expand_only {
                for revision in tessera_image::http::expand(image.as_ref(), &req)? {
                    sink.record(serde_json::to_value(revision)?);
                }
                continue;
            }
            let pictures = match rect {
                true => image.generate_painted(&req)?,
                false => {
                    let side = sizes.square(self.size.unwrap_or(sizes.default))?;
                    let made = image.generate(prompt, n, req.seed, [side, side])?;
                    made.into_iter().map(Painted::from).collect()
                }
            };
            for (i, painted) in pictures.iter().enumerate() {
                let own = req.seed.wrapping_add(i as u64);
                let own = match painted.info.get("seed") {
                    Some(seed) => seed.as_u64().ok_or("a picture seed is not an integer")?,
                    None => own,
                };
                let to = path(&self.out, seed, (k * n + i, total), format);
                let file = match format {
                    Format::Png => {
                        let tags = tags(prompt, painted, own);
                        let tags: Vec<_> = tags.iter().map(|(k, v)| (*k, v.as_str())).collect();
                        encode_tagged(&painted.image, &tags)?
                    }
                    _ => encode_as(&painted.image, format)?,
                };
                let wrote = std::fs::write(&to, file);
                wrote.map_err(|e| format!("{}: {e}", to.display()))?;
                sink.record(report(&to, own, painted));
                sink.file(&to);
            }
        }
        Ok(())
    }
}

/// One picture's line: its file, seed, caption and render.
fn report(to: &Path, seed: u64, painted: &Painted) -> Value {
    let mut out = json!({"path": to.display().to_string(), "seed": seed});
    for key in ["revised_prompt", "brief", "render"] {
        if let Some(value) = painted.info.get(key) {
            out[key] = value.clone();
        }
    }
    out
}
