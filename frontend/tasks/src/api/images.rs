//! Image requests and results.
use super::{Error, Image, Refused, Sizes, fresh};
use serde_json::Value;

/// How an edit mask affects the final picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskMode {
    #[default]
    Auto,
    Luma,
    Strict,
}

/// The expansion of one prompt, before painting.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Revision {
    pub revised_prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brief: Option<String>,
    pub seed: u64,
}

/// The Magic Prompt outcome for the prompt of one picture.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MagicStatus {
    /// The picture follows the caption in `revised_prompt`.
    Expanded,
    /// The picture follows the prompt as written, for `reason`.
    Skipped { reason: String },
}

/// The grids and seed used for one rendered picture.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct RenderInfo {
    pub seed: u64,
    pub generator: &'static str,
    pub generated: (usize, usize),
    /// The returned size: `generated`, resized when they differ.
    pub output: (usize, usize),
    /// The linear factor of that resize, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upscale: Option<f64>,
    pub references: Vec<(usize, usize)>,
    /// Caption tokens the transformer read.
    pub text_tokens: usize,
    pub snapback: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapters: Option<tessera_overlay::adapters::Receipt>,
    /// Absent when the request did not use Magic Prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub magic_prompt: Option<MagicStatus>,
    /// The Euler steps ran on the device, under `--device-euler`.
    pub device_euler: bool,
    /// Absent when the request had no mask.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<MaskUse>,
}

/// How an edit mask shaped the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskUse {
    /// Transparent pixels change. Each other pixel is the reference pixel.
    KeepOutside,
    /// Bright pixels join the changes that snapback keeps.
    ChangeMap,
    /// Alpha composites the picture over the reference.
    Composite,
}

/// Rectangular image generation or edit request.
#[derive(Clone, Debug, Default)]
pub struct ImageRequest {
    pub prompt: String,
    pub loras: Vec<tessera_overlay::adapters::Choice>,
    pub lora_mode: tessera_overlay::adapters::Policy,
    pub n: usize,
    pub seed: u64,
    /// The file format the pictures go back in.
    pub format: crate::png::Format,
    /// The answer comes as events, not one body.
    pub stream: bool,
    /// Pictures shown while each one paints, before the final one.
    pub partials: usize,
    /// Target `(width, height)` in pixels, or `None` for model default.
    pub size: Option<(usize, usize)>,
    /// Encoded reference image bytes for image-to-image editing.
    pub references: Vec<Vec<u8>>,
    /// More batch prompts, each with its own references.
    pub batch: Vec<(String, Vec<Vec<u8>>)>,
    /// Snapback only: transparent (OpenAI), else bright, pixels mark changes.
    pub mask: Option<Vec<u8>>,
    pub mask_mode: MaskMode,
    /// Reject protected transparency instead of flattening it.
    pub opaque: bool,
    /// Refuse automatic downscaling below the model grid.
    pub exact_grid: bool,
    /// Explicit ascending Euler boundaries, including both endpoints.
    pub times: Option<Vec<f32>>,
    /// Optional alternate change-detection reference image for snapback.
    pub change_reference: Option<Vec<u8>>,
    pub magic_prompt: Option<bool>,
    pub snapback: Option<bool>,
    pub steps: Option<usize>,
    pub mu: Option<f64>,
    pub std: Option<f64>,
    pub alpha: Option<f64>,
    pub guidance: Option<f32>,
    /// Text used by the independent CFG pass.
    pub negative_prompt: Option<String>,
    pub verify_caption: Option<bool>,
}

/// A request seed. -1 or none picks a fresh one.
pub fn seed(given: Option<&Value>) -> Result<u64, String> {
    match given {
        None | Some(Value::Null) => Ok(u64::from(fresh())),
        Some(v) if v.as_i64() == Some(-1) => Ok(u64::from(fresh())),
        Some(v) => v.as_u64().ok_or_else(wrong_seed),
    }
}

/// [`seed`] from form or flag text.
pub fn seed_text(text: &str) -> Result<u64, String> {
    match text.trim() {
        "-1" => seed(None),
        text => text.parse().map_err(|_| wrong_seed()),
    }
}

fn wrong_seed() -> String {
    let most = u64::MAX;
    format!("`seed` must be an integer from 0 to {most}, or -1 for a random seed")
}

/// One prompt, or a batch, in a JSON image request.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(transparent)]
pub struct Prompts(Value);

impl Prompts {
    /// The prompts in order. A batch must not be empty.
    pub fn list(self) -> Result<Vec<String>, String> {
        let one = |prompt: Value| match prompt {
            Value::String(text) => Ok(text),
            // As the reference writes captions: compact, in key order.
            caption @ Value::Object(_) => Ok(caption.to_string()),
            _ => Err("`prompt` takes text or a JSON caption object, or a list of those"),
        };
        match self.0 {
            Value::Array(all) if all.is_empty() => Err("`prompt` list is empty".into()),
            Value::Array(all) => all.into_iter().map(|p| Ok(one(p)?)).collect(),
            prompt => Ok(vec![one(prompt)?]),
        }
    }
}

/// A picture and the Magic Prompt rewrite of its prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct Painted {
    pub image: Image,
    pub render: Option<RenderInfo>,
    /// The caption the model read, when Magic Prompt wrote one.
    pub caption: Option<String>,
    /// The text-to-image brief the caption came from.
    pub brief: Option<String>,
}

impl From<Image> for Painted {
    fn from(image: Image) -> Self {
        Self {
            image,
            render: None,
            caption: None,
            brief: None,
        }
    }
}

/// Results with their memory reservation, held through serialization.
pub type ReservedImages = (Vec<Painted>, Box<dyn Send>);

/// A picture a streamed request makes, by answer index.
pub enum Shown {
    /// Partial picture `index` of picture `of`, so far.
    Partial {
        of: usize,
        index: usize,
        image: Image,
    },
    /// Picture `of`, finished, before the whole request ends.
    Final { of: usize, painted: Box<Painted> },
}

/// A queued request that runs on its caller's thread.
pub trait Started: Send {
    /// Paints, giving each picture to `shown` as it comes.
    fn run(self: Box<Self>, shown: Box<dyn FnMut(Shown) + Send>) -> Result<ReservedImages, Error>;
}

/// Prompts to pictures. Calls can block.
pub trait GenerateImage: Send + Sync {
    /// Whether this painter can still serve requests.
    fn available(&self) -> bool {
        true
    }

    /// Lists, warms or evicts registered image adapters.
    fn adapters(&self, _: tessera_overlay::adapters::Command) -> Result<serde_json::Value, Error> {
        Err(Refused(
            "this model does not support adapter selection".into(),
            "loras",
        )
        .into())
    }

    fn sizes(&self) -> Sizes;
    /// `n` pictures of `[width, height]` pixels, repeatable from `seed`.
    fn generate(
        &self,
        prompt: &str,
        n: usize,
        seed: u64,
        size: [usize; 2],
    ) -> Result<Vec<Image>, Error>;

    /// Whether this painter reads all of an [`ImageRequest`].
    // Else only the prompt, count, seed and size.
    fn takes_requests(&self) -> bool {
        false
    }

    /// Whether this painter supports image-to-image reference edits.
    fn supports_edits(&self) -> bool {
        false
    }

    /// Rewrites prompts without sampling pictures.
    fn expand(&self, _: &ImageRequest) -> Result<Vec<Revision>, Error> {
        Err(Refused("this model cannot expand prompts".into(), "expand_only").into())
    }

    /// [`Self::generate_request`], with the caption Magic Prompt wrote for each picture.
    fn generate_painted(&self, req: &ImageRequest) -> Result<Vec<Painted>, Error> {
        let images = self.generate_request(req)?;
        Ok(images.into_iter().map(Painted::from).collect())
    }

    fn reserved_images(&self, req: &ImageRequest) -> Result<ReservedImages, Error> {
        Ok((self.generate_painted(req)?, Box::new(())))
    }

    /// Checks and queues `req` to run as a stream.
    fn start(&self, _: &ImageRequest) -> Result<Box<dyn Started>, Error> {
        Err(Refused("this model cannot stream pictures".into(), "stream").into())
    }

    /// Generates or edits images from a full `ImageRequest`.
    fn generate_request(&self, req: &ImageRequest) -> Result<Vec<Image>, Error> {
        let refuse = |why: &str, field| Err(Refused(why.into(), field).into());
        if !req.loras.is_empty() || req.lora_mode != Default::default() {
            return refuse("this model does not support adapters", "loras");
        }
        if req.negative_prompt.is_some() {
            return refuse(
                "this model does not support negative prompts",
                "negative_prompt",
            );
        }
        if !req.references.is_empty() || req.mask.is_some() || req.change_reference.is_some() {
            return refuse(
                "this image model does not support reference image edits",
                "image",
            );
        }
        if !req.batch.is_empty() {
            return refuse("this image model takes one prompt", "prompt");
        }
        let s = self.sizes();
        let (w, h) = req.size.unwrap_or((s.default, s.default));
        let size = s.check(w, h).map_err(|why| Refused(why, "size"))?;
        self.generate(&req.prompt, req.n, req.seed, size)
    }
}
