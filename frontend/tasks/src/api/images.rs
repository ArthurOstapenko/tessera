//! Image requests and results.
use super::{Error, Image, Refused, Sizes, fresh};
use serde_json::{Map, Value};
use std::any::Any;

/// Rectangular image generation or edit request.
#[derive(Clone, Debug, Default)]
pub struct ImageRequest {
    pub prompt: String,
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
    /// Transparent (OpenAI), else bright, pixels mark changes.
    pub mask: Option<Vec<u8>>,
    /// Reject protected transparency instead of flattening it.
    pub opaque: bool,
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    /// Text used by the independent CFG pass.
    pub negative_prompt: Option<String>,
    /// Fields that one painter reads. It parses them itself.
    pub extras: Map<String, Value>,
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

/// A picture and what its painter reports with it.
#[derive(Clone, Debug, PartialEq)]
pub struct Painted {
    pub image: Image,
    /// Answer fields beside the picture, such as its seed.
    pub info: Map<String, Value>,
}

impl From<Image> for Painted {
    fn from(image: Image) -> Self {
        let info = Map::new();
        Self { image, info }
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

    /// The painter itself, for the crate that knows its type.
    fn any(&self) -> Option<&dyn Any> {
        None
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
        if let Some(field) = req.extras.keys().next() {
            return Err(format!("this model does not read `{field}`").into());
        }
        if req.negative_prompt.is_some() {
            let why = "this model does not support negative prompts";
            return refuse(why, "negative_prompt");
        }
        if !req.references.is_empty() || req.mask.is_some() {
            let why = "this image model does not support reference image edits";
            return refuse(why, "image");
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
