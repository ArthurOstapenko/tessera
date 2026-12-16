//! Image request checks, from fields and image headers.

use super::MaskMode;
use super::step::{COND_BUCKET, modulation_rows};
use crate::ideogram::magic::{
    LocalContext, REFERENCE_MAX_SIDE_PX, Rewriter, control_token, lowest_terms_aspect,
    thumb::thumbnail_size,
};
use crate::ideogram::pipeline::IdeogramOptions;
use crate::ideogram::queue::{Memory, units};
use crate::ideogram::schedule::{
    LogitNormalSchedule, MAX_TEXT_TOKENS, PIXELS_PER_OUTPUT_TOKEN, PIXELS_PER_REF_TOKEN,
    check_references, fitted_reference, resolve_sizes, snap_reference_size,
};
use crate::ideogram::verifier::CaptionVerifier;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};
use tessera_engine::codec::image_size;
use tessera_engine::ideogram46::{Config, IN_CHANNELS, REF_CHANNELS};
use tessera_engine::vae::TAPS;
use tessera_overlay::adapters::{Choice, Policy};
use tessera_tasks::Error;
use tessera_tasks::api::{ImageRequest, Refused};
use tessera_tasks::png::Format;
use tessera_tokenize::hf::Hf;

/// Ideogram fields of an image request, kept in its `extras`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Extras {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<Choice>,
    #[serde(default, skip_serializing_if = "unset")]
    pub lora_mode: Policy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub times: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exact_grid: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask_mode: Option<MaskMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub magic_prompt: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapback: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mu: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub std: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_caption: Option<bool>,
}

fn unset<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

impl Extras {
    /// These fields and Snapback's change reference, as request extras.
    pub fn into_extras(self, change_reference: Option<&[u8]>) -> Result<Map<String, Value>, Error> {
        // JSON writes infinities as null.
        let times = self.times.iter().flatten();
        if times.copied().any(|t| !t.is_finite()) {
            return Err(invalid("`times` must be finite numbers".into(), "times"));
        }
        for c in &self.loras {
            if !c.scale.is_finite() || c.blocks.iter().any(|b| !b.scale.is_finite()) {
                let why = format!("LoRA `{}` needs finite scales", c.name);
                return Err(invalid(why, "loras"));
            }
        }
        let Value::Object(mut map) = serde_json::to_value(self)? else {
            return Err("image request fields are not an object".into());
        };
        if let Some(bytes) = change_reference {
            map.insert(
                "change_reference".into(),
                tessera_http::base64(bytes).into(),
            );
        }
        Ok(map)
    }
}

/// The change reference's base64 text, decoded.
pub(crate) fn change_reference(text: Option<&str>) -> Result<Option<Vec<u8>>, Error> {
    let decode = |t| tessera_http::base64_decode(t).map_err(|e| format!("`change_reference`: {e}"));
    let bytes = text.map(decode).transpose();
    bytes.map_err(|why| invalid(why, "change_reference"))
}

/// An image request with its Ideogram fields read.
pub(crate) struct Request<'a> {
    base: &'a ImageRequest,
    pub(crate) knobs: Extras,
    /// `knobs.mask_mode`, or auto when the request has none.
    pub(crate) mask_mode: MaskMode,
    /// Base64 text, decoded where it is read.
    pub(crate) change_reference: Option<&'a str>,
}

impl Deref for Request<'_> {
    type Target = ImageRequest;

    fn deref(&self) -> &ImageRequest {
        self.base
    }
}

impl<'a> Request<'a> {
    /// Reads `base.extras`, which must hold only [`Extras`] fields.
    pub(crate) fn read(base: &'a ImageRequest) -> Result<Self, Error> {
        let change_reference = match base.extras.get("change_reference") {
            None => None,
            Some(Value::String(text)) => Some(text.as_str()),
            Some(_) => {
                let why = "`change_reference` extras are not base64 text";
                return Err(invalid(why.into(), "change_reference"));
            }
        };
        let fields = base.extras.iter().filter(|(k, _)| *k != "change_reference");
        let given = Value::Object(fields.map(|(k, v)| (k.clone(), v.clone())).collect());
        let unread = |why: String| invalid(format!("image request fields: {why}"), "extras");
        let knobs: Extras =
            serde_json::from_value(given.clone()).map_err(|e| unread(e.to_string()))?;
        if serde_json::to_value(&knobs)? != given {
            return Err(unread(format!("fields past Ideogram's in {given}")));
        }
        let mask_mode = knobs.mask_mode.unwrap_or_default();
        Ok(Self {
            base,
            knobs,
            mask_mode,
            change_reference,
        })
    }
}

/// Server settings for request checks, fixed when the pipeline opens.
#[derive(Clone)]
pub(crate) struct Rules {
    pub(crate) opts: IdeogramOptions,
    /// Output image tokens the transformer plans for.
    pub(crate) max_img: usize,
    magic_failure: Arc<OnceLock<&'static str>>,
    pub(crate) tokenizer: Arc<Hf>,
    pub(super) local: Option<Arc<LocalContext>>,
    /// The `--magic-prompt-url` rewriter's bounds.
    pub(super) remote: Option<Arc<Rewriter>>,
    pub(super) catalog: Option<tessera_overlay::adapters::Catalog>,
    pub(super) vae_host: [u64; 2],
    /// Device bytes per stage, on a discrete card.
    pub(super) device: Option<Arc<super::pipeline::room::Device>>,
    hidden: usize,
    layers: usize,
    text_width: usize,
    /// Stages and the decoder load in turn, not together.
    offload: bool,
    specials: Vec<String>,
}

impl Rules {
    pub(crate) fn new(
        opts: IdeogramOptions,
        max_img: usize,
        magic: Result<(), &'static str>,
        tokenizer: Arc<Hf>,
    ) -> Self {
        let specials = tokenizer.specials();
        let magic_failure = Arc::new(OnceLock::new());
        if let Err(why) = magic {
            let _ = magic_failure.set(why);
        }
        Self {
            opts,
            max_img,
            magic_failure,
            tokenizer,
            local: None,
            remote: None,
            catalog: None,
            vae_host: [0; 2],
            device: None,
            hidden: 4608,
            layers: 34,
            text_width: 0,
            offload: false,
            specials,
        }
    }

    pub(super) fn dimensions(&mut self, config: &Config, offload: bool) {
        self.hidden = config.hidden as usize;
        self.layers = config.layers as usize;
        self.offload = offload;
        self.text_width = if offload {
            config.llm_features_dim as usize
        } else {
            0
        };
    }

    pub(crate) fn magic(&self) -> Result<(), &'static str> {
        self.magic_failure.get().map_or(Ok(()), |why| Err(*why))
    }

    pub(crate) fn disable_magic(&self, why: &'static str) {
        let _ = self.magic_failure.set(why);
    }
}

/// A checked request: sizes and settings, before any decode.
#[derive(Clone, Debug)]
pub(crate) struct Plan {
    /// The size the model generates.
    pub(crate) size: (usize, usize),
    /// The size outputs are resized to, when not `size`.
    pub(crate) exact_out: Option<(usize, usize)>,
    /// `size` is below the first references' own snapped size.
    pub(crate) fitted: bool,
    /// For each prompt, whether snapback restores its first reference.
    pub(crate) restores: Vec<bool>,
    pub(crate) steps: usize,
    pub(crate) sched: LogitNormalSchedule,
    pub(crate) guidance: f32,
    pub(crate) use_magic: bool,
    pub(crate) require_magic: bool,
    /// For each prompt, why Auto mode draws it as written.
    pub(crate) skips: Vec<Option<String>>,
    pub(crate) negative_ids: Option<Vec<u32>>,
    pub(crate) verify: bool,
    /// Planned work, in [`units`].
    pub(crate) units: f64,
    pub(super) grids: Vec<Vec<(usize, usize)>>,
    pub(super) bytes: Memory,
    pub(super) selection: Option<tessera_overlay::adapters::Selection>,
    /// The request field an overflow while sampling refuses, if any.
    pub(super) overflow: Option<&'static str>,
    pub(super) only: bool,
    pub(super) strict_mask: bool,
    pub(crate) mask_mode: MaskMode,
    /// Partial pictures each picture shows while it paints.
    pub(super) partials: usize,
}

impl Plan {
    fn reference_grids(&self, sizes: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut scale = None;
        let mut grids = Vec::with_capacity(sizes.len());
        for &(x, y) in sizes {
            let grid = if !self.fitted {
                snap_reference_size(x, y)
            } else if let Some(factor) = scale {
                fitted_reference(x, y, factor)
            } else {
                scale = Some(((self.size.0 * self.size.1) as f64 / (x * y) as f64).sqrt());
                self.size
            };
            grids.push(grid);
        }
        grids
    }

    pub(super) fn work(&self, text: usize, refs: usize) -> f64 {
        let rows = self.size.0 * self.size.1 / PIXELS_PER_OUTPUT_TOKEN.pow(2);
        let branch = |n: usize| units(rows + n.next_multiple_of(COND_BUCKET), self.steps, 1);
        let negative = self
            .negative_ids
            .as_ref()
            .map_or(0.0, |ids| branch(ids.len()));
        negative
            + if self.guidance == 0.0 {
                0.0
            } else {
                branch(text + refs)
            }
    }

    /// The size of every output image.
    pub(crate) fn out(&self) -> (usize, usize) {
        self.exact_out.unwrap_or(self.size)
    }

    /// Peak host buffers on a cold image worker.
    fn worker_bytes(&self, rules: &Rules, text: usize, refs: usize, largest: u64, n: usize) -> u64 {
        let float = size_of::<f32>() as u64;
        let pixels = (self.size.0 * self.size.1) as u64;
        let rows = pixels / PIXELS_PER_OUTPUT_TOKEN.pow(2) as u64;
        let guided = self.guidance != 0.;
        let refs = if guided { refs } else { 0 };
        let text = if guided { text } else { 0 };
        let neg = self.negative_ids.as_ref().map_or(0, Vec::len);
        let padded = |rows: usize| rows.next_multiple_of(COND_BUCKET) as u64;
        let (pos, neg_rows) = (padded(text + refs), padded(neg));
        let width = rules.hidden as u64 * float;
        let packed = refs as u64 * REF_CHANNELS * float;
        // Text features, both projections and their padded copies.
        let features = (text + neg) as u64 * rules.text_width as u64 * float;
        let conditions = (pos + neg_rows) * width;
        let project = features + packed + conditions + pos.max(neg_rows) * width;
        let metadata =
            (pos + neg_rows + rows * u64::from(pos > 0) + rows * u64::from(neg_rows > 0))
                * 5
                * size_of::<u32>() as u64;
        let latent = rows * IN_CHANNELS * float;
        let mods = width * (4 * rules.layers as u64 + 1) * modulation_rows(self.steps);
        let step = metadata + conditions + mods + latent * 3;
        // Largest lazy neighbour table and F32 image.
        let table = TAPS * size_of::<u32>() as u64;
        let encode = if guided {
            largest * (table + 3 * float) + packed
        } else {
            0
        };
        let batch = if rules.text_width > 0 { n as u64 } else { 1 };
        let decode =
            (conditions + metadata + pixels * table).saturating_add(latent.saturating_mul(batch));
        project.max(step).max(encode).max(decode)
    }
}

/// Each prompt of `req` with its encoded references.
pub(crate) fn prompts(req: &ImageRequest) -> Vec<(&str, &[Vec<u8>])> {
    let first = (req.prompt.as_str(), req.references.as_slice());
    let rest = (req.batch.iter()).map(|(p, refs)| (p.as_str(), refs.as_slice()));
    std::iter::once(first).chain(rest).collect()
}

fn invalid(message: String, field: &'static str) -> Error {
    Refused(message, field).into()
}

/// The DiT text ids of one caption, as `_tokenize` builds.
pub(crate) fn prompt_ids(tokenizer: &Hf, prompt: &str, has_refs: bool) -> Result<Vec<u32>, Error> {
    let mut text = format!("<|im_start|>user\n{prompt}<|im_end|>\n");
    if !has_refs {
        text.push_str("<|im_start|>assistant\n");
    }
    tokenizer.encode_special(&text)
}

/// How messages name prompt `k` of `count`.
pub(crate) fn named(k: usize, count: usize) -> String {
    match count {
        1 => "the prompt".into(),
        _ => format!("prompt[{k}]"),
    }
}

/// How messages name `what` of prompt `k` of `count`.
pub(crate) fn in_prompt(k: usize, count: usize, what: &str) -> String {
    match count {
        1 => what.into(),
        _ => format!("{} {what}", named(k, count)),
    }
}

/// `ids`, unless longer than the model reads.
fn within(ids: Vec<u32>, at: &str, magic: bool) -> Result<Vec<u32>, Error> {
    if ids.len() <= MAX_TEXT_TOKENS {
        return Ok(ids);
    }
    let over = format!(
        "{} tokens, above the {MAX_TEXT_TOKENS} the model reads",
        ids.len()
    );
    match magic {
        false => Err(invalid(format!("{at} has {over}"), "prompt")),
        true => Err(format!("Magic Prompt wrote {at} with {over}").into()),
    }
}

/// Caption ids, checked before painting. Items: `(text, refs, magic)`.
pub(crate) fn caption_ids(
    tokenizer: &Hf,
    captions: &[(&str, bool, bool)],
) -> Result<Vec<Vec<u32>>, Error> {
    let mut all = Vec::with_capacity(captions.len());
    for (k, &(caption, has_refs, magic)) in captions.iter().enumerate() {
        let ids = prompt_ids(tokenizer, caption, has_refs)?;
        all.push(within(ids, &named(k, captions.len()), magic)?);
    }
    Ok(all)
}

/// Checks one raw prompt: length, control tokens, JSON caption.
fn check_prompt(
    rules: &Rules,
    at: &str,
    prompt: &str,
    (refs, magic, verify): (bool, bool, bool),
) -> Result<usize, Error> {
    if let Some(token) = (rules.specials.iter()).find(|t| prompt.contains(t.as_str())) {
        return Err(invalid(
            format!("{at} holds the control token `{token}`"),
            "prompt",
        ));
    }
    if magic {
        return Ok(MAX_TEXT_TOKENS);
    }
    let text = within(prompt_ids(&rules.tokenizer, prompt, refs)?, at, false)?.len();
    let strict = verify && prompt.trim_start().starts_with('{');
    let issues = match strict {
        true => CaptionVerifier.verify_raw(prompt),
        false => Vec::new(),
    };
    match issues.is_empty() {
        true => Ok(text),
        false => Err(invalid(
            format!("caption verifier flagged {at}:\n{}", issues.join("\n")),
            "prompt",
        )),
    }
}

/// Whether a caption is free of control tokens and verified.
pub(crate) fn drawable(
    tokenizer: &Hf,
    verifier: &CaptionVerifier,
    caption: &str,
    strict: bool,
) -> Result<(), String> {
    if let Some(token) = control_token(tokenizer, caption) {
        return Err(format!("the caption holds the control token {token}"));
    }
    let issues = match strict {
        true => verifier.verify_raw(caption),
        false => Vec::new(),
    };
    match issues.is_empty() {
        true => Ok(()),
        false => Err(format!("caption verifier: {}", issues.join("; "))),
    }
}

/// Sampler settings: the request's, else the server's.
fn sampler(req: &Request, o: &IdeogramOptions, size: (usize, usize)) -> Result<Plan, Error> {
    let custom = req.knobs.times.as_deref();
    let steps = req
        .steps
        .unwrap_or_else(|| custom.map_or(o.steps, |v| v.len().saturating_sub(1)));
    if steps == 0 {
        return Err(invalid("`steps` must be at least one".into(), "steps"));
    }
    let mu = req.knobs.mu.unwrap_or(o.mu);
    let std = req.knobs.std.unwrap_or(o.std);
    let alpha = req.knobs.alpha.unwrap_or(o.alpha);
    if !mu.is_finite() || !alpha.is_finite() || !std.is_finite() || std <= 0.0 {
        return Err(invalid(
            format!(
                "schedule needs finite mu and alpha and std > 0, got mu={mu} std={std} alpha={alpha}"
            ),
            "mu",
        ));
    }
    let mut sched = LogitNormalSchedule::for_resolution(size.1, size.0, mu, std, alpha);
    if !sched.mean.is_finite() {
        return Err(invalid(
            "non-finite resolution-adjusted schedule mean".into(),
            "mu",
        ));
    }
    if let Some(times) = custom {
        if req.knobs.mu.is_some() || req.knobs.std.is_some() || req.knobs.alpha.is_some() {
            return Err(invalid(
                "times conflicts with mu, std and alpha".into(),
                "times",
            ));
        }
        if steps.checked_add(1) != Some(times.len())
            || times.iter().any(|t| !(0.0..=1.0).contains(t))
            || times.windows(2).any(|p| p[0] > p[1])
            || times.first() == times.last()
        {
            return Err(invalid(
                "times needs steps + 1 rising boundaries in [0,1]".into(),
                "times",
            ));
        }
        sched.times = Some(times.into());
    }
    let guidance = req.guidance.unwrap_or(o.guidance);
    if !guidance.is_finite() {
        let why = format!("`guidance` must be finite, got {guidance}");
        return Err(invalid(why, "guidance"));
    }
    Ok(Plan {
        size,
        exact_out: None,
        fitted: false,
        restores: Vec::new(),
        steps,
        sched,
        guidance,
        use_magic: false,
        require_magic: false,
        skips: Vec::new(),
        negative_ids: None,
        verify: req.knobs.verify_caption.unwrap_or(o.verify_caption),
        units: 0.0,
        grids: Vec::new(),
        bytes: Memory::default(),
        selection: None,
        overflow: None,
        only: false,
        strict_mask: req.mask_mode == MaskMode::Strict,
        mask_mode: req.mask_mode,
        partials: req.partials,
    })
}

/// Checks `req` from fields and image headers, without decoding.
pub(crate) fn check(req: &ImageRequest, rules: &Rules) -> Result<Plan, Error> {
    server_plan(req, rules, false)
}

pub(super) fn server_plan(req: &ImageRequest, rules: &Rules, only: bool) -> Result<Plan, Error> {
    resolve(req, rules, !only, only)
}

/// Validates an image request against the model and loaded engines.
pub(crate) fn model_plan(req: &ImageRequest, rules: &Rules, render: bool) -> Result<Plan, Error> {
    resolve(req, rules, render, false)
}

/// The server settings, with LoRA defaults when a LoRA renders.
fn settings<'a>(req: &Request, rules: &'a Rules, only: bool) -> Cow<'a, IdeogramOptions> {
    let o = &rules.opts;
    let lora = super::pipeline::adapters::Defaults::renders(&req.knobs.loras, &o.loras);
    match &o.adapters.defaults {
        Some(d) if lora && !only => {
            let mut o = o.clone();
            o.steps = d.steps.unwrap_or(o.steps);
            o.guidance = d.guidance.unwrap_or(o.guidance);
            // Masks need snapback, so they keep the server's.
            let marked = req.mask.is_some() || req.change_reference.is_some();
            o.snapback = d.snapback.filter(|_| !marked).unwrap_or(o.snapback);
            Cow::Owned(o)
        }
        _ => Cow::Borrowed(o),
    }
}

/// Plans `req` with its Ideogram fields read.
fn resolve(req: &ImageRequest, rules: &Rules, render: bool, only: bool) -> Result<Plan, Error> {
    plan(&Request::read(req)?, rules, render, only)
}

fn plan(req: &Request, rules: &Rules, render: bool, only: bool) -> Result<Plan, Error> {
    let opts = settings(req, rules, only);
    let o = &*opts;
    if only && (!req.knobs.loras.is_empty() || req.knobs.lora_mode != Default::default()) {
        return Err(invalid(
            "expand_only does not run DiT adapters".into(),
            "loras",
        ));
    }
    if only && (req.mask.is_some() || req.change_reference.is_some()) {
        return Err(invalid(
            "expand_only does not use a mask or change_reference".into(),
            "mask",
        ));
    }
    let all = prompts(req);
    let n = req.n.max(1);
    let marks = usize::from(req.mask.is_some()) + usize::from(req.change_reference.is_some());
    let guidance = req.guidance.unwrap_or(o.guidance);
    // Guidance 0 is the unconditional pass: no prompt, no images.
    let unguided = guidance == 0.0 && !only;
    let images = marks > 0 || all.iter().any(|(_, refs)| !refs.is_empty());
    if unguided && (images || req.knobs.magic_prompt == Some(true)) {
        return Err(invalid(
            "`guidance` 0 samples without the prompt: it takes no image, mask, change_reference or Magic Prompt".into(),
            "guidance",
        ));
    }
    if guidance == 1.0 && !only && req.negative_prompt.is_some() {
        return Err(invalid(
            "`negative_prompt` needs `guidance` other than 1".into(),
            "negative_prompt",
        ));
    }
    let magic = match (only, unguided) {
        (true, _) => Some(true),
        (false, true) => Some(false),
        (false, false) => req.knobs.magic_prompt,
    };
    let mut use_magic = match (magic, rules.magic()) {
        (Some(false), _) | (None, Err(_)) => false,
        (_, Ok(())) => true,
        (Some(true), Err(super::pipeline::MAGIC_FAILED)) => {
            return Err(crate::http::Refused::new(
                503,
                "service_unavailable",
                super::pipeline::MAGIC_FAILED,
            )
            .into());
        }
        (Some(true), Err(why)) => return Err(invalid(why.into(), "magic_prompt")),
    };
    let verify = req.knobs.verify_caption.unwrap_or(o.verify_caption);
    let mut firsts = Vec::with_capacity(all.len());
    let mut memory = Memory::default();
    let mut ref_sizes = Vec::with_capacity(all.len());
    for (k, &(_, refs)) in all.iter().enumerate() {
        let at = |what: String| invalid(in_prompt(k, all.len(), &what), "image");
        let mut sizes = Vec::with_capacity(refs.len());
        for (i, bytes) in refs.iter().enumerate() {
            let size = image_size(bytes).map_err(|e| at(format!("reference image {i}: {e}")))?;
            memory.decode = memory.decode.max(decode_bytes(size));
            sizes.push(size);
        }
        check_references(&sizes).map_err(|e| at(e.to_string()))?;
        firsts.push(sizes.first().copied());
        ref_sizes.push(sizes);
    }
    let mut mask_size = None;
    let change = change_reference(req.change_reference)?;
    for (name, bytes) in [("mask", &req.mask), ("change_reference", &change)] {
        if let Some(bytes) = bytes {
            let (x, y) = image_size(bytes).map_err(|e| invalid(format!("{name}: {e}"), name))?;
            memory.decode = memory.decode.max(decode_bytes((x, y)));
            if name == "mask" {
                mask_size = Some((x, y));
                memory.inputs += (x * y) as u64;
            }
        }
    }
    let default = o.largest.min(1024);
    let most = rules.max_img * PIXELS_PER_OUTPUT_TOKEN * PIXELS_PER_OUTPUT_TOKEN;
    let ((w, h), exact_out) = resolve_sizes(req.size, &firsts, (default, default), most)
        .map_err(|e| invalid(e.to_string(), "size"))?;
    let rows = (w / PIXELS_PER_OUTPUT_TOKEN) * (h / PIXELS_PER_OUTPUT_TOKEN);
    if rows > rules.max_img {
        return Err(invalid(
            format!(
                "{w}x{h} needs {rows} image tokens, above the {} this server plans for (raise --image-size)",
                rules.max_img
            ),
            "size",
        ));
    }
    let mut skips = vec![None; all.len()];
    let local = rules.local.as_deref().map(|l| &l.rewriter);
    if use_magic && let Some(rewriter) = local.or(rules.remote.as_deref()) {
        let ar = lowest_terms_aspect(w, h)?;
        let auto = magic.is_none() && o.magic_mode == super::pipeline::MagicMode::Auto;
        for (k, (&(prompt, _), sizes)) in all.iter().zip(&ref_sizes).enumerate() {
            match rewriter.check(prompt, &ar, sizes) {
                Ok(_) => {}
                Err(e) if auto => skips[k] = Some(e.to_string()),
                Err(e) => return Err(invalid(e.to_string(), "prompt")),
            }
        }
        use_magic = skips.iter().any(Option::is_none);
    }
    let mut plan = sampler(req, o, (w, h))?;
    plan.only = only;
    plan.exact_out = exact_out;
    let out = plan.out();
    if render && o.output_pixels != 0 && out.0.saturating_mul(out.1) > o.output_pixels {
        return Err(invalid(
            format!(
                "output {}x{} exceeds --image-output-pixels {}",
                out.0, out.1, o.output_pixels
            ),
            "size",
        ));
    }
    let own = |&(rw, rh): &(usize, usize)| snap_reference_size(rw, rh);
    plan.fitted = req.size.is_none() && firsts[0].as_ref().map(own).is_some_and(|s| s != (w, h));
    if req.knobs.exact_grid == Some(true) && plan.fitted {
        return Err(invalid(
            "the full reference grid needs a larger --image-size".into(),
            "exact_grid",
        ));
    }
    if req.partials > 0 && rules.offload {
        return Err(invalid(
            "partial_images needs the decoder beside the transformer, but this server offloads"
                .into(),
            "partial_images",
        ));
    }
    if req.mask_mode != MaskMode::Auto && req.mask.is_none() {
        return Err(invalid("mask_mode requires a mask".into(), "mask_mode"));
    }
    if req.mask_mode == MaskMode::Strict
        && (mask_size != Some(out) || req.change_reference.is_some())
    {
        return Err(invalid(
            "strict mask must match the output size and excludes change_reference".into(),
            "mask",
        ));
    }
    if !req.knobs.loras.is_empty() {
        let catalog = rules.catalog.as_ref().ok_or_else(|| {
            invalid(
                "configure --image-lora-dir to select adapters".into(),
                "loras",
            )
        })?;
        let selection = catalog
            .select(&req.knobs.loras, req.knobs.lora_mode)
            .map_err(|e| invalid(e.to_string(), "loras"))?;
        if !selection.specs.is_empty() {
            plan.selection = Some(selection);
        }
    } else if req.knobs.lora_mode != Default::default() {
        return Err(invalid("lora_mode requires loras".into(), "lora_mode"));
    }
    plan.overflow = if req.guidance.is_some() {
        Some("guidance")
    } else {
        plan.selection.as_ref().map(|_| "loras")
    };
    plan.use_magic = use_magic;
    plan.require_magic = magic == Some(true);
    plan.skips = skips;
    if plan.guidance != 1.0 {
        let prompt = req.negative_prompt.as_deref().unwrap_or("");
        check_prompt(rules, "negative_prompt", prompt, (false, false, false))?;
        plan.negative_ids = Some(prompt_ids(&rules.tokenizer, prompt, false)?);
    }
    let snapback = req.knobs.snapback.unwrap_or(o.snapback);
    let restores =
        |f: &Option<(usize, usize)>| snapback && f.is_some_and(|f| req.size.is_none() || f == out);
    plan.restores = firsts.iter().map(restores).collect();
    let (mut visual, mut texts) = (Vec::new(), Vec::new());
    for (k, (&(prompt, raw), sizes)) in all.iter().zip(&ref_sizes).enumerate() {
        let has_refs = !sizes.is_empty();
        let use_magic = use_magic && plan.skips[k].is_none();
        let text = check_prompt(
            rules,
            &named(k, all.len()),
            prompt,
            (has_refs, use_magic, verify),
        )?;
        texts.push(text);
        let grids = plan.reference_grids(sizes);
        let refs = grids
            .iter()
            .map(|(x, y)| x * y / PIXELS_PER_REF_TOKEN.pow(2))
            .sum::<usize>();
        memory.inputs += prompt.len() as u64;
        if use_magic {
            let mut images = 0;
            let mut thumbnails = 0;
            for (&(w, h), bytes) in sizes.iter().zip(raw) {
                let thumb = thumbnail_size(w, h, REFERENCE_MAX_SIDE_PX);
                let (x, y) = thumb.unwrap_or((w, h));
                let pixels = (x * y) as u64;
                let jpeg = thumb.is_some()
                    || matches!(o.magic_mode, super::pipeline::MagicMode::Hosted { .. });
                images += if jpeg { pixels * 3 } else { bytes.len() as u64 };
                thumbnails += pixels;
            }
            memory.inputs += images;
            // Local image copies or remote base64 JSON buffers.
            visual.push(match &rules.local {
                Some(local) => local.visual_bytes(sizes)? + images,
                None => thumbnails * 4 * 3,
            });
        }
        let largest = grids.iter().map(|(x, y)| (x * y) as u64).max().unwrap_or(0);
        if o.hive.visual.is_some() {
            // Input PNG and multipart body may outlive decoding.
            let screen = if only {
                sizes.iter().map(|(x, y)| (x * y) as u64).max().unwrap_or(0) * 9
            } else if plan.restores[k] {
                largest.max((out.0 * out.1) as u64) * 6
            } else {
                largest * 6
            };
            memory.screen = memory.screen.max(screen);
        }
        if !only {
            memory.inputs += (refs * PIXELS_PER_REF_TOKEN.pow(2) * 3) as u64;
            memory.worker = memory
                .worker
                .max(plan.worker_bytes(rules, text, refs, largest, n));
            plan.units += plan.work(text, refs) * n as f64;
        }
        plan.grids.push(grids);
    }
    visual.sort_unstable_by(|a, b| b.cmp(a));
    memory.magic = visual.into_iter().take(o.magic_slots).sum();
    if marks > 0 && all.len() > 1 {
        return Err(invalid(
            "mask and change_reference take one prompt".into(),
            "mask",
        ));
    }
    if marks > 0 && !plan.restores[0] {
        return Err(invalid(
            "mask and change_reference need snapback on and the output at the first reference image size"
                .into(), "mask"));
    }
    if only {
        plan.restores.fill(false);
        plan.bytes = memory;
        return Ok(plan);
    }
    let pixels = (out.0 * out.1) as u64;
    let generated = (w * h) as u64;
    for (restore, grids) in plan.restores.iter().zip(&plan.grids) {
        if *restore {
            if grids.first() != Some(&out) {
                memory.inputs += pixels * 3;
            }
            if plan.strict_mask {
                memory.inputs += pixels;
            } else if plan.fitted {
                memory.inputs += generated * 3;
            }
        }
    }
    if req.change_reference.is_some() {
        memory.inputs += 3 * if plan.fitted { generated } else { pixels };
    }
    if plan.restores.contains(&true) && !plan.strict_mask {
        // RGB copies, change map, distance and shade indices.
        let channels = 6 + 1 + size_of::<f32>() + 3 * size_of::<usize>();
        let finish = pixels * channels as u64;
        memory.worker = if n > 1 {
            memory.worker.saturating_add(finish)
        } else {
            memory.worker.max(finish)
        };
    }
    let encode = plan.guidance != 0. && plan.grids.iter().any(|g| !g.is_empty());
    memory.worker = memory
        .worker
        .saturating_add(rules.vae_host[usize::from(encode)]);
    if let Some(device) = &rules.device {
        let euler = o.device_euler && o.script.is_none();
        let rows = super::pipeline::room::Rows::of(&plan, &texts, 0, euler);
        memory.device = device.admit(&rows)?;
    }
    // RGBA, then three copies of the base64 file.
    let count = (n as u64).saturating_mul(all.len() as u64);
    memory.rgba = pixels.saturating_mul(count).saturating_mul(4);
    let most = file_bytes(req.format, out, plan.strict_mask);
    memory.wire = most.saturating_mul(count).div_ceil(3).saturating_mul(4 * 3);
    if req.stream {
        // Events wait, beside two copies writing and two encoding.
        let events = count.saturating_mul(1 + req.partials as u64);
        let base64 = most.div_ceil(3).saturating_mul(4);
        memory.wire = base64.saturating_mul(events.saturating_add(4));
        // Finished copies and partial pictures wait for the encoder.
        let waiting = memory.rgba.saturating_mul(1 + req.partials as u64);
        // Per partial: host z, v, clean floats, two RGB sizes.
        let decoded = (9 * generated + 3 * pixels) * u64::from(req.partials > 0);
        memory.rgba = (memory.rgba + waiting + decoded).saturating_add(memory.wire);
    }
    plan.bytes = memory;
    Ok(plan)
}

/// The most `format` file bytes for a `(width, height)` picture.
fn file_bytes(format: Format, (width, height): (usize, usize), alpha: bool) -> u64 {
    let pixels = (width * height) as u64;
    let channels = if alpha { 4 } else { 3 };
    match format {
        // Stored deflate blocks hold about the raw bytes.
        Format::Png => pixels * channels,
        Format::Jpeg(_) => {
            // A block: DC 22 bits, 63 AC 26 bits, stuffed.
            let blocks = (width.div_ceil(8) * height.div_ceil(8)) as u64;
            blocks * 3 * 2 * (22 + 63 * 26u64).div_ceil(8) + HEADERS
        }
        // Codes are 15 bits at most, one per channel.
        Format::Webp => (pixels * channels * 15).div_ceil(8) + HEADERS,
    }
}

/// Bytes of headers, tables and Huffman trees, generously.
const HEADERS: u64 = 4096;

/// RGBA16 and its rotated copy can coexist.
fn decode_bytes((w, h): (usize, usize)) -> u64 {
    (w * h) as u64 * size_of::<[u16; 4]>() as u64 * 2
}
