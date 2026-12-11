//! Image request checks, from fields and image headers.

use crate::ideogram::magic::{
    T2I_USER_ROWS, control_token, i2i_user_text, lowest_terms_aspect, t2i_user_turn,
};
use crate::ideogram::pipeline::IdeogramOptions;
use crate::ideogram::queue::units;
use crate::ideogram::schedule::{
    LogitNormalSchedule, MAX_TEXT_TOKENS, PIXELS_PER_OUTPUT_TOKEN, check_references, resolve_sizes,
    snap_reference_size,
};
use crate::ideogram::verifier::CaptionVerifier;
use std::sync::{Arc, OnceLock};
use tessera_tasks::Error;
use tessera_tasks::api::{ImageRequest, InvalidRequest};
use tessera_tasks::vision::image_size;
use tessera_tokenize::hf::Hf;

/// Images one request makes: OpenAI's most for `n`.
pub(crate) const MOST_IMAGES: usize = 10;
/// Images one prompt reads, as OpenAI edits allow.
pub(crate) const MOST_REFERENCES: usize = 16;
/// Characters in one prompt, as OpenAI image prompts allow.
pub(crate) const MOST_PROMPT_CHARS: usize = 32_000;
/// Sampling steps one request may ask for.
pub(crate) const MOST_STEPS: usize = 100;

/// Server settings for request checks, fixed when the pipeline opens.
#[derive(Clone)]
pub(crate) struct Rules {
    pub(crate) opts: IdeogramOptions,
    /// Output image tokens the transformer plans for.
    pub(crate) max_img: usize,
    magic_failure: Arc<OnceLock<&'static str>>,
    pub(crate) tokenizer: Arc<Hf>,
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
            specials,
        }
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
    pub(crate) negative_ids: Option<Vec<u32>>,
    pub(crate) verify: bool,
    /// Planned work, in [`units`].
    pub(crate) units: f64,
}

impl Plan {
    /// The size of every output image.
    pub(crate) fn out(&self) -> (usize, usize) {
        self.exact_out.unwrap_or(self.size)
    }
}

/// Each prompt of `req` with its encoded references.
pub(crate) fn prompts(req: &ImageRequest) -> Vec<(&str, &[Vec<u8>])> {
    let first = (req.prompt.as_str(), req.references.as_slice());
    let rest = (req.batch.iter()).map(|(p, refs)| (p.as_str(), refs.as_slice()));
    std::iter::once(first).chain(rest).collect()
}

fn invalid(message: String) -> Error {
    InvalidRequest(message).into()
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
fn named(k: usize, count: usize) -> String {
    match count {
        1 => "the prompt".into(),
        _ => format!("prompt[{k}]"),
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
        false => Err(invalid(format!("{at} has {over}"))),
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
) -> Result<(), Error> {
    if let Some(token) = (rules.specials.iter()).find(|t| prompt.contains(t.as_str())) {
        return Err(invalid(format!("{at} holds the control token `{token}`")));
    }
    if magic {
        return Ok(());
    }
    within(prompt_ids(&rules.tokenizer, prompt, refs)?, at, false)?;
    let strict = verify && prompt.trim_start().starts_with('{');
    let issues = match strict {
        true => CaptionVerifier.verify_raw(prompt),
        false => Vec::new(),
    };
    match issues.is_empty() {
        true => Ok(()),
        false => Err(invalid(format!(
            "caption verifier flagged {at}:\n{}",
            issues.join("\n")
        ))),
    }
}

/// Refuses user text the planned Magic Prompt context cannot hold.
fn check_magic(
    tokenizer: &Hf,
    prompt: &str,
    aspect_ratio: &str,
    refs: &[(usize, usize)],
) -> Result<(), Error> {
    let (user, most) = match refs.is_empty() {
        true => (t2i_user_turn(aspect_ratio, prompt), T2I_USER_ROWS),
        false => (i2i_user_text(prompt, refs, true)?, MAX_TEXT_TOKENS),
    };
    let rows = tokenizer.encode(&user)?.len();
    if rows > most {
        return Err(invalid(format!(
            "magic prompt text has {rows} tokens, above {most}"
        )));
    }
    Ok(())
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
fn sampler(req: &ImageRequest, o: &IdeogramOptions, size: (usize, usize)) -> Result<Plan, Error> {
    let steps = req.steps.unwrap_or(o.steps);
    if steps == 0 {
        return Err(invalid("`steps` must be at least one".into()));
    }
    let mu = req.mu.unwrap_or(o.mu);
    let std = req.std.unwrap_or(o.std);
    let alpha = req.alpha.unwrap_or(o.alpha);
    if !mu.is_finite() || !alpha.is_finite() || !std.is_finite() || std <= 0.0 {
        return Err(invalid(format!(
            "schedule needs finite mu and alpha and std > 0, got mu={mu} std={std} alpha={alpha}"
        )));
    }
    let guidance = req.guidance.unwrap_or(o.guidance);
    if !guidance.is_finite() || guidance < 0.0 {
        return Err(invalid(format!(
            "guidance must be finite and >= 0, got {guidance}"
        )));
    }
    Ok(Plan {
        size,
        exact_out: None,
        fitted: false,
        restores: Vec::new(),
        steps,
        sched: LogitNormalSchedule::for_resolution(size.1, size.0, mu, std, alpha),
        guidance,
        use_magic: false,
        require_magic: false,
        negative_ids: None,
        verify: req.verify_caption.unwrap_or(o.verify_caption),
        units: 0.0,
    })
}

fn check_length(prompt: &str, at: &str) -> Result<(), Error> {
    let chars = prompt.chars().count();
    if chars > MOST_PROMPT_CHARS {
        return Err(invalid(format!(
            "{at} has {chars} characters, above {MOST_PROMPT_CHARS}"
        )));
    }
    Ok(())
}

/// Checks `req` from fields and image headers, without decoding.
pub(crate) fn check(req: &ImageRequest, rules: &Rules) -> Result<Plan, Error> {
    let n = req.n.max(1);
    let count = req.batch.len() + 1;
    if n.saturating_mul(count) > MOST_IMAGES {
        return Err(invalid(format!(
            "{count} prompts at `n` {n} make {} images, above {MOST_IMAGES}",
            n.saturating_mul(count)
        )));
    }
    let marks = usize::from(req.mask.is_some()) + usize::from(req.change_reference.is_some());
    if req.steps.is_some_and(|s| s > MOST_STEPS) {
        return Err(invalid(format!("`steps` must be 1 to {MOST_STEPS}")));
    }
    if let Some(negative) = &req.negative_prompt {
        check_length(negative, "negative_prompt")?;
    }
    for (k, (prompt, refs)) in prompts(req).into_iter().enumerate() {
        let at = named(k, count);
        check_length(prompt, &at)?;
        let images = refs.len() + if k == 0 { marks } else { 0 };
        if images > MOST_REFERENCES {
            return Err(invalid(format!(
                "{at} takes {images} images, above {MOST_REFERENCES}"
            )));
        }
    }
    model_plan(req, rules, true)
}

/// Validates an image request against the model and loaded engines.
pub(crate) fn model_plan(req: &ImageRequest, rules: &Rules, render: bool) -> Result<Plan, Error> {
    let all = prompts(req);
    let n = req.n.max(1);
    let use_magic = match (req.magic_prompt, rules.magic()) {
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
        (Some(true), Err(why)) => return Err(invalid(why.into())),
    };
    let verify = req.verify_caption.unwrap_or(rules.opts.verify_caption);
    let marks = usize::from(req.mask.is_some()) + usize::from(req.change_reference.is_some());
    let mut firsts = Vec::with_capacity(all.len());
    let mut cond = Vec::with_capacity(all.len());
    let mut ref_sizes = Vec::with_capacity(all.len());
    for (k, &(prompt, refs)) in all.iter().enumerate() {
        let at = named(k, all.len());
        check_prompt(rules, &at, prompt, (!refs.is_empty(), use_magic, verify))?;
        let mut sizes = Vec::with_capacity(refs.len());
        for (i, bytes) in refs.iter().enumerate() {
            let size = image_size(bytes);
            sizes.push(size.map_err(|e| invalid(format!("reference image {i}: {e}")))?);
        }
        cond.push(check_references(&sizes).map_err(|e| invalid(e.to_string()))?);
        firsts.push(sizes.first().copied());
        ref_sizes.push(sizes);
    }
    for (name, bytes) in [
        ("mask", &req.mask),
        ("change_reference", &req.change_reference),
    ] {
        if let Some(bytes) = bytes {
            image_size(bytes).map_err(|e| invalid(format!("{name}: {e}")))?;
        }
    }
    let o = &rules.opts;
    let default = o.largest.min(1024);
    let most = rules.max_img * PIXELS_PER_OUTPUT_TOKEN * PIXELS_PER_OUTPUT_TOKEN;
    let ((w, h), exact_out) = resolve_sizes(req.size, &firsts, (default, default), most)
        .map_err(|e| invalid(e.to_string()))?;
    let rows = (w / PIXELS_PER_OUTPUT_TOKEN) * (h / PIXELS_PER_OUTPUT_TOKEN);
    if rows > rules.max_img {
        return Err(invalid(format!(
            "{w}x{h} needs {rows} image tokens, above the {} this server plans for (raise --image-size)",
            rules.max_img
        )));
    }
    if use_magic {
        let ar = lowest_terms_aspect(w, h)?;
        for (&(prompt, _), sizes) in all.iter().zip(&ref_sizes) {
            check_magic(&rules.tokenizer, prompt, &ar, sizes)?;
        }
    }
    let mut plan = sampler(req, o, (w, h))?;
    plan.exact_out = exact_out;
    let out = plan.out();
    if render && o.output_pixels != 0 && out.0.saturating_mul(out.1) > o.output_pixels {
        return Err(invalid(format!(
            "output {}x{} exceeds --image-output-pixels {}",
            out.0, out.1, o.output_pixels
        )));
    }
    let own = |&(rw, rh): &(usize, usize)| snap_reference_size(rw, rh);
    plan.fitted = req.size.is_none() && firsts[0].as_ref().map(own).is_some_and(|s| s != (w, h));
    plan.use_magic = use_magic;
    plan.require_magic = req.magic_prompt == Some(true);
    if plan.guidance != 1.0 {
        let prompt = req.negative_prompt.as_deref().unwrap_or("");
        check_prompt(rules, "negative_prompt", prompt, (false, false, false))?;
        plan.negative_ids = Some(prompt_ids(&rules.tokenizer, prompt, false)?);
    }
    let negative = units(rows, plan.steps, 1);
    let each = |refs: &usize| {
        let positive = units(rows + refs, plan.steps, 1);
        let work = match plan.guidance {
            0.0 => negative,
            1.0 => positive,
            _ => positive + negative,
        };
        work * n as f64
    };
    plan.units = cond.iter().map(each).sum();
    let snapback = req.snapback.unwrap_or(o.snapback);
    let restores =
        |f: &Option<(usize, usize)>| snapback && f.is_some_and(|f| req.size.is_none() || f == out);
    plan.restores = firsts.iter().map(restores).collect();
    if marks > 0 && all.len() > 1 {
        return Err(invalid("mask and change_reference take one prompt".into()));
    }
    if marks > 0 && !plan.restores[0] {
        return Err(invalid(
            "mask and change_reference need snapback on and the output at the first reference image size"
                .into(),
        ));
    }
    Ok(plan)
}
