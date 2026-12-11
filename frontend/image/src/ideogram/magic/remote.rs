//! OpenAI-compatible Magic Prompt clients: a LoRA server and hosted presets.

use super::thumb::thumbnail;
use super::{
    DEFAULT_MAX_NEW_TOKENS, Expansion, GenDefaults, REFERENCE_MAX_SIDE_PX, SystemPrompts,
    encode_jpeg, extract_instruction_caption, i2i_user_text, parse_brief, parse_t2i_caption,
    png_data_url, preview_utf8, shrink_all, strip_caption, strip_code_fences, t2i_user_turn,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;
use tessera_engine::progress::Progress;
use tessera_http::base64;
use tessera_tasks::Error;
use tessera_tasks::api::Upstream;
use tessera_tasks::vision::RgbImage;

const REMOTE_TIMEOUT: Duration = Duration::from_secs(600);
const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/chat/completions";
const HOSTED_TIMEOUT: Duration = Duration::from_secs(120);
const HOSTED_MAX_TOKENS: usize = 16384;
const TEXT_TO_IMAGE_V1: &str = include_str!("system_prompts/text_to_image_v1.txt");
const IMAGE_TO_IMAGE_V1: &str = include_str!("system_prompts/image_to_image_v1.txt");

/// A gateway error. Details go to the log only.
fn upstream(status: u16, what: String, detail: &str) -> Error {
    Progress::default().note(&format!("{what}: {}", preview_utf8(detail)));
    Upstream(status, what).into()
}

/// The gateway status for an upstream HTTP status.
fn gateway(code: u16) -> u16 {
    match code {
        429 | 503 => 503,
        408 | 504 => 504,
        _ => 502,
    }
}

/// Whether a transport error is a timeout.
fn timed_out(e: &ureq::Transport) -> bool {
    let io = std::error::Error::source(e).and_then(|s| s.downcast_ref::<std::io::Error>());
    io.is_some_and(|io| {
        matches!(
            io.kind(),
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
        )
    })
}

/// Posts a chat `body` to `url`, returning the first choice.
fn first_choice(
    url: &str,
    api_key: Option<&str>,
    timeout: Duration,
    body: &Value,
    who: &str,
) -> Result<Value, Error> {
    let mut req = tessera_http::client::AGENT
        .post(url)
        .timeout(timeout)
        .set("Content-Type", "application/json");
    if let Some(key) = api_key {
        req = req.set("Authorization", &format!("Bearer {key}"));
    }
    let resp = match req.send_string(&serde_json::to_string(body)?) {
        Ok(resp) => resp,
        Err(ureq::Error::Status(code, resp)) => {
            let text = resp.into_string().unwrap_or_default();
            return Err(upstream(
                gateway(code),
                format!("{who} returned {code}"),
                &text,
            ));
        }
        Err(ureq::Error::Transport(t)) => {
            let status = if timed_out(&t) { 504 } else { 502 };
            return Err(upstream(
                status,
                format!("{who} did not answer"),
                &t.to_string(),
            ));
        }
    };
    let unread = |e: std::io::Error| upstream(502, format!("{who} reply cut off"), &e.to_string());
    let text = resp.into_string().map_err(unread)?;
    let data: Value = serde_json::from_str(&text)
        .map_err(|_| upstream(502, format!("{who} returned no JSON"), &text))?;
    match data.pointer("/choices/0") {
        Some(choice) => Ok(choice.clone()),
        None => Err(upstream(502, format!("{who} returned no choices"), &text)),
    }
}

/// The text content of a chat choice.
fn message_text(choice: &Value, who: &str) -> Result<String, Error> {
    match choice.pointer("/message/content").and_then(Value::as_str) {
        Some(text) if !text.is_empty() => Ok(text.to_string()),
        _ => Err(upstream(
            502,
            format!("{who} returned an empty message"),
            &choice.to_string(),
        )),
    }
}

/// External OpenAI-compatible Magic Prompt server (`--magic-prompt-url`).
pub struct RemoteMagicPrompt {
    base_url: String,
    model: String,
    api_key: Option<String>,
    prompts: SystemPrompts,
    defaults: GenDefaults,
}

impl RemoteMagicPrompt {
    pub fn open(
        base_url: String,
        model: String,
        api_key: Option<String>,
        lora_dir: &Path,
    ) -> Result<Self, Error> {
        let prompts = SystemPrompts::load(lora_dir)?;
        let defaults = GenDefaults::load(lora_dir)?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            model,
            api_key,
            prompts,
            defaults,
        })
    }

    fn call(
        &self,
        system_prompt: &str,
        user_content: Value,
        seed: Option<u64>,
    ) -> Result<String, Error> {
        let mut body = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": DEFAULT_MAX_NEW_TOKENS,
            "temperature": self.defaults.temperature,
            "top_p": self.defaults.top_p,
            "top_k": self.defaults.top_k,
            "repetition_penalty": self.defaults.repetition_penalty,
        });
        if let Some(s) = seed {
            body["seed"] = json!(s);
        }
        let url = format!("{}/chat/completions", self.base_url);
        let who = "magic-prompt server";
        let choice = first_choice(&url, self.api_key.as_deref(), REMOTE_TIMEOUT, &body, who)?;
        if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
            return Err("magic-prompt server hit max_tokens; response cut off".into());
        }
        message_text(&choice, who)
    }

    pub fn expand(
        &self,
        prompt: &str,
        aspect_ratio: &str,
        references: &[Vec<u8>],
        decoded: &[RgbImage],
        seed: Option<u64>,
    ) -> Result<Expansion, Error> {
        if !references.is_empty() {
            let (shrunk, sizes) = shrink_all(references, decoded)?;
            let mut parts = Vec::with_capacity(shrunk.len() + 1);
            for bytes in &shrunk {
                let url = png_data_url(bytes)?;
                parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
            }
            parts.push(json!({"type": "text", "text": i2i_user_text(prompt, &sizes, true)?}));
            let resp = self.call(&self.prompts.image_to_image, Value::Array(parts), seed)?;
            return Ok(Expansion {
                caption: extract_instruction_caption(&resp)?,
                brief: None,
            });
        }
        let user1 = json!([{"type": "text", "text": t2i_user_turn(aspect_ratio, prompt)}]);
        let brief = parse_brief(&self.call(&self.prompts.text_to_image_brief, user1, seed)?)?;
        let user2 = json!([{"type": "text", "text": t2i_user_turn(aspect_ratio, &brief)}]);
        let resp = self.call(&self.prompts.text_to_image_caption, user2, seed)?;
        Ok(Expansion {
            caption: parse_t2i_caption(&resp)?,
            brief: Some(brief),
        })
    }
}

/// A hosted Magic Prompt preset: an OpenRouter model and knobs.
#[derive(Debug, PartialEq, Eq)]
pub struct Preset {
    pub name: &'static str,
    model: &'static str,
    /// Asks for JSON output mode.
    json_mode: bool,
}

/// The hosted presets, by their reference names.
pub static PRESETS: [Preset; 2] = [
    Preset {
        name: "claude-opus-v1",
        model: "anthropic/claude-opus-5.5",
        json_mode: false,
    },
    Preset {
        name: "gemini-flash-v1",
        model: "google/gemini-3.8-flash",
        json_mode: true,
    },
];

impl Preset {
    pub fn named(name: &str) -> Option<&'static Preset> {
        PRESETS.iter().find(|p| p.name == name)
    }
}

/// `[NAME]` blocks of a system-prompt file, by lower-case name.
fn sections(raw: &str) -> Result<BTreeMap<String, String>, Error> {
    let mut sections = BTreeMap::new();
    let mut current: Option<String> = None;
    let mut lines: Vec<&str> = Vec::new();
    for line in raw.lines() {
        let s = line.trim();
        if s.starts_with('[') && s.ends_with(']') && !s.contains(' ') {
            if let Some(name) = current.take() {
                sections.insert(name, lines.join("\n").trim().to_string());
            }
            current = Some(s[1..s.len() - 1].trim().to_lowercase());
            lines.clear();
        } else {
            lines.push(line);
        }
    }
    if let Some(name) = current {
        sections.insert(name, lines.join("\n").trim().to_string());
    }
    if !sections.contains_key("system") {
        return Err("system prompt file has no [SYSTEM] section".into());
    }
    Ok(sections)
}

/// Text-to-image chat messages from the `[SYSTEM]` and `[USER]` blocks.
pub(crate) fn t2i_messages(prompt: &str, aspect_ratio: &str) -> Result<Value, Error> {
    let s = sections(TEXT_TO_IMAGE_V1)?;
    let template = s
        .get("user")
        .ok_or("text_to_image_v1.txt has no [USER] section")?;
    let user = template.replace("{{aspect_ratio}}", aspect_ratio);
    let user = match user.contains("{{original_prompt}}") {
        true => user.replace("{{original_prompt}}", prompt),
        false => format!("{user}\n\n{prompt}"),
    };
    Ok(json!([
        {"role": "system", "content": s["system"]},
        {"role": "user", "content": user},
    ]))
}

/// Image-to-image chat messages: reference JPEGs, then the request.
pub(crate) fn i2i_messages(prompt: &str, refs: &[RgbImage]) -> Result<Value, Error> {
    let s = sections(IMAGE_TO_IMAGE_V1)?;
    let mut user = Vec::with_capacity(refs.len() + 1);
    let mut sizes = Vec::with_capacity(refs.len());
    for im in refs {
        let jpeg = encode_jpeg(&thumbnail(im, REFERENCE_MAX_SIDE_PX))?;
        let url = format!("data:image/jpeg;base64,{}", base64(&jpeg));
        user.push(json!({"type": "image_url", "image_url": {"url": url}}));
        sizes.push((im.width, im.height));
    }
    user.push(json!({"type": "text", "text": i2i_user_text(prompt, &sizes, false)?}));
    Ok(json!([
        {"role": "system", "content": s["system"]},
        {"role": "user", "content": user},
    ]))
}

/// A hosted Magic Prompt preset, called through OpenRouter.
pub struct HostedMagicPrompt {
    preset: &'static Preset,
    api_key: String,
    strip_bboxes: bool,
    url: String,
}

impl HostedMagicPrompt {
    pub fn new(preset: &'static Preset, api_key: String, strip_bboxes: bool) -> Self {
        Self::at(OPENROUTER_URL, preset, api_key, strip_bboxes)
    }

    pub(crate) fn at(
        url: &str,
        preset: &'static Preset,
        api_key: String,
        strip_bboxes: bool,
    ) -> Self {
        Self {
            preset,
            api_key,
            strip_bboxes,
            url: url.to_string(),
        }
    }

    fn chat(&self, messages: Value) -> Result<String, Error> {
        let mut body = json!({
            "model": self.preset.model,
            "messages": messages,
            "max_tokens": HOSTED_MAX_TOKENS,
            "reasoning": {"effort": "low"},
        });
        if self.preset.json_mode {
            body["response_format"] = json!({"type": "json_object"});
        }
        let key = Some(self.api_key.as_str());
        let choice = first_choice(&self.url, key, HOSTED_TIMEOUT, &body, "OpenRouter")?;
        Ok(strip_code_fences(&message_text(&choice, "OpenRouter")?))
    }

    /// Expands a T2I prompt, or an edit request over `refs`.
    pub fn expand(
        &self,
        prompt: &str,
        aspect_ratio: &str,
        refs: &[RgbImage],
    ) -> Result<Expansion, Error> {
        if !refs.is_empty() {
            let resp = self.chat(i2i_messages(prompt, refs)?)?;
            return Ok(Expansion {
                caption: extract_instruction_caption(&resp)?,
                brief: None,
            });
        }
        let resp = self.chat(t2i_messages(prompt, aspect_ratio)?)?;
        Ok(Expansion {
            caption: strip_caption(&resp, self.strip_bboxes)?,
            brief: None,
        })
    }
}
