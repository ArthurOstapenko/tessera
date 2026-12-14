//! OpenAI-compatible Magic Prompt clients: a LoRA server and hosted presets.

use super::schema::CallKind;
use super::{
    Accept, Allowance, Ask, Completion, Expansion, Fault, GenDefaults, SystemPrompts, accepted,
    expand_as_trained, extract_instruction_caption, hosted_caption, i2i_user_text, png_data_url,
    preview_utf8, strip_code_fences,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;
use tessera_engine::progress::Progress;
use tessera_http::base64;
use tessera_tasks::Error;
use tessera_tasks::api::Upstream;

const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/chat/completions";
const HOSTED_TIMEOUT: Duration = Duration::from_secs(120);
/// `Qwen3VlLoraServerMagicPrompt` waits this long for each answer.
const SERVER_TIMEOUT: Duration = Duration::from_secs(600);
const HOSTED_MAX_TOKENS: usize = 16384;
const TEXT_TO_IMAGE_V1: &str = include_str!("system_prompts/text_to_image_v1.txt");
const IMAGE_TO_IMAGE_V1: &str = include_str!("system_prompts/image_to_image_v1.txt");

/// A gateway error. Details go to the log only.
fn upstream(status: u16, what: String, detail: &str) -> Error {
    Progress::default().note(&format!("{what}: {}", preview_utf8(detail)));
    Upstream(status, what).into()
}

/// The gateway status for an upstream HTTP status.
pub(crate) fn gateway(code: u16) -> u16 {
    match code {
        429 | 503 => 503,
        408 | 504 => 504,
        _ => 502,
    }
}

/// Whether a transport error is a timeout.
pub(crate) fn timed_out(e: &ureq::Transport) -> bool {
    let io = std::error::Error::source(e).and_then(|s| s.downcast_ref::<std::io::Error>());
    io.is_some_and(|io| {
        matches!(
            io.kind(),
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
        )
    })
}

/// Posts `body`. Gives the first choice and its tokens.
fn first_choice(
    url: &str,
    api_key: Option<&str>,
    timeout: Duration,
    body: &Value,
    who: &str,
) -> Result<(Value, Option<usize>), Error> {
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
        .map_err(|_| upstream(502, format!("{who} answer is not JSON"), &text))?;
    let tokens = data
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64);
    match data.pointer("/choices/0") {
        Some(choice) => Ok((choice.clone(), tokens.map(|n| n as usize))),
        None => Err(upstream(
            502,
            format!("{who} answer is missing `choices`"),
            &text,
        )),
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
pub(crate) struct RemoteMagicPrompt {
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
        [system_prompt, user_text]: [&str; 2],
        images: &[Vec<u8>],
        (seed, limit): (Option<u64>, Allowance),
    ) -> Result<Completion, Error> {
        let most = limit.tokens;
        let mut parts = Vec::with_capacity(images.len() + 1);
        for bytes in images {
            let url = png_data_url(bytes)?;
            parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
        }
        parts.push(json!({"type": "text", "text": user_text}));
        let mut body = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": parts},
            ],
            "max_tokens": most,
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
        let key = self.api_key.as_deref();
        let (choice, tokens) = first_choice(&url, key, SERVER_TIMEOUT, &body, who)?;
        let text = match choice.get("finish_reason").and_then(Value::as_str) {
            Some("length") => Err(Fault::Long(format!("the answer passed {most} tokens"))),
            _ => Ok(message_text(&choice, who)?),
        };
        // A server that omits usage is charged the cap.
        Ok(Completion {
            text,
            used: tokens.unwrap_or(most),
        })
    }

    pub fn expand(&self, ask: &Ask, accept: &Accept) -> Result<Expansion, Error> {
        let call = |_: CallKind, text: [&str; 2], seed, limit| {
            self.call(text, ask.references, (seed, limit))
        };
        expand_as_trained(&call, &self.prompts, ask, accept)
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
pub(crate) fn i2i_messages(
    prompt: &str,
    refs: &[Vec<u8>],
    sizes: &[(usize, usize)],
) -> Result<Value, Error> {
    let s = sections(IMAGE_TO_IMAGE_V1)?;
    let mut user = Vec::with_capacity(refs.len() + 1);
    for jpeg in refs {
        let url = format!("data:image/jpeg;base64,{}", base64(jpeg));
        user.push(json!({"type": "image_url", "image_url": {"url": url}}));
    }
    user.push(json!({"type": "text", "text": i2i_user_text(prompt, sizes, false)?}));
    Ok(json!([
        {"role": "system", "content": s["system"]},
        {"role": "user", "content": user},
    ]))
}

/// A hosted Magic Prompt preset, called through OpenRouter.
pub(crate) struct HostedMagicPrompt {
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
        let (choice, _) = first_choice(&self.url, key, HOSTED_TIMEOUT, &body, "OpenRouter")?;
        Ok(strip_code_fences(&message_text(&choice, "OpenRouter")?))
    }

    /// Expands a T2I prompt, or an edit over its references.
    pub fn expand(&self, ask: &Ask, accept: &Accept) -> Result<Expansion, Error> {
        let fail = |f: Fault| -> Error {
            match f {
                Fault::Answer(why) | Fault::Long(why) => {
                    format!("magic prompt {}: {why}", self.preset.name).into()
                }
                Fault::Service(e) => e,
            }
        };
        if !ask.references.is_empty() {
            let resp = self.chat(i2i_messages(ask.prompt, ask.references, ask.sizes)?)?;
            let caption = accepted(extract_instruction_caption(&resp), accept).map_err(fail)?;
            return Ok(Expansion {
                caption,
                brief: None,
            });
        }
        let resp = self.chat(t2i_messages(ask.prompt, ask.aspect_ratio)?)?;
        let caption = hosted_caption(&resp, self.strip_bboxes, accept).map_err(fail)?;
        Ok(Expansion {
            caption,
            brief: None,
        })
    }
}
