//! Chat settings read from `tokenizer_config.json`.

use serde::Deserialize;
use serde_json::Value;
use std::error::Error;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Deserialize)]
#[serde(untagged)]
enum SpecialToken {
    Text(String),
    Object { content: String },
}

impl SpecialToken {
    fn text(self) -> String {
        match self {
            SpecialToken::Text(s) | SpecialToken::Object { content: s } => s,
        }
    }
}

/// One entry of a named template list.
#[derive(Deserialize)]
struct Named {
    name: String,
    template: String,
}

/// A template string, or a list of named templates.
#[derive(Deserialize)]
#[serde(untagged)]
enum Source {
    One(String),
    Named(Vec<Named>),
}

#[derive(Deserialize)]
struct Raw {
    chat_template: Option<Source>,
    bos_token: Option<SpecialToken>,
    eos_token: Option<SpecialToken>,
    tokenizer_class: Option<Value>,
    added_tokens_decoder: Option<Value>,
    auto_map: Option<Value>,
}

/// Chat settings from `tokenizer_config.json` and files beside it.
pub struct ChatSettings {
    pub source: Option<String>,
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub class: Option<String>,
    pub kimi_k3: bool,
}

fn is_kimi_k3(
    dir: &Path,
    added: Option<&Value>,
    auto_map: Option<&Value>,
    class: Option<&str>,
) -> bool {
    let Some(map) = added.and_then(Value::as_object) else {
        return false;
    };
    let has_tokens = crate::kimi::TOKENS.iter().all(|want| {
        map.values().any(|tok| {
            tok.as_str() == Some(*want) || tok.get("content").and_then(Value::as_str) == Some(*want)
        })
    });
    if !has_tokens {
        return false;
    }
    let auto_kimi = auto_map
        .and_then(|m| m.get("AutoTokenizer"))
        .is_some_and(|v| v.to_string().contains("tokenization_kimi"));
    auto_kimi || class == Some("TikTokenTokenizer") || dir.join("encoding_k3.py").is_file()
}

impl ChatSettings {
    /// Reads `text`, else template files in `dir`.
    pub fn read(dir: &Path, text: &str) -> Result<Self> {
        let raw: Raw = serde_json::from_str(text)?;
        let read = |p: &Path| std::fs::read_to_string(dir.join(p)).ok();
        let source = match raw.chat_template {
            Some(Source::One(s)) => Some(s),
            Some(Source::Named(list)) => match list.into_iter().find(|t| t.name == "default") {
                Some(t) => Some(t.template),
                None => return Err("chat_template list has no default entry".into()),
            },
            None => read(Path::new("chat_template.jinja"))
                .or_else(|| read(Path::new("tokenizer-compat/chat_template.jinja"))),
        };
        let class = raw.tokenizer_class.as_ref().and_then(Value::as_str);
        let kimi_k3 = source.is_none()
            && is_kimi_k3(
                dir,
                raw.added_tokens_decoder.as_ref(),
                raw.auto_map.as_ref(),
                class,
            );
        Ok(Self {
            source,
            bos_token: raw.bos_token.map(SpecialToken::text),
            eos_token: raw.eos_token.map(SpecialToken::text),
            class: class.map(str::to_owned),
            kimi_k3,
        })
    }

    /// The end token, when a chat template is also given.
    pub fn templated_eos(&self) -> Option<&str> {
        if self.kimi_k3 {
            return Some(crate::kimi::END_OF_MSG);
        }
        self.eos_token.as_deref().filter(|_| self.source.is_some())
    }
}
