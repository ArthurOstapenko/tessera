//! Chat settings read from `tokenizer_config.json`.

use crate::{Renderer, Signs};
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
    /// The native renderer, when no Jinja template is given.
    pub native: Option<&'static dyn Renderer>,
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
        let signs = Signs {
            dir,
            added: raw.added_tokens_decoder.as_ref(),
            auto_map: raw.auto_map.as_ref(),
            class,
        };
        let native = match source {
            Some(_) => None,
            None => crate::native::detect(&signs)?,
        };
        Ok(Self {
            source,
            bos_token: raw.bos_token.map(SpecialToken::text),
            eos_token: raw.eos_token.map(SpecialToken::text),
            class: class.map(str::to_owned),
            native,
        })
    }

    /// The end token, when a chat template is also given.
    pub fn templated_eos(&self) -> Option<&str> {
        if let Some(renderer) = self.native {
            return Some(renderer.end_token());
        }
        self.eos_token.as_deref().filter(|_| self.source.is_some())
    }
}
