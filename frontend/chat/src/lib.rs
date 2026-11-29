//! Chat templates, and parsers for the replies a model writes.

mod response;
mod template;
#[cfg(test)]
mod template_test;

pub use response::{Markers, ResponseEvent, ResponseParser, ResponseStream};
pub use template::{FunctionCall, Message, MessagePart, RenderOptions, Template, ToolCall};

use std::error::Error;
use std::path::Path;

/// A model's chat template and the parser for its replies.
#[derive(Default)]
pub struct Chat {
    pub template: Option<Template>,
    pub response: Option<ResponseParser>,
}

impl Chat {
    /// From `tokenizer_config.json` text. `dir` may hold the template.
    pub fn from_config(dir: &Path, text: &str) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let template = Template::from_config(dir, text)?;
        Self::with_parser(template, ResponseParser::from_config(text)?)
    }

    /// `own`, else the built-in format `template` writes.
    pub fn with_parser(
        mut template: Option<Template>,
        own: Option<ResponseParser>,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let response = match (own, template.as_ref()) {
            (None, Some(chat)) => ResponseParser::builtin(chat)?,
            (own, _) => own,
        };
        if let (Some(chat), Some(prompt)) = (
            &mut template,
            response.as_ref().and_then(|r| r.tool_prompt()),
        ) {
            chat.with_tool_prompt(prompt)?;
        }
        Ok(Self { template, response })
    }
}
