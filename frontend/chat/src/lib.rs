//! Chat templates, and parsers for the replies a model writes.

mod response;
mod template;
#[cfg(test)]
mod template_test;

pub use response::{Markers, ResponseEvent, ResponseParser, ResponseStream, repair_tool_args};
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
            (Some(mut own), Some(chat)) => {
                own.inherit_thinking_off(chat)?;
                Some(own)
            }
            (own, None) => own,
        };
        if let (Some(chat), Some(prompt)) = (
            &mut template,
            response.as_ref().and_then(|r| r.tool_prompt()),
        ) {
            chat.with_tool_prompt(prompt)?;
        }
        Ok(Self { template, response })
    }

    /// Fails when the template renders but refuses `effort`.
    pub fn check_effort(&self, effort: &str) -> Result<(), minijinja::Error> {
        let Some(template) = &self.template else {
            return Ok(());
        };
        let probe = [Message::text("user", "hi")];
        let options = RenderOptions {
            reasoning_effort: Some(effort),
            ..RenderOptions::default()
        };
        match template.render(&probe, true) {
            Ok(_) => template.render_options(&probe, &options).map(drop),
            Err(_) => Ok(()),
        }
    }
}

/// Thinking and effort for a request, after the served `fallback`.
pub fn choose_effort<'a>(
    think: Option<bool>,
    effort: Option<&'a str>,
    fallback: Option<&'a str>,
) -> (Option<bool>, Option<&'a str>) {
    let effort = effort.or(fallback);
    match (think, effort.is_some_and(zero)) {
        (None, true) => (Some(false), effort),
        // On with zero effort: a level that thinks.
        (Some(true), true) => (think, fallback.filter(|e| !zero(e))),
        _ => (think, effort),
    }
}

/// Whether `effort` asks for no thinking.
fn zero(effort: &str) -> bool {
    effort == "none" || effort.parse::<f64>() == Ok(0.0)
}
