//! The chat layout for `/v1/chat/completions`.

use tessera_chat::{Message, RenderOptions, ResponseParser, Template};
use tessera_tasks::Error;
use tessera_tasks::api::Chat;

const GLM53_TEMPLATE: &str = concat!(
    "[gMASK]<sop>",
    "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}",
    "{%- if effective_reasoning_effort is not none -%}<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}{%- endif -%}",
    "{%- if tools -%}<tool_call><arg_key>{%- endif -%}",
    "{%- for m in messages -%}",
    "{%- if m.role == 'user' -%}<|user|>",
    "{%- if m.content is string -%}{{ m.content }}",
    "{%- else -%}{%- for item in m.content -%}",
    "{%- if item.type == 'text' -%}{{ item.text }}",
    "{%- elif item.type in ['image', 'image_url'] -%}<reminder>You are unable to process this image.</reminder>",
    "{%- endif -%}{%- endfor -%}{%- endif -%}",
    "{%- endif -%}{%- endfor -%}",
    "{%- if add_generation_prompt -%}<|assistant|>{{- '<think>' -}}{%- endif -%}"
);

/// GLM-5.3 chat template with multimodal sentinel fallback and built-in parser.
pub(crate) struct Glm53Chat {
    template: Template,
    response: ResponseParser,
}

impl Glm53Chat {
    pub(crate) fn new() -> Self {
        let template = Template::new(GLM53_TEMPLATE.into()).unwrap();
        let response = ResponseParser::builtin(&template).unwrap().unwrap();
        Self { template, response }
    }
}

impl Chat for Glm53Chat {
    fn render(&self, messages: &[Message], think: bool) -> Result<String, Error> {
        Ok(self.template.render(messages, think)?)
    }

    fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, Error> {
        Ok(self.template.render_options(messages, options)?)
    }

    fn render_multimodal(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<(String, Vec<usize>), Error> {
        Ok(self.template.render_multimodal(
            messages,
            options,
            "<|image|>",
            "<|begin_of_image|><|image|><|end_of_image|>",
        )?)
    }

    fn response(&self) -> Option<&ResponseParser> {
        Some(&self.response)
    }
}

/// Each message as `role:content`, joined.
pub(crate) struct MockChat {
    pub(crate) response: Option<ResponseParser>,
}

impl Chat for MockChat {
    fn render(&self, messages: &[Message], _think: bool) -> Result<String, Error> {
        let mut out = String::new();
        for m in messages {
            out.push_str(&m.role);
            out.push(':');
            if let Some(content) = &m.content {
                out.push_str(content);
            }
        }
        Ok(out)
    }

    fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, Error> {
        let mut out = self.render(messages, options.think.unwrap_or(true))?;
        if !options.tools.is_empty() {
            out.push_str("|tools");
        }
        if let Some(clear) = options.clear_thinking {
            out.push_str(&format!("|clear={clear}"));
        }
        Ok(out)
    }

    fn response(&self) -> Option<&ResponseParser> {
        self.response.as_ref()
    }
}
