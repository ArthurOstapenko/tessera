//! The chat layout for `/v1/chat/completions`.
use std::path::Path;
use std::sync::Arc;
use tessera_chat::{Message, RenderOptions, ResponseParser};
use tessera_tasks::Error;
use tessera_tasks::api::Chat;
/// Each message as `role:content`, joined.
pub(crate) struct MockChat {
    pub response: Option<ResponseParser>,
}
impl Chat for MockChat {
    fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, Error> {
        let mut out = String::new();
        for m in messages {
            out.push_str(&m.role);
            out.push(':');
            if let Some(content) = m.joined_text() {
                out.push_str(&content);
            }
        }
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
struct ConfigChat {
    chat: tessera_chat::Chat,
    marks: (&'static str, &'static str),
}
/// Loads a chat renderer and response parser from `dir`.
pub fn config_chat(dir: &Path, text: &str, marks: (&'static str, &'static str)) -> Arc<dyn Chat> {
    let chat = tessera_chat::Chat::from_config(dir, text).unwrap();
    Arc::new(ConfigChat { chat, marks })
}
impl Chat for ConfigChat {
    fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, Error> {
        let tpl = self.chat.template.as_ref().expect("template");
        Ok(tpl.render_options(messages, options)?)
    }
    fn render_multimodal(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<(String, Vec<usize>), Error> {
        let tpl = self.chat.template.as_ref().expect("template");
        Ok(tpl.render_multimodal(messages, options, self.marks.0, self.marks.1)?)
    }
    fn response(&self) -> Option<&ResponseParser> {
        self.chat.response.as_ref()
    }
}
