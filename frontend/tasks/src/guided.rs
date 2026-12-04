//! Guides that hold answers to a format.

use crate::Error;
use crate::api::Format;
use std::sync::Arc;
use tessera_engine::Guide;
#[cfg(feature = "guided")]
use tessera_engine::{Allowed, Fault};
use tessera_tokenize::hf::Hf;

/// Makes one guide per answer, for one loaded model.
pub trait Guides: Send + Sync {
    /// A format the model cannot follow gives `Refused`.
    fn guide(&self, format: &Format) -> Result<Box<dyn Guide>, Error>;
}

#[cfg(feature = "guided")]
#[derive(Clone)]
struct GrammarGuide(tessera_grammar::Matcher);

#[cfg(feature = "guided")]
impl Guide for GrammarGuide {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        let mut bits = vec![0; self.0.words()];
        self.0.mask(&mut bits)?;
        Ok(Allowed::from_bits(bits))
    }

    fn forced(&mut self) -> Vec<u32> {
        self.0.forced()
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        self.0.accept(id)
    }

    fn done(&self) -> bool {
        self.0.stopped()
    }

    /// Copies the parse state. Lexer caches stay shared.
    fn fork(&self) -> Option<Box<dyn Guide>> {
        Some(Box::new(self.clone()))
    }
}

#[cfg(feature = "guided")]
impl Guides for tessera_grammar::Vocab {
    fn guide(&self, format: &Format) -> Result<Box<dyn Guide>, Error> {
        let made = match format {
            Format::Object => self.object(),
            Format::Schema(schema) => self.schema(schema.clone()),
        };
        match made {
            Ok(matcher) => Ok(Box::new(GrammarGuide(matcher))),
            Err(e) => Err(Box::new(crate::api::Refused(
                e.to_string(),
                "response_format",
            ))),
        }
    }
}

/// Guides for a model's tokenizer, stop ids and mask words.
#[cfg(feature = "guided")]
pub fn guides(tokenizer: &Hf, stop: &[u32], words: usize) -> Result<Arc<dyn Guides>, Error> {
    let json = tokenizer.json()?;
    let vocab = tessera_grammar::Vocab::new(json.as_bytes(), stop, words * 32)?;
    Ok(Arc::new(vocab))
}

/// This build has no guides.
#[cfg(not(feature = "guided"))]
pub fn guides(_: &Hf, _: &[u32], _: usize) -> Result<Arc<dyn Guides>, Error> {
    Err("this build has no guided decoding: enable the `guided` feature".into())
}
