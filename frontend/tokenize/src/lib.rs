//! Text to tokens: Hugging Face vocabularies and spaCy's rules.

pub mod hf;
#[cfg(test)]
mod hf_test;
pub mod spacy;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
