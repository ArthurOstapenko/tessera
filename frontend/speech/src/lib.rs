//! Drama-3 and Qwen3-TTS speech routes, voices, and runtime.

mod http;
mod prompt;
mod qwen3_tts;
mod runtime;
mod sched;
mod voices;
mod wav;

#[cfg(test)]
mod speech_test;

pub use http::route;
pub use runtime::{Loaded, open};
