//! Drama-3 prompt formatting, voice store, WAV encoding, and HTTP routes.

mod http;
mod prompt;
mod voices;
mod wav;

#[cfg(test)]
mod speech_test;

pub use http::route;
