//! The `--tune` routes: explain, apply and measure recipes.

mod tuner;
#[cfg(test)]
mod tuner_test;

use crate::wire::{bad, refuse};
use crate::{Slot, reply};
use serde::Deserialize;
use serde_json::Value;
use tessera_tasks::api::{Model, Tune};
pub(crate) use tuner::{Tuner, reopen};

/// The body of a measure request.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Measure {
    /// Prompt tokens, so prefill runs at this many rows.
    prompt_tokens: usize,
    /// Tokens to decode after the prompt.
    tokens: usize,
}

/// Profiles one answer of `body`'s length on the model.
fn measure(m: &Model, tune: &dyn Tune, body: &[u8]) -> Result<Value, String> {
    let ask: Measure = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    let generator = m
        .generator
        .as_deref()
        .ok_or("the model does not generate")?;
    let words = "The quick brown fox jumps over the lazy dog. ".repeat(ask.prompt_tokens);
    let mut prompt = m.tokens.encode(&words).map_err(|e| e.to_string())?;
    prompt.truncate(ask.prompt_tokens.max(1));
    tune.measure(prompt, ask.tokens, generator)
}

/// Answers `path` with the model's tuner, or 404 without `--tune`.
pub(crate) fn route(slot: &Slot, method: &str, path: &str, body: &[u8]) -> crate::http::Response {
    reply(slot, |m| {
        let tune: &dyn Tune = m
            .tune
            .as_deref()
            .ok_or_else(|| refuse(404, "start the server with --tune", None))?;
        let failed = |e: String| bad(e, "recipe");
        match (method, path) {
            ("GET", "/tune/schema") => Ok(tune.schema()),
            ("GET", "/tune/recipe") => Ok(tune.recipe()),
            ("POST", "/tune/explain") => tune.explain(body).map_err(failed),
            ("POST", "/tune/apply") => tune.apply(body).map_err(failed),
            ("POST", "/tune/measure") => measure(m, tune, body).map_err(failed),
            _ => Err(refuse(404, "no such route", None)),
        }
    })
}
