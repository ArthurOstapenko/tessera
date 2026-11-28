//! Health checks and streamed completions over HTTP.

use crate::Failure;
use serde::Deserialize;
use serde::de::{Deserializer, IgnoredAny, SeqAccess, Visitor};
use std::borrow::Cow;
use std::fmt;
use std::io::{BufRead, BufReader};
use std::time::Instant;

/// One completion, from the client's side.
pub(crate) struct Sample {
    pub tokens: usize,
    pub ttft_ms: f64,
    pub latency_ms: f64,
}

/// First choice's `finish_reason`, decoded without allocating a `Vec`.
struct FirstChoice(bool);

impl<'de> Deserialize<'de> for FirstChoice {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FirstVisitor;

        impl<'de> Visitor<'de> for FirstVisitor {
            type Value = FirstChoice;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a sequence of choices")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let first: Option<Choice<'de>> = seq.next_element()?;
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(FirstChoice(first.and_then(|c| c.finish_reason).is_some()))
            }
        }

        deserializer.deserialize_seq(FirstVisitor)
    }
}

/// One `data:` chunk. The last choice carries a reason.
#[derive(Deserialize)]
struct Piece {
    choices: FirstChoice,
}

#[derive(Deserialize)]
struct Choice<'a> {
    #[serde(borrow)]
    finish_reason: Option<Cow<'a, str>>,
}

/// Whether one SSE JSON chunk marks completion via `finish_reason`.
fn chunk_finished(data: &str) -> Result<bool, serde_json::Error> {
    let piece: Piece = serde_json::from_str(data)?;
    Ok(piece.choices.0)
}

/// The response, or its status and body as the error.
fn send(request: ureq::Request, body: Option<&str>) -> Result<ureq::Response, Failure> {
    let sent = match body {
        Some(body) => request
            .set("Content-Type", "application/json")
            .send_string(body),
        None => request.call(),
    };
    match sent {
        Ok(response) => Ok(response),
        Err(ureq::Error::Status(code, response)) => {
            let text = response.into_string().unwrap_or_default();
            Err(format!("HTTP {code}: {text}").into())
        }
        Err(e) => Err(e.into()),
    }
}

pub(crate) fn health(agent: &ureq::Agent, url: &str) -> Result<(), Failure> {
    // A status other than 200 is an error here.
    send(agent.get(&format!("{url}/health")), None)?;
    Ok(())
}

/// Streams one completion. Times the first token and the end.
pub(crate) fn complete(agent: &ureq::Agent, url: &str, body: &str) -> Result<Sample, Failure> {
    let start = Instant::now();
    let response = send(agent.post(&format!("{url}/v1/completions")), Some(body))?;
    if response.content_type() != "text/event-stream" {
        return Err("expected text/event-stream".into());
    }
    let (mut tokens, mut first, mut done) = (0, None, None);
    let mut reader = BufReader::new(response.into_reader());
    let mut line = String::with_capacity(256);
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let raw = line.strip_suffix('\n').unwrap_or(&line);
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        let Some(data) = raw.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim_start();
        if data == "[DONE]" {
            break;
        }
        if done.is_some() {
            return Err("data after stream completion".into());
        }
        let finished = chunk_finished(data)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        match finished {
            true => done = Some(ms),
            false => {
                tokens += 1;
                first.get_or_insert(ms);
            }
        }
    }
    let latency_ms = done.ok_or("stream ended without finish_reason")?;
    Ok(Sample {
        tokens,
        ttft_ms: first.unwrap_or(latency_ms),
        latency_ms,
    })
}
