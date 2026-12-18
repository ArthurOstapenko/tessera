//! Image answers as OpenAI image events, picture by picture.

use crate::fields::background;
use crate::http::{failure, picture};
use crate::ideogram::request::prompts;
use crate::ideogram::schedule::{PIXELS_PER_OUTPUT_TOKEN, PIXELS_PER_REF_TOKEN};
use serde_json::{Value, json};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use tessera_http::{Body, Events, Response, base64};
use tessera_tasks::Error;
use tessera_tasks::api::{GenerateImage, Image, ImageRequest, Painted, ReservedImages, Shown};
use tessera_tasks::png::{Format, encode_as};

/// The pictures of a running job, then its result.
enum Note {
    Shown(Box<Shown>),
    Done(Result<ReservedImages, Error>),
}

/// The job's reservation, kept until the last event is written.
type Held = Arc<Mutex<Option<Box<dyn Send>>>>;

/// Streams `req` once queued. Earlier errors answer as JSON.
pub(crate) fn stream(paint: &dyn GenerateImage, req: &ImageRequest, created: u64) -> Response {
    let started = match paint.start(req) {
        Ok(started) => started,
        Err(e) => return failure(&e),
    };
    let (out, events) = channel();
    let (note, notes) = channel();
    let held = Held::default();
    let kind = match prompts(req).iter().all(|(_, refs)| refs.is_empty()) {
        true => "image_generation",
        false => "image_edit",
    };
    let writer = Writer {
        kind,
        format: req.format,
        created,
        out,
        next: 0,
        sequence: 0,
        waiting: Vec::new(),
    };
    let kept = held.clone();
    std::thread::spawn(move || writer.forward(notes, &kept));
    std::thread::spawn(move || {
        let shown = note.clone();
        let done = started.run(Box::new(move |s| {
            drop(shown.send(Note::Shown(Box::new(s))))
        }));
        drop(note.send(Note::Done(done)));
    });
    Response::new(200, Body::Events(Events::guarded(events, held)))
}

/// Encodes a stream's events and sends them in answer order.
struct Writer {
    kind: &'static str,
    format: Format,
    created: u64,
    out: Sender<String>,
    /// The first picture without its completed event.
    next: usize,
    sequence: u64,
    /// Events of later pictures, with whether each completes one.
    waiting: Vec<(usize, Value, bool)>,
}

impl Writer {
    fn forward(mut self, notes: Receiver<Note>, held: &Mutex<Option<Box<dyn Send>>>) {
        for note in notes {
            let written = match note {
                Note::Shown(shown) => match *shown {
                    Shown::Partial { of, index, image } => self.partial(of, index, &image),
                    Shown::Final { of, painted } => self.complete(of, &painted),
                },
                Note::Done(Ok((painted, guard))) => {
                    *held.lock().unwrap_or_else(PoisonError::into_inner) = Some(guard);
                    let mut rest = painted.iter().enumerate().skip(self.next);
                    rest.try_for_each(|(of, p)| self.complete(of, p))
                }
                Note::Done(Err(e)) => Err(e),
            };
            if let Err(e) = written {
                let Body::Full { bytes, .. } = failure(&e).body else {
                    return;
                };
                let body = serde_json::from_slice::<Value>(&bytes);
                let message = || json!({"error": {"message": e.to_string()}});
                let mut error = body.unwrap_or_else(|_| message());
                error["type"] = json!("error");
                return self.write(error);
            }
        }
    }

    /// The fields every event of `image` has.
    fn event(&self, image: &Image, what: &str) -> Value {
        json!({"type": format!("{}.{what}", self.kind), "created_at": self.created,
            "size": format!("{}x{}", image.width, image.height), "quality": "auto",
            "background": background(image), "output_format": self.format.name()})
    }

    /// Sends partial picture `index` of picture `of`.
    fn partial(&mut self, of: usize, index: usize, image: &Image) -> Result<(), Error> {
        let mut event = self.event(image, "partial_image");
        event["b64_json"] = json!(base64(&encode_as(image, self.format)?));
        event["partial_image_index"] = json!(index);
        self.put(of, event, false);
        Ok(())
    }

    /// Sends picture `of` as a completed event, with its usage.
    fn complete(&mut self, of: usize, painted: &Painted) -> Result<(), Error> {
        let mut event = self.event(&painted.image, "completed");
        let Value::Object(fields) = picture(painted, self.format)? else {
            return Err("an image answer is not a JSON object".into());
        };
        if let Some(event) = event.as_object_mut() {
            event.extend(fields);
        }
        event["usage"] = usage(std::slice::from_ref(painted))?;
        self.put(of, event, true);
        Ok(())
    }

    /// Sends `event` of picture `of` after earlier pictures complete.
    fn put(&mut self, of: usize, event: Value, ends: bool) {
        if of != self.next {
            return self.waiting.push((of, event, ends));
        }
        self.write(event);
        if ends {
            self.next += 1;
            for (of, event, ends) in std::mem::take(&mut self.waiting) {
                self.put(of, event, ends);
            }
        }
    }

    fn write(&mut self, mut event: Value) {
        event["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        let kind = event["type"].as_str().unwrap_or("error").to_string();
        // A gone client drops the receiver, and its job stops.
        drop(self.out.send(format!("event: {kind}\ndata: {event}")));
    }
}

/// OpenAI's token counts: caption, reference and output latent tokens.
pub(crate) fn usage(painted: &[Painted]) -> Result<Value, Error> {
    /// The render fields that tokens count.
    #[derive(serde::Deserialize)]
    struct Counted {
        text_tokens: usize,
        references: Vec<(usize, usize)>,
        generated: (usize, usize),
    }
    let (mut text, mut image, mut output) = (0, 0, 0);
    for p in painted {
        let Some(render) = p.info.get("render") else {
            return Ok(Value::Null);
        };
        let info: Counted = serde_json::from_value(render.clone())?;
        text += info.text_tokens;
        for (x, y) in info.references {
            image += x * y / PIXELS_PER_REF_TOKEN.pow(2);
        }
        let (w, h) = info.generated;
        output += w * h / PIXELS_PER_OUTPUT_TOKEN.pow(2);
    }
    Ok(
        json!({"input_tokens": text + image, "output_tokens": output,
        "input_tokens_details": {"image_tokens": image, "text_tokens": text},
        "total_tokens": text + image + output}),
    )
}
