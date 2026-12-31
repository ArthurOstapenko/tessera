//! Multipart parsing, dispatch, and formatting for speaker diarization.

use super::{
    DIARIZE_INPUT_US, DIARIZE_SECONDS, TranscribeError, Transcription, decode_pcm, file_ext,
    secs_to_us, transcribe_pcm,
};
use crate::api::{Diarization, DiarizeRequest, Model, WordTimestamp};
use serde::Serialize;
use std::time::Instant;
use tessera_engine::metrics::enter_request;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{Cancel, Knobs};
use tessera_http::form::{multipart_parts, trim_field};

/// Parsed audio transcription or diarization request fields.
#[derive(Default)]
pub struct AudioForm {
    pub file: Vec<u8>,
    pub filename: Option<String>,
    pub ext: Option<String>,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub min_speakers: Option<usize>,
    pub max_speakers: Option<usize>,
    pub response_format: Option<String>,
    pub temperature: f32,
    pub timestamps: bool,
    pub diarize: bool,
}

impl AudioForm {
    /// The file as 16 kHz mono PCM, and its duration.
    pub(super) fn pcm(&self, knobs: &Knobs) -> Result<(Vec<f32>, f64), TranscribeError> {
        let decoded = decode_pcm(&self.file, self.ext.as_deref(), knobs);
        decoded.map_err(|e| TranscribeError::bad(e.to_string(), "file"))
    }
}

/// Controls whether transcription runs speaker diarization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiarizeMode {
    /// Diarize when supported, else fall back to plain ASR.
    Auto,
    /// Require speaker diarization and fail if unsupported.
    Require,
    /// Skip diarization even when the model supports it.
    Off,
}

/// One timed transcript segment with optional speaker and words.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AudioSegment {
    pub start: f64,
    pub end: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<WordTimestamp>>,
}

/// Live progress and streaming callbacks for offline audio runs.
#[derive(Default)]
pub struct AudioHooks<'a> {
    pub progress: Progress,
    pub on_decode: Option<&'a mut dyn FnMut(f64)>,
    pub on_text: Option<&'a mut dyn FnMut(&str)>,
    pub on_segment: Option<&'a mut dyn FnMut(&AudioSegment)>,
    /// Set when the caller leaves, to stop the run.
    pub cancel: Option<Cancel>,
}

/// Output from [`run_audio`], either diarized or plain text.
pub enum AudioOutcome {
    Diarized(Diarization),
    Plain(Transcription),
}

/// Rendered HTTP body for one audio response.
#[derive(Debug)]
pub struct AudioBody {
    pub content_type: &'static str,
    pub bytes: Vec<u8>,
}

impl AudioBody {
    fn json(bytes: Vec<u8>) -> Self {
        let content_type = "application/json";
        Self {
            content_type,
            bytes,
        }
    }

    fn text(bytes: Vec<u8>) -> Self {
        let content_type = "text/plain; charset=utf-8";
        Self {
            content_type,
            bytes,
        }
    }

    fn jsonl(bytes: Vec<u8>) -> Self {
        let content_type = "application/x-ndjson";
        Self {
            content_type,
            bytes,
        }
    }

    /// `value` as a JSON body.
    fn encode(value: &impl Serialize) -> Result<Self, TranscribeError> {
        let bytes = serde_json::to_vec(value)
            .map_err(|e| TranscribeError::err(500, format!("encode diarization: {e}")))?;
        Ok(Self::json(bytes))
    }
}

/// The error for a format this route lacks.
fn unsupported(format: &str) -> TranscribeError {
    let why = format!("unsupported response_format: {format}");
    TranscribeError::bad(why, "response_format")
}

fn parse_speakers(raw: &str, field: &'static str) -> Result<usize, TranscribeError> {
    match raw.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(TranscribeError::bad(
            format!("{field} must be a positive integer"),
            field,
        )),
    }
}

fn parse_bool(raw: &str, field: &'static str) -> Result<bool, TranscribeError> {
    match raw.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(TranscribeError::bad(
            format!("{field} must be true or false"),
            field,
        )),
    }
}

fn bad_temp() -> TranscribeError {
    TranscribeError::bad("temperature must be non-negative", "temperature")
}

fn check_format(fmt: &str) -> Result<(), TranscribeError> {
    match fmt {
        "json" | "jsonl" | "verbose_json" | "diarized_json" | "text" | "rttm" => Ok(()),
        other => Err(unsupported(other)),
    }
}

fn validate_form(form: &AudioForm) -> Result<(), TranscribeError> {
    let fail = |why: &str, field| Err(TranscribeError::bad(why, field));
    if form.min_speakers == Some(0) {
        return fail("min_speakers must be a positive integer", "min_speakers");
    }
    if form.max_speakers == Some(0) {
        return fail("max_speakers must be a positive integer", "max_speakers");
    }
    if let (Some(min), Some(max)) = (form.min_speakers, form.max_speakers)
        && min > max
    {
        return fail("min_speakers cannot exceed max_speakers", "min_speakers");
    }
    if !form.temperature.is_finite() || form.temperature < 0.0 {
        return Err(bad_temp());
    }
    Ok(())
}

/// Parses an audio transcription or diarization multipart form body.
pub(crate) fn parse_form(content_type: &str, body: &[u8]) -> Result<AudioForm, TranscribeError> {
    let parts = multipart_parts(content_type, body).map_err(|e| TranscribeError::bad(e, "file"))?;
    let (mut file, mut form) = (None, AudioForm::default());
    let refuse = |field: &'static str| {
        let why = format!("{field} is not supported");
        Err(TranscribeError::bad(why, field))
    };
    for part in parts {
        if part.name == "file" {
            form.filename = part.filename.map(str::to_string);
            form.ext = file_ext(part.filename);
            file = Some(part.data.to_vec());
            continue;
        }
        let f = &mut form;
        match (part.name, trim_field(part.data)) {
            ("language", v) => f.language = v.or(f.language.take()),
            ("prompt", v) => f.prompt = v.or(f.prompt.take()),
            ("min_speakers", Some(s)) => f.min_speakers = Some(parse_speakers(&s, "min_speakers")?),
            ("max_speakers", Some(s)) => f.max_speakers = Some(parse_speakers(&s, "max_speakers")?),
            ("response_format", v) => f.response_format = v.or(f.response_format.take()),
            ("temperature", Some(s)) => f.temperature = s.parse().map_err(|_| bad_temp())?,
            ("timestamps", Some(s)) => f.timestamps = parse_bool(&s, "timestamps")?,
            ("diarize", Some(s)) => f.diarize = parse_bool(&s, "diarize")?,
            ("timestamp_granularities[]" | "timestamp_granularities", Some(s))
                if s.eq_ignore_ascii_case("word") =>
            {
                f.timestamps = true
            }
            ("known_speaker_names[]" | "known_speaker_names", Some(_)) => {
                return refuse("known_speaker_names");
            }
            ("known_speaker_references[]" | "known_speaker_references", Some(_)) => {
                return refuse("known_speaker_references");
            }
            _ => {}
        }
    }
    form.file = file.ok_or_else(|| TranscribeError::bad("missing audio file field", "file"))?;
    validate_form(&form)?;
    Ok(form)
}

/// Formats seconds as `MM:SS.ss` with centisecond rounding carry.
pub fn format_clock(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "00:00.00".into();
    }
    let cs = (secs * 100.0).round() as u64;
    let mins = cs / 6000;
    let rem = cs % 6000;
    format!("{mins:02}:{:02}.{:02}", rem / 100, rem % 100)
}

/// Groups timed words into sentence or pause segments.
pub fn group_words(words: &[WordTimestamp], language: Option<&str>) -> Vec<AudioSegment> {
    let mut out = Vec::new();
    let mut cur: Vec<WordTimestamp> = Vec::new();
    let flush = |cur: &mut Vec<WordTimestamp>, out: &mut Vec<AudioSegment>| {
        if cur.is_empty() {
            return;
        }
        let start = cur[0].start;
        let end = cur.last().map_or(start, |w| w.end);
        let text = cur
            .iter()
            .map(|w| w.word.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        out.push(AudioSegment {
            start,
            end,
            speaker: None,
            text: Some(text),
            language: language.map(str::to_string),
            words: Some(std::mem::take(cur)),
        });
    };
    for word in words {
        if let Some(prev) = cur.last() {
            let gap = word.start - prev.end;
            let span = word.end - cur[0].start;
            let ends_sentence = prev.word.ends_with(['.', '?', '!']);
            if gap >= 1.0 || ends_sentence || span > 15.0 {
                flush(&mut cur, &mut out);
            }
        }
        cur.push(word.clone());
    }
    flush(&mut cur, &mut out);
    out
}

/// Timed segments of a plain transcription.
fn plain_segments(out: &Transcription) -> Vec<AudioSegment> {
    if !out.segments.is_empty() {
        return out.segments.clone();
    }
    if let Some(words) = &out.words {
        return group_words(words, out.language.as_deref());
    }
    if !out.text.is_empty() {
        return vec![AudioSegment {
            start: 0.0,
            end: out.duration,
            speaker: None,
            text: Some(out.text.clone()),
            language: out.language.clone(),
            words: None,
        }];
    }
    Vec::new()
}

/// Converts any audio outcome into timed JSONL-ready segments.
pub fn outcome_segments(outcome: &AudioOutcome) -> Vec<AudioSegment> {
    match outcome {
        AudioOutcome::Diarized(out) => {
            if out.segments.is_empty() {
                if let Some(text) = out.text.as_ref().filter(|t| !t.is_empty()) {
                    return vec![AudioSegment {
                        start: 0.0,
                        end: out.duration,
                        speaker: None,
                        text: Some(text.clone()),
                        language: out.language.clone(),
                        words: None,
                    }];
                }
                return Vec::new();
            }
            let mut segs = Vec::with_capacity(out.segments.len());
            for seg in &out.segments {
                segs.push(AudioSegment {
                    start: seg.start,
                    end: seg.end,
                    speaker: Some(seg.speaker.clone()),
                    text: seg.text.clone(),
                    language: out.language.clone(),
                    words: seg.words.clone(),
                });
            }
            segs
        }
        AudioOutcome::Plain(out) => plain_segments(out),
    }
}

/// Runs the model's speaker diarizer on decoded PCM.
fn diarize_pcm(
    model: &Model,
    form: &AudioForm,
    pcm_16k: Vec<f32>,
    duration: f64,
    format: &str,
    hooks: &mut AudioHooks<'_>,
) -> Result<Diarization, TranscribeError> {
    let diarizer = model
        .diarize
        .as_ref()
        .ok_or_else(|| TranscribeError::err(404, "the model does not diarize audio"))?;
    let label = form.filename.as_deref().unwrap_or("audio");
    let verb = if model.generator.is_some() || model.stream_asr.is_some() {
        "transcribe & diarize"
    } else {
        "diarize"
    };
    let step = hooks
        .progress
        .step(format!("{verb} {label}"), Unit::Items, None);
    let started = Instant::now();
    let req = DiarizeRequest {
        pcm_16k,
        duration,
        language: form.language.clone(),
        prompt: form.prompt.clone(),
        min_speakers: form.min_speakers,
        max_speakers: form.max_speakers,
        response_format: format.to_string(),
        temperature: form.temperature,
        timestamps: form.timestamps,
    };
    let _running = enter_request(0, model.generator.is_none());
    let res = diarizer.diarize_until(&req, hooks.cancel.as_ref());
    let res = res.map_err(TranscribeError::model);
    drop(_running);
    let out = res?;
    step.finish();
    DIARIZE_INPUT_US.add(secs_to_us(duration));
    DIARIZE_SECONDS.observe(started.elapsed().as_micros() as u64);
    if let Some(cb) = hooks.on_segment.as_deref_mut() {
        for seg in &outcome_segments(&AudioOutcome::Diarized(out.clone())) {
            cb(seg);
        }
    }
    Ok(out)
}

/// Decodes audio and runs the model's speaker diarizer.
pub(crate) fn diarize_audio(
    model: &Model,
    form: &AudioForm,
    format: &str,
    cancel: Option<Cancel>,
) -> Result<Diarization, TranscribeError> {
    if model.diarize.is_none() {
        return Err(TranscribeError::err(
            404,
            "the model does not diarize audio",
        ));
    }
    let (pcm_16k, duration) = form.pcm(&model.knobs)?;
    let mut hooks = AudioHooks {
        cancel,
        ..AudioHooks::default()
    };
    diarize_pcm(model, form, pcm_16k, duration, format, &mut hooks)
}

/// Decodes, diarizes, and formats an audio request.
pub(crate) fn run_diarize(
    model: &Model,
    form: &AudioForm,
    format: &str,
    cancel: Option<Cancel>,
) -> Result<AudioBody, TranscribeError> {
    check_format(format)?;
    let out = diarize_audio(model, form, format, cancel)?;
    format_diarize(&out, format, &model.info.name, form.filename.as_deref())
}

/// Runs diarized or plain transcription with live hooks.
pub fn run_audio(
    model: &Model,
    form: &AudioForm,
    mode: DiarizeMode,
    format: &str,
    hooks: &mut AudioHooks<'_>,
) -> Result<AudioOutcome, TranscribeError> {
    check_format(format)?;
    validate_form(form)?;
    let use_diarize = match mode {
        DiarizeMode::Require => true,
        DiarizeMode::Off => false,
        DiarizeMode::Auto => model.diarize.is_some(),
    };
    if use_diarize && model.diarize.is_none() {
        return Err(TranscribeError::err(
            404,
            "the model does not diarize audio",
        ));
    }
    if !use_diarize && matches!(format, "diarized_json" | "rttm") {
        let msg = match mode {
            DiarizeMode::Off => format!("format {format} requires diarization"),
            DiarizeMode::Auto => format!("format {format} requires a diarizing model"),
            DiarizeMode::Require => unreachable!(),
        };
        return Err(TranscribeError::bad(msg, "response_format"));
    }
    let label = form.filename.as_deref().unwrap_or("audio");
    let dec = hooks
        .progress
        .step(format!("decode {label}"), Unit::Items, None);
    let (pcm, duration) = form.pcm(&model.knobs)?;
    dec.finish();
    if let Some(cb) = hooks.on_decode.as_deref_mut() {
        cb(duration);
    }
    if use_diarize {
        return diarize_pcm(model, form, pcm, duration, format, hooks).map(AudioOutcome::Diarized);
    }
    transcribe_pcm(model, form, &pcm, duration, hooks).map(AudioOutcome::Plain)
}

#[derive(Serialize)]
struct Verbose<'a> {
    task: &'static str,
    model: &'a str,
    #[serde(flatten)]
    result: &'a Diarization,
}

#[derive(Serialize)]
struct DiarizedSeg<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    id: String,
    start: f64,
    end: f64,
    text: &'a str,
    speaker: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<&'a [WordTimestamp]>,
}

#[derive(Serialize)]
struct DiarizedJson<'a> {
    task: &'static str,
    duration: f64,
    text: String,
    segments: Vec<DiarizedSeg<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<Vec<&'a WordTimestamp>>,
}

#[derive(Serialize)]
struct VerboseSeg<'a> {
    id: usize,
    start: f64,
    end: f64,
    text: Option<&'a str>,
}

fn rttm_token(raw: &str, fallback: &str) -> String {
    let clean: String = raw
        .trim()
        .chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect();
    if clean.is_empty() {
        fallback.to_string()
    } else {
        clean
    }
}

fn rttm_id(filename: Option<&str>) -> String {
    let base = filename
        .and_then(|f| f.rsplit(['/', '\\']).next())
        .unwrap_or_default();
    let stem = base.rsplit_once('.').map_or(base, |(s, _)| s);
    rttm_token(stem, "audio")
}

fn format_text(out: &Diarization) -> String {
    let mut lines = Vec::with_capacity(out.segments.len());
    for seg in &out.segments {
        let line = match seg.text.as_deref() {
            Some(text) => format!(
                "[{:.2} - {:.2}] {}: {text}",
                seg.start, seg.end, seg.speaker
            ),
            None => format!("[{:.2} - {:.2}] {}", seg.start, seg.end, seg.speaker),
        };
        lines.push(line);
    }
    lines.join("\n")
}

fn format_rttm(out: &Diarization, filename: Option<&str>) -> String {
    let file_id = rttm_id(filename);
    let mut lines = Vec::with_capacity(out.segments.len());
    for seg in &out.segments {
        let dur = (seg.end - seg.start).max(0.0);
        let spk = rttm_token(&seg.speaker, "SPEAKER_00");
        lines.push(format!(
            "SPEAKER {file_id} 1 {:.3} {:.3} <NA> <NA> {spk} <NA> <NA>",
            seg.start, dur
        ));
    }
    lines.join("\n")
}

fn format_openai(out: &Diarization) -> Result<AudioBody, TranscribeError> {
    let text = match out.text.as_deref() {
        Some(t) => t.to_string(),
        None => {
            let mut parts = Vec::new();
            for seg in &out.segments {
                if let Some(t) = seg.text.as_deref()
                    && !t.is_empty()
                {
                    parts.push(t);
                }
            }
            parts.join(" ")
        }
    };
    let mut segments = Vec::with_capacity(out.segments.len());
    let mut all_words: Vec<&WordTimestamp> = Vec::new();
    for (i, seg) in out.segments.iter().enumerate() {
        let seg_words = seg.words.as_deref();
        if let Some(ws) = seg_words {
            all_words.extend(ws.iter());
        }
        segments.push(DiarizedSeg {
            kind: "transcript.text.segment",
            id: format!("seg_{:03}", i + 1),
            start: seg.start,
            end: seg.end,
            text: seg.text.as_deref().unwrap_or(""),
            speaker: &seg.speaker,
            words: seg_words,
        });
    }
    let body = DiarizedJson {
        task: "transcribe",
        duration: out.duration,
        text,
        segments,
        words: (!all_words.is_empty()).then_some(all_words),
    };
    AudioBody::encode(&body)
}

fn format_jsonl(segments: &[AudioSegment]) -> Result<AudioBody, TranscribeError> {
    let mut bytes = Vec::new();
    for seg in segments {
        serde_json::to_writer(&mut bytes, seg)
            .map_err(|e| TranscribeError::err(500, format!("encode jsonl: {e}")))?;
        bytes.push(b'\n');
    }
    Ok(AudioBody::jsonl(bytes))
}

/// Formats a plain transcription result into a response body.
pub fn format_plain(out: &Transcription, format: &str) -> Result<AudioBody, TranscribeError> {
    let lang = out.language.as_deref().unwrap_or_default();
    match format {
        "text" => Ok(AudioBody::text(out.text.as_bytes().to_vec())),
        "jsonl" => format_jsonl(&plain_segments(out)),
        "verbose_json" => {
            let segs = plain_segments(out);
            let mut segments = Vec::with_capacity(segs.len());
            for (id, seg) in segs.iter().enumerate() {
                segments.push(VerboseSeg {
                    id,
                    start: seg.start,
                    end: seg.end,
                    text: seg.text.as_deref(),
                });
            }
            let mut v = serde_json::json!({
                "task": "transcribe",
                "language": lang,
                "duration": out.duration,
                "text": out.text,
                "segments": segments,
            });
            if let Some(words) = &out.words {
                v["words"] = serde_json::to_value(words)
                    .map_err(|e| TranscribeError::err(500, format!("encode words: {e}")))?;
            }
            Ok(AudioBody::json(v.to_string().into_bytes()))
        }
        "json" => {
            let text = serde_json::json!({ "text": out.text });
            Ok(AudioBody::json(text.to_string().into_bytes()))
        }
        other => Err(unsupported(other)),
    }
}

/// Formats a diarization result into an HTTP response body.
pub fn format_diarize(
    out: &Diarization,
    format: &str,
    model: &str,
    filename: Option<&str>,
) -> Result<AudioBody, TranscribeError> {
    match format {
        "json" => AudioBody::encode(out),
        "jsonl" => format_jsonl(&outcome_segments(&AudioOutcome::Diarized(out.clone()))),
        "verbose_json" => AudioBody::encode(&Verbose {
            task: "diarize",
            model,
            result: out,
        }),
        "diarized_json" => format_openai(out),
        "text" => Ok(AudioBody::text(format_text(out).into_bytes())),
        "rttm" => Ok(AudioBody::text(format_rttm(out, filename).into_bytes())),
        other => Err(unsupported(other)),
    }
}

/// Parses, diarizes, and formats a `/v1/diarize` request body.
pub fn handle_diarize(
    model: &Model,
    content_type: Option<&str>,
    body: &[u8],
    cancel: Option<Cancel>,
) -> Result<AudioBody, TranscribeError> {
    if model.diarize.is_none() {
        return Err(TranscribeError::err(
            404,
            "the model does not diarize audio",
        ));
    }
    let ct = content_type.ok_or_else(|| TranscribeError::bad("missing Content-Type", "file"))?;
    let form = parse_form(ct, body)?;
    let fmt = form.response_format.as_deref().unwrap_or("json");
    run_diarize(model, &form, fmt, cancel)
}
