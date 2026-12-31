//! Pure-Rust audio decoding, resampling, chunking and transcription.

mod diarize;
pub mod tower;

#[cfg(test)]
pub(crate) mod audio_test;
#[cfg(test)]
mod diarize_test;

use crate::Error;
use crate::api::{channel, collect};
use std::f64::consts::PI;
use std::io::Cursor;
use std::panic::catch_unwind;
use std::time::Instant;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{Decoder, DecoderOptions};
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use tessera_engine::metrics::enter_request;
use tessera_engine::progress::Unit;
use tessera_engine::{Cancel, Knobs};

pub use diarize::{
    AudioBody, AudioForm, AudioHooks, AudioOutcome, AudioSegment, DiarizeMode, format_clock,
    format_diarize, format_plain, group_words, handle_diarize, outcome_segments, run_audio,
};
use diarize::{parse_form, run_diarize};
pub use tower::AudioTower;

const SAMPLE_RATE: u32 = 16_000;

tessera_engine::metric_registry!(AUDIO = "audio");
tessera_engine::metric!(AUDIO_INPUT_US in AUDIO = Counter "tessera:audio_input_us_total", "Microseconds of input audio transcribed.");
tessera_engine::metric!(pub(super) DIARIZE_INPUT_US in AUDIO = Counter "tessera:diarize_input_us_total", "Microseconds of input audio diarized.");
tessera_engine::metric!(
    AUDIO_SECONDS = "tessera:audio_request_seconds",
    "Offline audio transcription duration in seconds.",
    1_000_000,
    [
        50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 15_000_000, 60_000_000
    ]
);
tessera_engine::metric!(
    pub(super) DIARIZE_SECONDS = "tessera:diarize_request_seconds",
    "Speaker diarization duration in seconds.",
    1_000_000,
    [100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 30_000_000, 60_000_000, 120_000_000]
);

pub(super) fn secs_to_us(secs: f64) -> u64 {
    if secs.is_finite() && secs > 0.0 {
        (secs * 1e6).round() as u64
    } else {
        0
    }
}

#[derive(Clone, Debug)]
struct AudioClip {
    samples: Vec<f32>,
    sample_rate: u32,
}

/// Turns symphonia panics on malformed files into errors.
fn decode_audio(
    bytes: &[u8],
    ext: Option<&str>,
    max_secs: Option<f64>,
) -> Result<AudioClip, Error> {
    let tried = catch_unwind(|| decode_clip(bytes, ext, max_secs));
    tried.map_err(|_| "audio file is malformed")?
}

fn decode_clip(bytes: &[u8], ext: Option<&str>, max_secs: Option<f64>) -> Result<AudioClip, Error> {
    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = ext {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("audio probe failed: {e}"))?;
    let mut format = probed.format;
    let (mut track_id, sample_rate, mut decoder) = open_track(&*format)?;

    // An HE-AAC sample entry can state twice the decoded rate.
    let mut rate = sample_rate;
    let mut samples = Vec::new();
    let mut buf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            // Each link of a chained Ogg file brings new tracks.
            Err(SymError::ResetRequired) => {
                let (id, link, next) = open_track(&*format)?;
                if link != rate && !samples.is_empty() {
                    return Err(format!("audio sample rate changes from {rate} to {link}").into());
                }
                (track_id, decoder) = (id, next);
                continue;
            }
            Err(e) => return Err(format!("audio read error: {e}").into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(format!("audio decode error: {e}").into()),
        };
        let spec = *decoded.spec();
        if spec.rate > 0 {
            rate = spec.rate;
        }
        let channels = spec.channels.count().max(1);
        let frames = decoded.frames();
        let sb =
            buf.get_or_insert_with(|| SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        if sb.capacity() < frames * channels {
            *sb = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        }
        sb.copy_interleaved_ref(decoded);
        let interleaved = sb.samples();
        if channels == 1 {
            samples.extend_from_slice(&interleaved[..frames]);
        } else {
            let inv = 1.0 / channels as f32;
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..channels {
                    sum += interleaved[f * channels + c];
                }
                samples.push(sum * inv);
            }
        }
        // Stated lengths can be wrong, so count decoded samples.
        if let Some(limit) = max_secs
            && samples.len() as f64 > (limit + 1e-6) * f64::from(rate)
        {
            return Err(format!("audio duration exceeds maximum of {limit:.0}s").into());
        }
    }
    if samples.is_empty() {
        return Err("audio decoded zero samples".into());
    }
    Ok(AudioClip {
        samples,
        sample_rate: rate,
    })
}

/// The first track with a sample rate: id, rate, decoder.
fn open_track(format: &dyn FormatReader) -> Result<(u32, u32, Box<dyn Decoder>), Error> {
    // MP4 and MOV list video tracks too, often first.
    let sound = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.sample_rate.is_some());
    let track = sound
        .or(format.default_track())
        .ok_or("audio is missing a default track")?;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or("audio missing sample rate")?;
    if sample_rate == 0 {
        return Err("audio has zero sample rate".into());
    }
    let decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("audio codec unsupported: {e}"))?;
    Ok((track.id, sample_rate, decoder))
}

/// Windowed-sinc resampling with `crossings` zero crossings a side.
fn resample(samples: &[f32], src_sr: u32, dst_sr: u32, crossings: usize) -> Vec<f32> {
    if src_sr == dst_sr || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = ratio.min(1.0);
    let half_taps = (crossings as f64 / cutoff).ceil() as isize;
    let n = samples.len() as isize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let lo = (center.floor() as isize - half_taps).max(0);
        let hi = (center.ceil() as isize + half_taps).min(n - 1);
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for j in lo..=hi {
            let x = center - j as f64;
            let t = x * cutoff;
            let sinc = if t.abs() < 1e-9 {
                1.0
            } else {
                let px = PI * t;
                px.sin() / px
            };
            let u = x / (half_taps as f64);
            let win = if u.abs() < 1.0 {
                0.5 * (1.0 + (PI * u).cos())
            } else {
                0.0
            };
            let w = sinc * win;
            acc += samples[j as usize] as f64 * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        });
    }
    out
}

/// Decodes audio bytes to `target_sr` mono PCM and duration.
pub fn decode_pcm_rate(
    bytes: &[u8],
    ext: Option<&str>,
    target_sr: u32,
    max_secs: Option<f64>,
    knobs: &Knobs,
) -> Result<(Vec<f32>, f64), Error> {
    let clip = decode_audio(bytes, ext, max_secs)?;
    let duration = clip.samples.len() as f64 / clip.sample_rate as f64;
    if let Some(limit) = max_secs
        && duration > limit + 1e-6
    {
        return Err(format!("audio duration {duration:.2}s exceeds maximum of {limit:.0}s").into());
    }
    let crossings = tessera_engine::audio_crossings(knobs);
    let mut pcm = resample(&clip.samples, clip.sample_rate, target_sr, crossings);
    for s in &mut pcm {
        *s = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    let out_dur = pcm.len() as f64 / target_sr as f64;
    Ok((pcm, out_dur))
}

/// Decodes audio bytes to 16 kHz mono PCM and duration.
pub(crate) fn decode_pcm(
    bytes: &[u8],
    ext: Option<&str>,
    knobs: &Knobs,
) -> Result<(Vec<f32>, f64), Error> {
    let clip = decode_audio(bytes, ext, None)?;
    let crossings = tessera_engine::audio_crossings(knobs);
    let pcm = resample(&clip.samples, clip.sample_rate, SAMPLE_RATE, crossings);
    let duration = pcm.len() as f64 / SAMPLE_RATE as f64;
    Ok((pcm, duration))
}

/// Cuts each chunk with its start sample offset.
fn split_spans(samples: &[f32], max_samples: usize, search: usize) -> Vec<(usize, &[f32])> {
    if samples.len() <= max_samples || max_samples == 0 {
        return vec![(0, samples)];
    }
    let search = search.min(max_samples / 3);
    let win = (SAMPLE_RATE as usize / 5).max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < samples.len() {
        let rem = samples.len() - start;
        if rem <= max_samples {
            chunks.push((start, &samples[start..]));
            break;
        }
        let hi = start + max_samples;
        let lo = hi.saturating_sub(search);
        let mut best_pos = hi;
        let mut best_energy = f64::INFINITY;
        let mut pos = lo;
        while pos + win <= hi {
            let mut energy = 0.0f64;
            for &s in &samples[pos..pos + win] {
                energy += (s as f64) * (s as f64);
            }
            if energy < best_energy {
                best_energy = energy;
                best_pos = pos + win / 2;
            }
            pos += win / 2;
        }
        chunks.push((start, &samples[start..best_pos]));
        start = best_pos;
    }
    chunks
}

/// Lowercase file extension extracted from an upload filename.
pub fn file_ext(filename: Option<&str>) -> Option<String> {
    let (_, ext) = filename?.rsplit_once('.')?;
    (!ext.is_empty()).then(|| ext.to_ascii_lowercase())
}

/// Result of transcribing an audio clip.
pub struct Transcription {
    pub text: String,
    pub language: Option<String>,
    pub duration: f64,
    pub words: Option<Vec<crate::api::WordTimestamp>>,
    pub segments: Vec<AudioSegment>,
}

/// Transcription failure mapped to HTTP status, message, and optional field.
#[derive(Debug)]
pub struct TranscribeError {
    pub status: u16,
    pub message: String,
    pub field: Option<&'static str>,
}

impl std::fmt::Display for TranscribeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TranscribeError {}

impl TranscribeError {
    pub(crate) fn bad(message: impl Into<String>, field: &'static str) -> Self {
        Self {
            status: 400,
            message: message.into(),
            field: Some(field),
        }
    }

    pub(crate) fn err(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            field: None,
        }
    }

    /// A model failure: refusals are 400, the rest 500.
    pub(crate) fn model(e: Error) -> Self {
        match e.downcast_ref::<crate::api::Refused>() {
            Some(r) => Self::bad(r.0.clone(), r.1),
            None => Self::err(500, e.to_string()),
        }
    }
}

const TEXT_MARK: &str = "<asr_text>";
const LANG_PREFIX: &str = "language ";

/// Strips an optional `language <name><asr_text>` prefix while streaming.
struct StreamFilter {
    buf: String,
    open: bool,
    emitted: bool,
    sep: bool,
}

impl StreamFilter {
    fn new(sep: bool) -> Self {
        Self {
            buf: String::new(),
            open: false,
            emitted: false,
            sep,
        }
    }

    fn emit(&mut self, piece: &str, out: &mut dyn FnMut(&str)) {
        let text = if self.emitted {
            piece
        } else {
            piece.trim_start()
        };
        if text.is_empty() {
            return;
        }
        if self.sep && !self.emitted {
            out(" ");
        }
        out(text);
        self.emitted = true;
    }

    fn push(&mut self, piece: &str, out: &mut dyn FnMut(&str)) {
        if self.open {
            self.emit(piece, out);
            return;
        }
        self.buf.push_str(piece);
        if let Some((_, rest)) = self.buf.split_once(TEXT_MARK) {
            let tail = rest.to_string();
            self.buf.clear();
            self.open = true;
            self.emit(&tail, out);
            return;
        }
        let trimmed = self.buf.trim_start();
        let maybe_lang = !trimmed.is_empty()
            && (LANG_PREFIX.starts_with(trimmed) || trimmed.starts_with(LANG_PREFIX))
            && trimmed.len() <= 64;
        if !trimmed.is_empty() && !maybe_lang {
            let text = std::mem::take(&mut self.buf);
            self.open = true;
            self.emit(&text, out);
        }
    }

    fn finish(&mut self, out: &mut dyn FnMut(&str)) {
        if !self.open && !self.buf.is_empty() {
            let text = std::mem::take(&mut self.buf);
            self.open = true;
            self.emit(&text, out);
        }
    }
}

/// Transcribes decoded PCM with live progress and streaming hooks.
pub(crate) fn transcribe_pcm(
    model: &crate::api::Model,
    form: &AudioForm,
    pcm: &[f32],
    duration: f64,
    hooks: &mut AudioHooks<'_>,
) -> Result<Transcription, TranscribeError> {
    let label = form.filename.as_deref().unwrap_or("audio");
    if let Some(asr) = model.stream_asr.as_ref()
        && model
            .generator
            .as_ref()
            .and_then(|g| g.audio_model())
            .is_none()
    {
        return transcribe_stream(asr.as_ref(), form, pcm, duration, label, hooks);
    }
    let generator = model.generator.as_ref().ok_or_else(|| {
        TranscribeError::err(400, "this model does not support audio transcription")
    })?;
    let codec = generator
        .audio_codec()
        .ok_or_else(|| TranscribeError::err(400, "this model has no audio encoder"))?;
    let profile = codec.profile();
    let forced_lang = match form.language.as_deref() {
        Some(raw) => Some(codec.language(raw).ok_or_else(|| {
            TranscribeError::bad(format!("unsupported language: {raw}"), "language")
        })?),
        None => None,
    };
    let started = Instant::now();
    let prompt_str = codec.prompt(form.prompt.as_deref(), forced_lang);
    let prompt_ids = model
        .tokens
        .encode(&prompt_str)
        .map_err(|e| TranscribeError::err(500, format!("encode prompt: {e}")))?;

    let chunks = match profile.chunk_samples {
        Some(max_samples) => {
            let ms = tessera_engine::audio_search_ms(&model.knobs);
            let search = (SAMPLE_RATE as usize).saturating_mul(ms) / 1000;
            split_spans(pcm, max_samples, search)
        }
        None => vec![(0, pcm)],
    };
    let total = (chunks.len() > 1).then_some(chunks.len() as u64);
    let step = hooks
        .progress
        .step(format!("transcribe {label}"), Unit::Items, total);
    let mut parts = Vec::with_capacity(chunks.len());
    let mut segments = Vec::with_capacity(chunks.len());
    let mut detected_lang = forced_lang.map(str::to_string);
    let mut emitted_any = false;
    for (start_sample, chunk) in chunks {
        if hooks.cancel.as_ref().is_some_and(Cancel::is_set) {
            return Err(TranscribeError::err(500, "transcription cancelled"));
        }
        let prep_guard = enter_request(0, true);
        let (expanded, visual) = generator
            .prepare_audio_until(prompt_ids.clone(), chunk, hooks.cancel.as_ref())
            .map_err(|e| TranscribeError::bad(e.to_string(), "file"))?;
        drop(prep_guard);
        let rem = model.info.context.saturating_sub(expanded.len());
        if rem == 0 {
            let (context, n) = (model.info.context, expanded.len());
            let why = format!(
                "This model's maximum context length is {context} tokens. However, the audio \
                 and prompt take {n} tokens, and the transcript needs at least 1 more."
            );
            return Err(TranscribeError::bad(why, "file"));
        }
        let max_tokens = match profile.max_tokens {
            Some(most) => rem.min(most),
            None => rem,
        };
        let params = crate::api::Params {
            max_tokens,
            sampling: tessera_engine::Sampling {
                temperature: form.temperature,
                ..tessera_engine::Sampling::default()
            },
            cancel: hooks.cancel.clone(),
            ..crate::api::Params::default()
        };
        let failed = |e: Error| TranscribeError::err(500, e.to_string());
        let (sink, steps) = channel();
        generator
            .generate_visual(expanded, Some(visual), params, sink)
            .map_err(failed)?;
        let mut filter = StreamFilter::new(emitted_any);
        let raw = collect(steps, &mut |piece| {
            if let Some(cb) = hooks.on_text.as_deref_mut() {
                filter.push(piece, cb);
            }
        })
        .map_err(failed)?
        .1;
        if let Some(cb) = hooks.on_text.as_deref_mut() {
            filter.finish(cb);
            emitted_any |= filter.emitted;
        }
        let (lang, text) = codec.parse(&raw, forced_lang);
        if detected_lang.is_none() {
            detected_lang = lang.clone();
        }
        if !text.is_empty() {
            let seg = AudioSegment {
                start: start_sample as f64 / SAMPLE_RATE as f64,
                end: (start_sample + chunk.len()) as f64 / SAMPLE_RATE as f64,
                speaker: None,
                text: Some(text.clone()),
                language: lang.or_else(|| detected_lang.clone()),
                words: None,
            };
            if let Some(cb) = hooks.on_segment.as_deref_mut() {
                cb(&seg);
            }
            segments.push(seg);
            parts.push(text);
        }
        step.advance(1);
    }
    step.finish();
    AUDIO_INPUT_US.add(secs_to_us(duration));
    AUDIO_SECONDS.observe(started.elapsed().as_micros() as u64);
    Ok(Transcription {
        text: parts.join(" "),
        language: detected_lang,
        duration,
        words: None,
        segments,
    })
}

fn transcribe_stream(
    asr: &dyn crate::api::StreamAsr,
    form: &AudioForm,
    pcm: &[f32],
    duration: f64,
    label: &str,
    hooks: &mut AudioHooks<'_>,
) -> Result<Transcription, TranscribeError> {
    let started = Instant::now();
    let cfg = crate::api::StreamAsrConfig {
        language: form.language.clone(),
        prompt: form.prompt.clone(),
        lookahead: None,
        cancel: hooks.cancel.clone(),
    };
    let (text, words) = if hooks.on_text.is_some() {
        let chunk_len = SAMPLE_RATE as usize;
        let total = pcm.len().div_ceil(chunk_len).max(1) as u64;
        let step = hooks
            .progress
            .step(format!("transcribe {label}"), Unit::Items, Some(total));
        let _running = enter_request(0, true);
        let mut stream = asr.open_stream(&cfg).map_err(TranscribeError::model)?;
        let mut text = String::new();
        for chunk in pcm.chunks(chunk_len) {
            let deltas = stream.push_pcm_16k(chunk).map_err(TranscribeError::model)?;
            for delta in deltas {
                if !delta.text.is_empty() {
                    if let Some(cb) = hooks.on_text.as_deref_mut() {
                        cb(&delta.text);
                    }
                    text.push_str(&delta.text);
                }
            }
            step.advance(1);
        }
        let tail = stream.flush().map_err(TranscribeError::model)?;
        if !tail.text.is_empty() {
            if let Some(cb) = hooks.on_text.as_deref_mut() {
                cb(&tail.text);
            }
            text.push_str(&tail.text);
        }
        let words = stream.turn_words(duration);
        drop(_running);
        step.finish();
        (text, words)
    } else {
        let step = hooks
            .progress
            .step(format!("transcribe {label}"), Unit::Items, None);
        let _running = enter_request(0, true);
        let res = asr.transcribe_words(pcm, &cfg);
        drop(_running);
        let pair = res.map_err(TranscribeError::model)?;
        step.finish();
        pair
    };
    AUDIO_INPUT_US.add(secs_to_us(duration));
    AUDIO_SECONDS.observe(started.elapsed().as_micros() as u64);
    let segments = if !words.is_empty() {
        group_words(&words, form.language.as_deref())
    } else if !text.is_empty() {
        vec![AudioSegment {
            start: 0.0,
            end: duration,
            speaker: None,
            text: Some(text.clone()),
            language: form.language.clone(),
            words: None,
        }]
    } else {
        Vec::new()
    };
    if let Some(cb) = hooks.on_segment.as_deref_mut() {
        for seg in &segments {
            cb(seg);
        }
    }
    Ok(Transcription {
        text,
        language: form.language.clone(),
        duration,
        words: (!words.is_empty()).then_some(words),
        segments,
    })
}

/// Decodes, chunks, and transcribes an audio upload.
pub(crate) fn transcribe_audio(
    model: &crate::api::Model,
    form: &AudioForm,
    cancel: Option<Cancel>,
) -> Result<Transcription, TranscribeError> {
    let (pcm, duration) = form.pcm(&model.knobs)?;
    let mut hooks = AudioHooks {
        cancel,
        ..AudioHooks::default()
    };
    transcribe_pcm(model, form, &pcm, duration, &mut hooks)
}

/// Parses, transcribes or diarizes, and formats `/v1/audio/transcriptions`.
pub fn handle_transcribe(
    model: &crate::api::Model,
    content_type: Option<&str>,
    body: &[u8],
    cancel: Option<Cancel>,
) -> Result<AudioBody, TranscribeError> {
    let ct = content_type.ok_or_else(|| TranscribeError::bad("missing Content-Type", "file"))?;
    let form = parse_form(ct, body)?;
    let wants_diarize = form.diarize || form.response_format.as_deref() == Some("diarized_json");
    if wants_diarize {
        let fmt = form.response_format.as_deref().unwrap_or("diarized_json");
        return run_diarize(model, &form, fmt, cancel);
    }
    let out = transcribe_audio(model, &form, cancel)?;
    let fmt = form.response_format.as_deref().unwrap_or("json");
    format_plain(&out, fmt)
}
