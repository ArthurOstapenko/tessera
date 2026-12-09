//! Word timestamp assembly from RNN-T token frames.

use tessera_tokenize::hf::Hf;

/// One decoded word with start and end times in seconds.
#[derive(Clone, Debug, PartialEq)]
pub struct TimedWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// Incremental text and token output from one step or flush.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AsrDelta {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub token_frames: Vec<usize>,
    pub is_final: bool,
}

/// Full offline inference outputs for parity verification and transcription.
#[derive(Clone, Debug)]
pub struct OfflineOutput {
    pub mel: Vec<f32>,
    pub mel_frames: usize,
    pub enc_hidden: Vec<f32>,
    pub enc_proj: Vec<f32>,
    pub enc_frames: usize,
    pub token_ids: Vec<u32>,
    pub token_frames: Vec<usize>,
    pub words: Vec<TimedWord>,
    pub text: String,
}

/// Assembles per-word timestamps from `(token_ids, token_frames)`.
pub(crate) fn words_from_tokens(
    tokenizer: &Hf,
    token_ids: &[u32],
    token_frames: &[usize],
    frame_sec: f64,
    audio_dur: f64,
) -> Vec<TimedWord> {
    if token_ids.is_empty() || token_ids.len() != token_frames.len() {
        return Vec::new();
    }
    let mut groups: Vec<(Vec<u32>, usize, usize)> = Vec::new();
    for (&tok, &frame) in token_ids.iter().zip(token_frames) {
        let piece = tokenizer.piece(tok).unwrap_or_default();
        let starts_word = piece.starts_with('\u{2581}')
            || piece.starts_with('\u{0120}')
            || piece.starts_with(char::is_whitespace);
        if starts_word || groups.is_empty() {
            groups.push((vec![tok], frame, frame));
        } else if let Some(last) = groups.last_mut() {
            last.0.push(tok);
            last.2 = last.2.max(frame);
        }
    }
    let mut words = Vec::with_capacity(groups.len());
    for (ids, f0, f1) in groups {
        let decoded = tokenizer.decode(&ids);
        let parts: Vec<&str> = decoded.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        let start = (f0 as f64 * frame_sec).min(audio_dur);
        let raw_end = ((f1 + 1) as f64 * frame_sec).min(audio_dur).max(start);
        if parts.len() == 1 {
            words.push(TimedWord {
                word: parts[0].to_string(),
                start,
                end: raw_end,
            });
            continue;
        }
        let total_chars: usize = parts.iter().map(|p| p.chars().count().max(1)).sum();
        let span = (raw_end - start).max(0.0);
        let mut cursor = start;
        for part in parts {
            let frac = part.chars().count().max(1) as f64 / total_chars as f64;
            let next = (cursor + span * frac).min(raw_end);
            words.push(TimedWord {
                word: part.to_string(),
                start: cursor,
                end: next,
            });
            cursor = next;
        }
    }
    words
}
