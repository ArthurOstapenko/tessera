//! Persistent clause streams for live Qwen3-TTS replies.

use super::{Cmd, Q3Audio, Q3Model, Worker};
use crate::voices::{self, VoiceRecord};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::mpsc;
use tessera_tasks::Error;
use tessera_tasks::api::{
    SpeechClauses, SpeechInfo, SpeechParams, SpeechSink, SpeechStep, TextSpeechReq,
};

/// Maximum seconds of first-clause audio kept for default voice locking.
const LOCK_SECONDS: usize = 6;
/// Minimum voiced frames before locking a default speaker embedding.
const LOCK_MIN_FRAMES: usize = 15;
/// Minimum RMS level to accept a default lock clip.
const LOCK_MIN_RMS: f32 = 0.005;

/// Speaker and ICL conditioning carried across a reply's clauses.
#[derive(Clone, Default)]
pub(super) struct Voice {
    pub speaker: Option<Vec<f32>>,
    pub ref_text: Option<String>,
    pub ref_codes: Option<Vec<u32>>,
}

/// One reserved slot's queued clauses and optional voice lock buffer.
pub(super) struct Stream {
    pub id: u64,
    pub voice: Voice,
    pub params: SpeechParams,
    pub queued: VecDeque<(String, SpeechSink)>,
    pub seed_pcm: Vec<f32>,
}

/// True when a stored voice matches Qwen3-TTS geometry.
pub(super) fn compatible(rec: &VoiceRecord, info: SpeechInfo) -> bool {
    if rec.sample_rate != info.sample_rate {
        return false;
    }
    let icl = !rec.text.trim().is_empty()
        && !rec.codes.is_empty()
        && rec.codes.len().is_multiple_of(info.codebooks);
    rec.speaker_embed.is_some() || icl
}

impl<M: Q3Model, A: Q3Audio> Worker<M, A> {
    pub(super) fn has_queued(&self) -> bool {
        self.streams
            .iter()
            .flatten()
            .any(|st| !st.queued.is_empty())
    }

    pub(super) fn stream_slot(&self, id: u64) -> Option<usize> {
        self.streams
            .iter()
            .position(|st| st.as_ref().is_some_and(|s| s.id == id))
    }

    pub(super) fn open_stream(
        &mut self,
        voice: Voice,
        params: SpeechParams,
    ) -> Result<u64, String> {
        let Some(s) =
            (0..self.slots.len()).find(|&i| self.slots[i].is_none() && self.streams[i].is_none())
        else {
            return Err("no free speech slot".into());
        };
        let id = self.next_stream;
        self.next_stream += 1;
        self.streams[s] = Some(Stream {
            id,
            voice,
            params,
            queued: VecDeque::new(),
            seed_pcm: Vec::new(),
        });
        Ok(id)
    }

    pub(super) fn queue_clause(&mut self, stream: u64, text: String, mut sink: SpeechSink) {
        if let Some(s) = self.stream_slot(stream)
            && let Some(st) = self.streams[s].as_mut()
        {
            st.queued.push_back((text, sink));
        } else {
            let _ = sink(SpeechStep::Error {
                status: 410,
                message: "speech stream closed".into(),
            });
        }
    }

    pub(super) fn close_stream(&mut self, stream: u64) {
        let Some(s) = self.stream_slot(stream) else {
            return;
        };
        if self.slots[s].take().is_some() {
            self.model.deactivate(s);
        }
        self.streams[s] = None;
    }

    pub(super) fn next_job(&mut self, s: usize) -> Option<(TextSpeechReq, SpeechSink, bool)> {
        let Some(stream) = self.streams[s].as_mut() else {
            let (req, sink) = self.pending.pop_front()?;
            return Some((req, sink, false));
        };
        let (text, sink) = stream.queued.pop_front()?;
        let req = TextSpeechReq {
            text,
            language: None,
            speaker_embed: stream.voice.speaker.clone(),
            ref_text: stream.voice.ref_text.clone(),
            ref_codes: stream.voice.ref_codes.clone(),
            non_streaming_mode: true,
            params: stream.params,
        };
        Some((req, sink, true))
    }

    /// Buffers first-clause PCM until a default speaker embedding is locked.
    pub(super) fn record_pcm(&mut self, s: usize, samples: &[i16]) {
        let Some(stream) = self.streams[s].as_mut() else {
            return;
        };
        if stream.voice.speaker.is_some() {
            return;
        }
        let cap = self.info.sample_rate as usize * LOCK_SECONDS;
        let room = cap.saturating_sub(stream.seed_pcm.len());
        if room == 0 {
            return;
        }
        stream
            .seed_pcm
            .extend(samples.iter().take(room).map(|&v| f32::from(v) / 32768.0));
    }

    /// Locks the default stream voice from its first voiced clause.
    pub(super) fn lock_voice(&mut self, s: usize) {
        let min_samples = self
            .info
            .frame_samples
            .saturating_mul(LOCK_MIN_FRAMES)
            .max(1);
        let pcm = {
            let Some(stream) = self.streams[s].as_mut() else {
                return;
            };
            if stream.voice.speaker.is_some() || stream.seed_pcm.len() < min_samples {
                stream.seed_pcm.clear();
                return;
            }
            std::mem::take(&mut stream.seed_pcm)
        };
        let energy: f32 = pcm.iter().map(|&x| x * x).sum();
        if (energy / pcm.len() as f32).sqrt() < LOCK_MIN_RMS {
            return;
        }
        if let Ok(Some(embed)) = self.audio.extract_speaker(&pcm)
            && let Some(stream) = self.streams[s].as_mut()
        {
            stream.voice.speaker = Some(embed);
        }
    }

    pub(super) fn abort_stream(&mut self, s: usize, error: Option<(u16, &str)>) {
        let Some(stream) = self.streams[s].take() else {
            return;
        };
        let Some((status, message)) = error else {
            return;
        };
        for (_, mut sink) in stream.queued {
            let _ = sink(SpeechStep::Error {
                status,
                message: message.into(),
            });
        }
    }
}

/// Clauses of one reply sent to one Qwen3-TTS slot.
pub(super) struct Clauses {
    tx: mpsc::Sender<Cmd>,
    stream: u64,
}

impl Clauses {
    /// Reserves one Qwen3-TTS slot with the optional stored voice.
    pub(super) fn open(
        tx: mpsc::Sender<Cmd>,
        voices_dir: &Path,
        info: SpeechInfo,
        voice: Option<&str>,
        params: SpeechParams,
    ) -> Result<Box<dyn SpeechClauses>, Error> {
        if params.max_frames == 0 || !params.emit_pcm {
            return Err("clause params need max_frames > 0 and emit_pcm".into());
        }
        let mut cond = Voice::default();
        if let Some(name) = voice.filter(|&v| v != "default") {
            voices::validate_name(name)?;
            let rec = voices::load_voice(voices_dir, name)?
                .ok_or_else(|| format!("unknown voice {name:?}"))?;
            if !compatible(&rec, info) {
                return Err(format!("incompatible voice {name:?}").into());
            }
            cond.speaker = rec.speaker_embed;
            if !rec.text.trim().is_empty()
                && !rec.codes.is_empty()
                && rec.codes.len().is_multiple_of(info.codebooks)
            {
                cond.ref_text = Some(rec.text);
                cond.ref_codes = Some(rec.codes.iter().map(|&c| c.max(0) as u32).collect());
            }
        }
        let (reply, rx) = mpsc::sync_channel(1);
        tx.send(Cmd::Open {
            voice: cond,
            params,
            reply,
        })
        .map_err(|_| "speech engine stopped")?;
        let stream = rx.recv().map_err(|_| "speech engine stopped")??;
        Ok(Box::new(Self { tx, stream }))
    }
}

impl SpeechClauses for Clauses {
    fn say(&mut self, text: &str, sink: SpeechSink) -> Result<(), Error> {
        self.tx
            .send(Cmd::Say {
                stream: self.stream,
                text: text.to_string(),
                sink,
            })
            .map_err(|_| "speech engine stopped".into())
    }

    fn cancel(&mut self) {
        let _ = self.tx.send(Cmd::Close(self.stream));
    }
}

impl Drop for Clauses {
    fn drop(&mut self) {
        self.cancel();
    }
}
