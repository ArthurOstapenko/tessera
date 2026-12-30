//! Reply audio the server plays out in real time.

use crate::output::{Report, reply_item};
use std::collections::VecDeque;

/// PCM16 mono rate of queued replies.
pub(crate) const RATE: u32 = 24_000;
/// Samples in one 20 ms frame.
pub(crate) const FRAME: usize = RATE as usize / 50;

enum Cue {
    /// Transcript of the audio that follows.
    Text(String),
    Pcm {
        item: String,
        pcm: Vec<i16>,
    },
}

/// Transcript text whose audio starts now.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Caption {
    pub text: String,
    /// Length of its audio queued so far.
    pub ms: u64,
}

fn millis(samples: usize) -> u64 {
    samples as u64 * 1000 / u64::from(RATE)
}

/// Speech queued for the client, and what it has played.
#[derive(Default)]
pub(crate) struct Playout {
    cues: VecDeque<Cue>,
    /// Samples already played of the first cue.
    at: usize,
    item: String,
    played: usize,
    reply: String,
    /// The reply whose late events are void.
    void: Option<String>,
}

impl Playout {
    pub fn reply(&mut self, id: &str) {
        self.reply = id.into();
    }

    /// Marks the reply complete. All its audio has arrived.
    pub fn done(&mut self, id: &str) {
        if self.reply == id {
            self.reply.clear();
        }
    }

    fn takes(&self, reply: &str) -> bool {
        self.void.as_deref() != Some(reply)
    }

    pub fn text(&mut self, reply: &str, text: &str) {
        if self.takes(reply) {
            self.cues.push_back(Cue::Text(text.into()));
        }
    }

    pub fn audio(&mut self, reply: &str, item: &str, pcm: Vec<i16>) {
        if self.takes(reply) && !pcm.is_empty() {
            let item = item.into();
            self.cues.push_back(Cue::Pcm { item, pcm });
        }
    }

    /// Fills one frame, with silence past the queue's end.
    pub fn frame(&mut self, out: &mut [i16; FRAME]) -> Vec<Caption> {
        let mut captions = Vec::new();
        let mut filled = 0;
        while filled < FRAME {
            match self.cues.front() {
                Some(Cue::Pcm { item, pcm }) => {
                    if *item != self.item {
                        self.item.clone_from(item);
                        self.played = 0;
                    }
                    let n = (pcm.len() - self.at).min(FRAME - filled);
                    out[filled..filled + n].copy_from_slice(&pcm[self.at..self.at + n]);
                    filled += n;
                    self.played += n;
                    self.at += n;
                    if self.at == pcm.len() {
                        self.cues.pop_front();
                        self.at = 0;
                    }
                }
                // A caption waits until its audio arrives.
                Some(Cue::Text(_)) if self.cues.len() > 1 => {
                    let Some(Cue::Text(text)) = self.cues.pop_front() else {
                        break;
                    };
                    let ms = millis(self.ahead());
                    captions.push(Caption { text, ms });
                }
                _ => break,
            }
        }
        out[filled..].fill(0);
        captions
    }

    /// Samples queued before the next caption.
    fn ahead(&self) -> usize {
        let pcm = self.cues.iter().map_while(|cue| match cue {
            Cue::Pcm { pcm, .. } => Some(pcm.len()),
            Cue::Text(_) => None,
        });
        pcm.sum()
    }

    /// Drops the queue. Reports what played of each cut reply.
    pub fn cut(&mut self) -> Vec<Report> {
        let open = !self.reply.is_empty() && self.takes(&self.reply);
        let current = open.then(|| reply_item(&self.reply));
        self.void = Some(self.reply.clone());
        self.at = 0;
        let mut reports: Vec<Report> = Vec::new();
        let queued = self.cues.drain(..).filter_map(|cue| match cue {
            Cue::Pcm { item, .. } => Some(item),
            Cue::Text(_) => None,
        });
        for item in queued.chain(current) {
            if reports.last().is_some_and(|r| r.item == item) {
                continue;
            }
            let played = if item == self.item { self.played } else { 0 };
            reports.push(Report {
                item,
                // Rounds up, so a fully played clause counts as heard.
                end: (played as u64 * 1000).div_ceil(u64::from(RATE)),
                event: None,
            });
        }
        reports
    }
}
