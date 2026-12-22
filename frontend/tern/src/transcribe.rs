//! Live Tern view for `tesserax task transcribe`.

use crate::blocks::muted;
use crate::board::uptime;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;
use tern_sdk::spans;
use tern_sdk::ui::{self, Column, Node, StatItem, TableRow, TextCell, Token, Tone};
use tessera_tasks::audio::{AudioSegment, format_clock};

const SPEAKER_TONES: [Tone; 6] = [
    Tone::Accent,
    Tone::Success,
    Tone::Warning,
    Tone::Pending,
    Tone::Error,
    Tone::User,
];

/// Live lifecycle updates for a `task transcribe` Tern view.
#[derive(Clone, Debug)]
pub enum TranscribeEvent {
    Start {
        file: String,
        model: String,
        diarizing: bool,
    },
    Decoded {
        duration: f64,
    },
    Step {
        label: String,
        done: u64,
        total: Option<u64>,
    },
    Delta(String),
    Segment(AudioSegment),
    Done {
        duration: f64,
        language: Option<String>,
        speakers: Vec<String>,
        rows: Vec<AudioSegment>,
        text: String,
        words: usize,
        saved: Option<PathBuf>,
        format: String,
    },
}

/// Live transcription block rendered in the flow surface.
#[derive(Debug)]
pub(crate) struct Transcribe {
    started: Duration,
    ended: Option<Duration>,
    finished: bool,
    aborted: bool,
    file: String,
    model: String,
    diarizing: bool,
    duration: Option<f64>,
    language: Option<String>,
    phase: String,
    done: u64,
    total: Option<u64>,
    live_text: String,
    speakers: Vec<String>,
    rows: Vec<AudioSegment>,
    text: String,
    words: usize,
    saved: Option<PathBuf>,
    format: String,
}

impl Transcribe {
    pub(crate) fn new(now: Duration) -> Self {
        Self {
            started: now,
            ended: None,
            finished: false,
            aborted: false,
            file: String::new(),
            model: String::new(),
            diarizing: false,
            duration: None,
            language: None,
            phase: "Preparing audio".into(),
            done: 0,
            total: None,
            live_text: String::new(),
            speakers: Vec::new(),
            rows: Vec::new(),
            text: String::new(),
            words: 0,
            saved: None,
            format: "text".into(),
        }
    }

    pub(crate) fn is_live(&self) -> bool {
        !self.finished && !self.aborted
    }

    pub(crate) fn halt(&mut self, now: Duration) {
        if self.is_live() {
            self.aborted = true;
            self.ended = Some(now);
        }
    }

    pub(crate) fn percent(&self) -> Option<u8> {
        let total = self.total.filter(|&t| t > 0)?;
        let frac = (self.done as f64 / total as f64).clamp(0.0, 1.0);
        Some((frac * 100.0).round() as u8)
    }

    pub(crate) fn apply(&mut self, event: TranscribeEvent, now: Duration) {
        match event {
            TranscribeEvent::Start {
                file,
                model,
                diarizing,
            } => {
                self.started = now;
                self.ended = None;
                self.finished = false;
                self.aborted = false;
                self.file = file;
                self.model = model;
                self.diarizing = diarizing;
                self.phase = "Decoding audio".into();
            }
            TranscribeEvent::Decoded { duration } => {
                self.duration = Some(duration);
                self.phase = if self.diarizing {
                    "Diarizing & transcribing".into()
                } else {
                    "Transcribing".into()
                };
            }
            TranscribeEvent::Step { label, done, total } => {
                self.phase = label;
                self.done = done;
                self.total = total;
            }
            TranscribeEvent::Delta(piece) => {
                self.live_text.push_str(&piece);
            }
            TranscribeEvent::Segment(row) => {
                self.rows.push(row);
            }
            TranscribeEvent::Done {
                duration,
                language,
                speakers,
                rows,
                text,
                words,
                saved,
                format,
            } => {
                self.duration = Some(duration);
                self.language = language;
                self.speakers = speakers;
                self.rows = rows;
                self.text = text;
                self.words = words;
                self.saved = saved;
                self.format = format;
                self.finished = true;
                self.ended = Some(now);
            }
        }
    }

    pub(crate) fn view<M>(&self, now: Duration) -> Node<M> {
        let elapsed = self.ended.unwrap_or(now).saturating_sub(self.started);
        let mut col = ui::col().gap("lg").child(self.head_view(elapsed));
        if self.is_live() {
            col = col.child(self.live_view());
            if !self.live_text.trim().is_empty() {
                col = col.child(ui::md(self.live_text.trim_start()).stream(true).run(false));
            }
            return col.into();
        }
        col = col.child(self.stats_view(elapsed));
        col = col.child(self.body_view());
        if let Some(footer) = self.footer_view() {
            col = col.child(footer);
        }
        col.into()
    }

    fn head_view<M>(&self, elapsed: Duration) -> ui::Row<M> {
        let mut parts = Vec::new();
        if !self.model.is_empty() {
            parts.push(self.model.clone());
        }
        if let Some(lang) = &self.language {
            parts.push(lang.clone());
        }
        if self.diarizing || !self.speakers.is_empty() {
            parts.push("Diarized".into());
        }
        parts.push(format_elapsed(elapsed));
        let title = if self.file.is_empty() {
            "Transcription"
        } else {
            &self.file
        };
        let mut head = vec![ui::span(title).style("title")];
        if !parts.is_empty() {
            head.push(ui::span("  "));
            head.push(ui::span(parts.join(" · ")).style(Token::Muted));
        }
        let badge = if self.finished {
            ui::badge("Complete").tone(Tone::Success)
        } else if self.aborted {
            ui::badge("Stopped").tone(Tone::Warning)
        } else if self.diarizing && self.duration.is_some() {
            ui::badge("Diarizing").tone(Tone::Pending)
        } else {
            ui::badge("Transcribing").tone(Tone::Pending)
        };
        ui::row()
            .justify("between")
            .align("center")
            .child(ui::text(head))
            .child(badge)
    }

    fn live_view<M>(&self) -> ui::Col<M> {
        let bar = match self.total.filter(|&t| t > 0) {
            Some(total) => ui::progress().value((self.done as f64 / total as f64).clamp(0.0, 1.0)),
            None => ui::progress(),
        };
        let phase = self
            .phase
            .strip_suffix(&format!(" {}", self.file))
            .unwrap_or(&self.phase);
        let mut status = phase.to_owned();
        if let Some(total) = self.total.filter(|&t| t > 0) {
            let pct = ((self.done as f64 / total as f64).clamp(0.0, 1.0) * 100.0).round() as u8;
            status.push_str(&format!(" · {}/{total} ({pct}%)", self.done));
        }
        if let Some(dur) = self.duration {
            status.push_str(&format!(" · {} audio", format_duration(dur)));
        }
        ui::col().child(bar).child(muted(status))
    }

    fn stats_view<M>(&self, elapsed: Duration) -> ui::Stats<M> {
        let mut items = Vec::new();
        if let Some(dur) = self.duration {
            items.push(StatItem::new("Duration", format_duration(dur)));
        }
        if !self.speakers.is_empty() {
            items.push(
                StatItem::new("Speakers", self.speakers.len().to_string()).tone(Tone::Accent),
            );
        }
        if self.has_table() {
            items.push(StatItem::new("Segments", self.rows.len().to_string()));
        }
        let words = self.word_count();
        if words > 0 {
            items.push(StatItem::new("Words", words.to_string()));
        }
        if let Some(dur) = self.duration
            && dur > 0.0
            && elapsed.as_secs_f64() > 0.01
        {
            let rtf = dur / elapsed.as_secs_f64();
            items.push(StatItem::new("Speed", format!("{rtf:.1}× RT")));
        }
        ui::stats(items)
    }

    fn has_table(&self) -> bool {
        self.rows
            .iter()
            .any(|r| r.speaker.is_some() || r.words.as_ref().is_some_and(|w| !w.is_empty()))
    }

    fn word_count(&self) -> usize {
        if self.words > 0 {
            return self.words;
        }
        if !self.text.is_empty() {
            return self.text.split_whitespace().count();
        }
        self.rows
            .iter()
            .filter_map(|r| r.text.as_deref())
            .map(|t| t.split_whitespace().count())
            .sum()
    }

    fn body_view<M>(&self) -> Node<M> {
        if self.has_table() {
            let table = self.segments_table();
            let has_row_text = self.rows.iter().any(|r| r.text.is_some());
            if !has_row_text && !self.text.trim().is_empty() {
                return ui::col()
                    .gap("md")
                    .child(table)
                    .child(ui::md(self.text.trim()).run(false))
                    .into();
            }
            return table;
        }
        if !self.text.trim().is_empty() {
            return ui::col()
                .child(ui::rule())
                .child(ui::md(self.text.trim()).run(false))
                .into();
        }
        muted("Empty transcript.").into()
    }

    fn segments_table<M>(&self) -> Node<M> {
        let has_speakers = self.rows.iter().any(|r| r.speaker.is_some());
        let mut table = ui::table().col(Column::new("time", "Time").mono(true));
        if has_speakers {
            table = table.col(Column::new("speaker", "Speaker"));
        }
        table = table.col(Column::new("text", "Transcript").grow(1.0));
        let mut palette: BTreeMap<&str, usize> = BTreeMap::new();
        for (i, seg) in self.rows.iter().enumerate() {
            let range = format!("{} – {}", format_clock(seg.start), format_clock(seg.end));
            let mut row = TableRow::new(format!("seg{i}")).cell("time", TextCell::new(range));
            if has_speakers {
                let spk = seg.speaker.as_deref().unwrap_or("SPEAKER_00");
                let next = palette.len();
                let idx = *palette.entry(spk).or_insert(next);
                let tone = SPEAKER_TONES[idx % SPEAKER_TONES.len()].clone();
                row = row.cell("speaker", TextCell::new(spk).dot(tone));
            }
            let text_cell = match seg.text.as_deref() {
                Some(t) if !t.is_empty() => TextCell::new(t),
                _ => TextCell::new(spans![ui::span("—").style(Token::Muted)]),
            };
            row = row.cell("text", text_cell);
            table = table.row(row);
        }
        table.into()
    }

    fn footer_view<M>(&self) -> Option<ui::Kv<M>> {
        let path = self.saved.as_ref()?;
        let mut kv = ui::kv().item(
            "Saved",
            ui::span(path.display().to_string()).style(Token::Path),
        );
        if self.format != "text" {
            kv = kv.item("Format", ui::span(self.format.clone()).style(Token::Mono));
        }
        Some(kv)
    }
}

fn format_elapsed(elapsed: Duration) -> String {
    let secs = elapsed.as_secs_f64();
    if secs < 60.0 {
        return format!("{secs:.1} s");
    }
    uptime(elapsed)
}

fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "0.0 s".into();
    }
    if secs < 60.0 {
        return format!("{secs:.1} s");
    }
    let total = secs.round() as u64;
    let mins = total / 60;
    let rem = total % 60;
    format!("{mins}:{rem:02}")
}
