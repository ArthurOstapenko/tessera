//! A group of progress steps, drawn as one card.

use std::collections::HashSet;
use std::time::Duration;
use tern_sdk::spans;
use tern_sdk::ui::{self, Node, Status, Token, ToolFrame};
use tessera_engine::progress::{Event, State, Unit};

/// One top-level step. Times are on the views' clock.
struct Row {
    last: Event,
    start: Duration,
    end: Option<Duration>,
    /// Bytes per second, from the last two moves.
    rate: Option<f64>,
    moved: Option<(Duration, u64)>,
    children_done: u32,
    newest: Option<String>,
}

impl Row {
    fn status(&self) -> Status {
        match (self.last.state, self.end) {
            (State::Stopped, _) => Status::Error,
            (_, None) => Status::Running,
            _ => Status::Done,
        }
    }

    fn view<M>(&self, now: Duration) -> Node<M> {
        let kind = match self.last.name.starts_with("download ") {
            true => "fetch",
            false => "proc",
        };
        let mut tool = ui::tool(kind)
            .frame(ToolFrame::Inline)
            .title(&*self.last.name)
            .status(self.status())
            .key(self.last.id);
        if self.last.done > 0 || self.last.total.is_some() {
            tool = tool.meta(vec![self.last.amount().into()]);
        }
        let Some(end) = self.end else {
            tool = tool.age(now.saturating_sub(self.start).as_millis() as i64);
            return self.bar(tool).into();
        };
        tool.took(end.saturating_sub(self.start).as_millis() as u64)
            .into()
    }

    /// The bar, rate and files of an open step.
    fn bar<M>(&self, mut tool: ui::Tool<M>) -> ui::Tool<M> {
        let Some(fraction) = self.last.fraction() else {
            return tool;
        };
        tool = tool.child(ui::progress().value(fraction));
        if let Some(rate) = self.rate {
            tool = tool.child(ui::rate(rate / 1e6).unit("MB/s"));
        }
        if let Some(newest) = &self.newest {
            let done = format!("{} files done · ", self.children_done);
            let line = spans![
                ui::span(done).style(Token::Muted),
                ui::span(newest).style(Token::Path)
            ];
            tool = tool.child(ui::text(line));
        }
        tool
    }
}

/// Top-level steps in start order, and the notes about them.
#[derive(Default)]
pub(crate) struct Steps {
    rows: Vec<Row>,
    /// Steps under a row. Their own children are ignored.
    children: HashSet<u64>,
    facts: Vec<(String, String)>,
    lines: Vec<String>,
    warnings: Vec<String>,
    settled: Option<Duration>,
}

impl Steps {
    /// One progress event of this group.
    pub(crate) fn apply(&mut self, event: &Event, now: Duration) {
        if let Some(parent) = event.parent {
            if let Some(row) = self.rows.iter_mut().find(|r| r.last.id == parent) {
                row.newest = Some(event.name.to_string());
                if event.state == State::Done {
                    row.children_done += 1;
                }
                self.children.insert(event.id);
                return;
            }
            if self.children.contains(&parent) {
                return;
            }
        }
        let row = match self.rows.iter().position(|r| r.last.id == event.id) {
            Some(at) => &mut self.rows[at],
            None => {
                self.rows.push(Row {
                    last: event.clone(),
                    start: now,
                    end: None,
                    rate: None,
                    moved: None,
                    children_done: 0,
                    newest: None,
                });
                self.rows.last_mut().expect("the row just pushed")
            }
        };
        match event.state {
            State::Start => {}
            State::Move => {
                if event.unit == Unit::Bytes
                    && let Some((then, done)) = row.moved
                    && now > then
                {
                    let bytes = event.done.saturating_sub(done) as f64;
                    row.rate = Some(bytes / (now - then).as_secs_f64());
                }
                row.moved = Some((now, event.done));
            }
            State::Done | State::Stopped => row.end = Some(now),
        }
        row.last = event.clone();
    }

    /// One note. A short `key: value` is a fact.
    pub(crate) fn fact(&mut self, note: &str) {
        if note.starts_with("warning") {
            return self.warnings.push(note.into());
        }
        match note.split_once(": ") {
            Some((key, value)) if key.split(' ').count() <= 3 => {
                self.facts.push((key.into(), value.into()))
            }
            _ => self.lines.push(note.into()),
        }
    }

    /// Ends the group: no more steps join it.
    pub(crate) fn settle(&mut self, now: Duration) {
        self.settled = Some(now);
    }

    /// The newest open step's part done, in percent.
    pub(crate) fn percent(&self) -> Option<u8> {
        let row = self.rows.iter().rev().find(|r| r.end.is_none())?;
        Some((row.last.fraction()? * 100.0) as u8)
    }

    /// Settled, and every step in the group ended.
    pub(crate) fn is_settled(&self) -> bool {
        self.settled.is_some() && self.rows.iter().all(|r| r.end.is_some())
    }

    /// Whether `event` is about a step of this group.
    pub(crate) fn owns(&self, event: &Event) -> bool {
        let known =
            |id: u64| self.children.contains(&id) || self.rows.iter().any(|r| r.last.id == id);
        known(event.id) || event.parent.is_some_and(known)
    }

    /// The card. Notes before any step show bare.
    pub(crate) fn view<M>(&self, now: Duration) -> Node<M> {
        if self.rows.is_empty() {
            return ui::col().children(self.notes()).into();
        }
        let stopped = self.rows.iter().any(|r| r.status() == Status::Error);
        let open = self.rows.iter().rev().find(|r| r.end.is_none());
        let (head, status) = match (stopped, open, self.settled) {
            (true, _, _) => ("Stopped", Status::Error),
            (false, Some(row), _) => (&*row.last.name, Status::Running),
            (false, None, Some(_)) => ("Ready", Status::Done),
            (false, None, None) => ("Working", Status::Running),
        };
        let mut card = ui::card().collapsible(true).head(head).status(status);
        if stopped {
            card = card.tone("error");
        } else if !self.warnings.is_empty() {
            card = card.tone("warning");
        }
        if self.is_settled() {
            let first = self.rows.first().expect("a group starts with a step").start;
            let last = self.rows.iter().filter_map(|r| r.end).max();
            let secs = last.expect("a settled group ended").saturating_sub(first);
            let secs = secs.as_secs_f64();
            let mut meta = match self.rows.len() {
                1 => format!("1 step · {secs:.1} s"),
                n => format!("{n} steps · {secs:.1} s"),
            };
            match self.warnings.len() {
                0 => {}
                1 => meta.push_str(" · 1 warning"),
                n => meta.push_str(&format!(" · {n} warnings")),
            }
            card = card.meta(meta);
            card = card.collapsed(!stopped);
        }
        for row in &self.rows {
            card = card.child(row.view(now));
        }
        card.children(self.notes()).into()
    }

    /// The facts as one list, then the other notes.
    fn notes<M>(&self) -> Vec<Node<M>> {
        let mut out = Vec::new();
        for (i, warning) in self.warnings.iter().enumerate() {
            out.push(
                crate::blocks::note_view(warning)
                    .key(format!("w{i}"))
                    .into(),
            );
        }
        if !self.facts.is_empty() {
            let mut kv = ui::kv().key("facts");
            for (key, value) in &self.facts {
                kv = kv.item(key.as_str(), value.as_str());
            }
            out.push(kv.into());
        }
        for (i, line) in self.lines.iter().enumerate() {
            out.push(
                crate::blocks::muted(line.as_str())
                    .key(format!("l{i}"))
                    .into(),
            );
        }
        out
    }
}
