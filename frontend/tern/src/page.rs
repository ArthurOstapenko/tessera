//! The serve page's state: runs, selection, filter, tab and samples.

use crate::Msg;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tern_sdk::Key;
use tessera_tasks::api::watch::{End, Run};

/// Which runs the requests table lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Filter {
    #[default]
    All,
    Active,
    /// Runs that ended early.
    Failed,
}

impl Filter {
    pub(crate) fn id(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Active => "active",
            Self::Failed => "failed",
        }
    }

    fn from_id(id: &str) -> Option<Self> {
        match id {
            "all" => Some(Self::All),
            "active" => Some(Self::Active),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// The page's view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Tab {
    #[default]
    Requests,
    Load,
    Metrics,
}

impl Tab {
    pub(crate) fn id(self) -> &'static str {
        match self {
            Self::Requests => "requests",
            Self::Load => "load",
            Self::Metrics => "metrics",
        }
    }

    fn from_id(id: &str) -> Option<Self> {
        match id {
            "requests" => Some(Self::Requests),
            "load" => Some(Self::Load),
            "metrics" => Some(Self::Metrics),
            _ => None,
        }
    }
}

/// A run's state, for its row and its detail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// No first token yet.
    Waiting,
    Generating,
    Ended(End),
}

impl Phase {
    fn from_run(run: &Run) -> Self {
        if let Some((_, end)) = run.end() {
            return Self::Ended(end);
        }
        if run.first().is_none() {
            Self::Waiting
        } else {
            Self::Generating
        }
    }
}

/// The serve page. Times are on the views' clock.
#[derive(Default)]
pub(crate) struct Page {
    /// Runs in start order.
    pub(crate) runs: Vec<Arc<Run>>,
    /// The selected run's name.
    pub(crate) selected: Option<String>,
    pub(crate) filter: Filter,
    pub(crate) tab: Tab,
    /// The run name a cancel waits to confirm.
    pub(crate) confirm: Option<String>,
    /// The last two samples of generated tokens: time, total.
    pub(crate) samples: [(Duration, u64); 2],
    pub(crate) addr: Option<SocketAddr>,
    /// Ended runs kept: the server's `--max-connections`.
    pub(crate) connections: usize,
    /// When the page opened.
    pub(crate) start: Duration,
    /// The model, once ready.
    pub(crate) model: Option<String>,
}

impl Page {
    /// Keeps runs in flight and the newest `connections` ended.
    pub(crate) fn prune(&mut self) {
        let ended: Vec<String> = self
            .runs
            .iter()
            .filter(|r| r.end().is_some())
            .rev()
            .take(self.connections)
            .map(|r| r.name.clone())
            .collect();
        self.runs
            .retain(|r| r.end().is_none() || ended.contains(&r.name));
        if let Some(sel) = &self.selected
            && !self.runs.iter().any(|r| &r.name == sel)
        {
            self.selected = None;
        }
    }

    /// Takes a token total at `now`, once a second.
    pub(crate) fn sample(&mut self, now: Duration, tokens: u64) {
        if now.saturating_sub(self.samples[1].0) < Duration::from_secs(1) {
            return;
        }
        self.samples[0] = self.samples[1];
        self.samples[1] = (now, tokens);
    }

    /// Tokens per second between samples.
    pub(crate) fn rate(&self) -> f64 {
        let (t0, tokens0) = self.samples[0];
        let (t1, tokens1) = self.samples[1];
        let dt = t1.saturating_sub(t0).as_secs_f64();
        if dt <= 0.0 {
            0.0
        } else {
            (tokens1 - tokens0) as f64 / dt
        }
    }

    /// The runs the filter lists, newest first.
    pub(crate) fn listed(&self) -> Vec<&Arc<Run>> {
        let matches = |r: &&Arc<Run>| match self.filter {
            Filter::All => true,
            Filter::Active => r.end().is_none(),
            Filter::Failed => matches!(r.end(), Some((_, End::Early))),
        };
        self.runs.iter().filter(|r| matches(r)).rev().collect()
    }

    /// The selected run, when it is still kept.
    pub(crate) fn chosen(&self) -> Option<&Arc<Run>> {
        self.selected
            .as_ref()
            .and_then(|name| self.runs.iter().find(|r| &r.name == name))
    }

    /// One key. `true` asks to quit.
    pub(crate) fn key(&mut self, key: &Key) -> bool {
        if self.confirm.is_some() {
            if key.is("enter") {
                self.confirm_stop();
            } else if key.is("escape") {
                self.confirm = None;
            }
            return false;
        }
        if key.is("tab") || key.is("]") {
            self.next_tab();
            return false;
        }
        if key.is("shift+tab") || key.is("[") {
            self.prev_tab();
            return false;
        }
        if key.is("up") || key.is("k") || key.is("down") || key.is("j") {
            let down = key.is("down") || key.is("j");
            self.move_selection(down);
            return false;
        }
        if key.is("f") {
            self.cycle_filter();
            return false;
        }
        if key.is("x") {
            self.ask_cancel();
            return false;
        }
        if key.is("q") || key.is("escape") {
            return true;
        }
        false
    }

    /// One control event from the page's view.
    pub(crate) fn act(&mut self, msg: &Msg) {
        match msg {
            Msg::Tab(id) => {
                if let Some(tab) = Tab::from_id(id) {
                    self.tab = tab;
                }
            }
            Msg::Filter(id) => {
                if let Some(filter) = Filter::from_id(id) {
                    self.filter = filter;
                }
            }
            Msg::Row(name) => self.selected = Some(name.clone()),
            Msg::Cancel => self.ask_cancel(),
            Msg::Keep => self.confirm = None,
            Msg::Stop => self.confirm_stop(),
            _ => {}
        }
    }

    fn confirm_stop(&mut self) {
        let confirm = self.confirm.take();
        if let Some(run) = self.chosen()
            && confirm.as_deref() == Some(run.name.as_str())
        {
            run.stop();
        }
    }

    fn ask_cancel(&mut self) {
        if let Some(run) = self.chosen()
            && run.end().is_none()
        {
            self.confirm = Some(run.name.clone());
        }
    }

    fn next_tab(&mut self) {
        self.tab = match self.tab {
            Tab::Requests => Tab::Load,
            Tab::Load => Tab::Metrics,
            Tab::Metrics => Tab::Requests,
        };
    }

    fn prev_tab(&mut self) {
        self.tab = match self.tab {
            Tab::Requests => Tab::Metrics,
            Tab::Load => Tab::Requests,
            Tab::Metrics => Tab::Load,
        };
    }

    fn cycle_filter(&mut self) {
        self.filter = match self.filter {
            Filter::All => Filter::Active,
            Filter::Active => Filter::Failed,
            Filter::Failed => Filter::All,
        };
    }

    fn move_selection(&mut self, down: bool) {
        let listed = self.listed();
        if listed.is_empty() {
            self.selected = None;
            return;
        }
        let idx = self
            .selected
            .as_ref()
            .and_then(|n| listed.iter().position(|r| &r.name == n));
        let next = match idx {
            None => 0,
            Some(i) if down => (i + 1).min(listed.len() - 1),
            Some(i) => i.saturating_sub(1),
        };
        self.selected = Some(listed[next].name.clone());
    }
}

/// The state of `run`.
pub(crate) fn phase(run: &Run) -> Phase {
    Phase::from_run(run)
}
