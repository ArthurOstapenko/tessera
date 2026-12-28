//! When a batch runs prefill between decode rounds.

/// A batch's work at one point in a round.
#[derive(Clone, Copy, Debug)]
pub struct Work {
    /// Requests with prompt rows left.
    pub prefilling: usize,
    /// Requests that decode.
    pub active: usize,
    /// The fewest prompt rows a request lacks.
    pub least: usize,
}

/// Chooses the rounds that run prefill. Ranks must agree.
pub trait Interleave: Send {
    /// Whether this round runs a prefill step.
    fn prefill(&mut self, work: Work) -> bool;
    /// A prefill step fed `rows` and left `work`.
    fn fed(&mut self, rows: usize, work: Work);
}

/// Decode rounds follow each large prefill chunk.
pub struct Cooldown {
    /// A prompt this near its end skips the wait.
    pub(crate) quick: usize,
    /// Prefill rows that earn one decode round.
    pub(crate) rows: usize,
    /// Most decode rounds after one chunk.
    pub(crate) most: usize,
    wait: usize,
}

impl Cooldown {
    /// Default near-end row threshold that skips cooldown wait.
    pub const DEFAULT_QUICK: usize = 512;
    /// Default prefill rows that earn one decode round.
    pub const DEFAULT_ROWS: usize = 1024;
    /// Default cap on decode rounds after one prefill chunk.
    pub const DEFAULT_MOST: usize = 4;

    /// Builds a cooldown policy from `batch:cooldown_*` knobs.
    pub fn from_knobs(knob: &dyn Fn(&str, &str) -> Option<usize>) -> Self {
        Self {
            quick: knob("batch", "cooldown_quick").unwrap_or(Self::DEFAULT_QUICK),
            rows: knob("batch", "cooldown_rows")
                .unwrap_or(Self::DEFAULT_ROWS)
                .max(1),
            most: knob("batch", "cooldown_most").unwrap_or(Self::DEFAULT_MOST),
            wait: 0,
        }
    }
}

impl Default for Cooldown {
    fn default() -> Self {
        Self {
            quick: Self::DEFAULT_QUICK,
            rows: Self::DEFAULT_ROWS,
            most: Self::DEFAULT_MOST,
            wait: 0,
        }
    }
}

impl Interleave for Cooldown {
    fn prefill(&mut self, work: Work) -> bool {
        if work.prefilling == 0 {
            self.wait = 0;
            return false;
        }
        if work.active == 0 || self.wait == 0 || work.least <= self.quick {
            return true;
        }
        self.wait -= 1;
        false
    }

    fn fed(&mut self, rows: usize, work: Work) {
        self.wait = match work.prefilling > 0 && work.active > 0 {
            true => (rows / self.rows).min(self.most),
            false => 0,
        };
    }
}
