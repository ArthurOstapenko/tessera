//! Whether a batch takes one more request.

use tessera_kv::Stats;

/// The pool's room and the next request's need.
#[derive(Clone, Copy, Debug)]
pub struct Ask {
    /// The batch has other requests.
    pub busy: bool,
    /// Rows outside the pages of live answers.
    pub free: usize,
    /// Rows the prompt adds.
    pub prompt: usize,
}

impl Ask {
    pub fn of(pool: Stats, busy: bool, prompt: usize) -> Self {
        Self {
            busy,
            free: pool.size.saturating_sub(pool.worst.max(pool.active)),
            prompt,
        }
    }
}

/// Chooses on rank 0. Other ranks replay the result.
pub trait Admit: Send {
    fn admit(&mut self, ask: Ask) -> bool;
}

/// A busy batch keeps spare rows for its answers.
pub struct Headroom {
    pub rows: usize,
}

impl Headroom {
    pub const DEFAULT_ROWS: usize = 2048;
}

impl Default for Headroom {
    fn default() -> Self {
        Self {
            rows: Self::DEFAULT_ROWS,
        }
    }
}

impl Admit for Headroom {
    fn admit(&mut self, ask: Ask) -> bool {
        !ask.busy || ask.free >= ask.prompt + self.rows
    }
}

/// When a dual batch drafts one answer alone.
pub mod mode {
    /// A batch's answers in decode and in prefill.
    #[derive(Clone, Copy, Debug)]
    pub struct Flight {
        pub active: usize,
        pub prefilling: usize,
    }

    /// Step of one batch answer, from prefill to decode.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SeqStep {
        /// Prefill of a new prompt.
        Fresh,
        /// Prefill of one chunk in slices.
        Sliced,
        /// Prefill of a paused answer's history.
        Resumed,
        /// Prefill of a lone prompt for solo dual decode.
        SoloDual,
        /// Decode with shared MTP drafts.
        Shared,
        /// Decode of one answer alone with dual drafts.
        Solo,
        /// Decode with batched DFlash drafts.
        BatchDf,
    }

    /// Event that moves one batch answer.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SeqEvent {
        /// A prefill chunk starts in slices.
        Slice,
        /// The last slice of a chunk ends.
        Unslice,
        /// Another request joins the batch.
        Join,
        /// The lone answer moves to solo decode.
        Promote,
        /// Prefill ends. True for batched DFlash.
        Decode(bool),
    }

    /// The next step on `event`. Panics on a bad move.
    pub fn next(step: SeqStep, event: SeqEvent) -> SeqStep {
        match (step, event) {
            (SeqStep::Fresh, SeqEvent::Slice) => SeqStep::Sliced,
            (SeqStep::Sliced, SeqEvent::Unslice) | (SeqStep::SoloDual, SeqEvent::Join) => {
                SeqStep::Fresh
            }
            (SeqStep::Solo, SeqEvent::Join) => SeqStep::Shared,
            // A resumed answer can share rounds with a solo answer.
            (SeqStep::Shared | SeqStep::Solo, SeqEvent::Promote)
            | (SeqStep::SoloDual, SeqEvent::Decode(false)) => SeqStep::Solo,
            (SeqStep::Fresh | SeqStep::Resumed, SeqEvent::Decode(df)) => match df {
                true => SeqStep::BatchDf,
                false => SeqStep::Shared,
            },
            _ => panic!("batch answer cannot move from {step:?} on {event:?}"),
        }
    }

    /// Chooses solo or batched drafting. Ranks must agree.
    pub trait Mode: Send {
        /// Whether `admitted` requests start in solo mode.
        fn solo(&self, flight: Flight, admitted: usize) -> bool;
        /// Whether the answer in `flight` moves to solo mode.
        fn promote(&self, flight: Flight, left: usize) -> bool;
        /// Whether to keep DFlash taps for a later promotion.
        fn tail(&self, answers: usize) -> bool;
    }

    /// Solo mode for one answer with tokens left to write.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Lone {
        /// Fewest tokens left that earn a promotion.
        pub least: usize,
        /// Most answers that still keep DFlash taps.
        pub near: usize,
    }

    impl Lone {
        pub const DEFAULT_LEAST: usize = 8;
        pub const DEFAULT_NEAR: usize = 2;
    }

    impl Default for Lone {
        fn default() -> Self {
            Self {
                least: Self::DEFAULT_LEAST,
                near: Self::DEFAULT_NEAR,
            }
        }
    }

    impl Mode for Lone {
        fn solo(&self, flight: Flight, admitted: usize) -> bool {
            flight.active + flight.prefilling == 0 && admitted == 1
        }

        fn promote(&self, flight: Flight, left: usize) -> bool {
            flight.active == 1 && flight.prefilling == 0 && left >= self.least
        }

        fn tail(&self, answers: usize) -> bool {
            answers <= self.near
        }
    }
}
