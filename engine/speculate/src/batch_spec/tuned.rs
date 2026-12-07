//! Runtime knobs a speculative batch reads as it opens.

use super::admit::Headroom;
use super::mode::Lone;
use super::{BatchCore, BatchMtp, DEFAULT_SLICES, RoundHost};
use crate::suffix::SuffixCfg;
use tessera_engine_comm::{Reader, Writer};
use tessera_models::dflash_beam::{
    DEFAULT_CHAIN_CONF as BEAM_CHAIN_CONF, DEFAULT_FORK_GAP as BEAM_FORK_GAP,
    DEFAULT_PASSES as BEAM_PASSES, DEFAULT_WIDTH as BEAM_WIDTH,
};
use tessera_models::dflash_ttt::DEFAULT_EVERY as TTT_EVERY;
use tessera_speculate_core::spec_len::LoadDepth;

// Admit headroom, solo mode, then rounds between MTP depth probes.
tessera_registry::knob_table! {
    kernel "spec" as SpecKnobs;
    headroom_rows = Headroom::DEFAULT_ROWS, knob 0..=1_048_576;
    solo_least = Lone::DEFAULT_LEAST, knob 1..=65_536;
    tail_answers = Lone::DEFAULT_NEAR, knob 0..=4_096;
    depth_probe = LoadDepth::DEFAULT_PROBE, knob 0..=u64::MAX;
    suffix_min = SuffixCfg::DEFAULT_MIN, knob 0..=64;
    suffix_max = SuffixCfg::DEFAULT_MAX, knob 0..=u64::MAX;
    prefill_slices = DEFAULT_SLICES, knob 1..=64;
    gumbel_coupled = 0, knob 0..=1;
    dflash_overlap = 1, knob 0..=1;
    ttt_lr = 0, knob 0..=10_000;
    ttt_every = TTT_EVERY, knob 1..=256;
    beam_passes = BEAM_PASSES, knob 1..=2;
    beam_width = BEAM_WIDTH, knob 1..=4;
    beam_chain_conf = BEAM_CHAIN_CONF, knob 0..=100;
    beam_fork_gap = BEAM_FORK_GAP, knob 0..=1000;
}

/// Reads `kernel:name` from the recipe of the target.
pub(crate) type Knob<'k> = &'k dyn Fn(&str, &str) -> Option<usize>;

impl BatchCore<'_> {
    /// Takes the prefill chunk, KV pool and admit knobs.
    pub(crate) fn tune(&mut self, knob: Knob) {
        if let Some(rows) = knob("batch", "rows") {
            self.prefill_chunk = rows.max(1);
        }
        if let Some(slices) = knob("spec", "prefill_slices") {
            self.prefill_slices = slices.clamp(1, 64);
        }
        let percent = |name| knob("kv", name).unwrap_or(200);
        self.pool = [percent("grow_percent"), percent("keep_percent")];
        if let Some(rows) = knob("spec", "headroom_rows") {
            self.admit = Box::new(Headroom { rows });
        }
        self.suffix = SuffixCfg::from_knob(knob);
        self.gumbel_coupled = knob("spec", "gumbel_coupled").unwrap_or(0) != 0;
    }

    /// `pages` grown by `kv:grow_percent`, doubled by default.
    pub(crate) fn grown(&self, pages: usize) -> usize {
        pages * self.pool[0] / 100
    }
}

/// `Lone` with `spec:solo_least` and `spec:tail_answers`.
pub(crate) fn lone(knob: Knob) -> Lone {
    let unset = Lone::default();
    Lone {
        least: knob("spec", "solo_least").unwrap_or(unset.least),
        near: knob("spec", "tail_answers").unwrap_or(unset.near),
    }
}

impl BatchMtp<'_> {
    /// Takes runtime knobs. `--max-batch-rows` goes after.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.core.tune(&knob);
        self.coalesce_cuts.tune(&knob);
        self.mode = lone(&knob);
        let probe = knob("spec", "depth_probe").unwrap_or(LoadDepth::DEFAULT_PROBE);
        if let Some(load) = &mut self.load {
            load.set_probe(probe);
        }
        self
    }
}

/// Batch knobs rank 0 sends with each round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Policy {
    pub chunk: usize,
    pub pool: [usize; 2],
    pub lone: Lone,
    /// The MTP depth probe interval, zero when off or absent.
    pub probe: usize,
    pub suffix: SuffixCfg,
    pub gumbel: bool,
}

impl Policy {
    /// The knobs `host` runs with on this rank.
    pub(crate) fn of<'a>(host: &mut impl RoundHost<'a>) -> Self {
        let lone = host.lone().map_or_else(Lone::default, |l| *l);
        let probe = host.load().map_or(0, |l| l.probe());
        let core = host.core();
        Self {
            chunk: core.prefill_chunk,
            pool: core.pool,
            lone,
            probe,
            suffix: core.suffix,
            gumbel: core.gumbel_coupled,
        }
    }

    /// Runs `host` with these knobs.
    pub(crate) fn set<'a>(self, host: &mut impl RoundHost<'a>) {
        if let Some(lone) = host.lone() {
            *lone = self.lone;
        }
        if let Some(load) = host.load() {
            load.set_probe(self.probe);
        }
        let core = host.core();
        core.prefill_chunk = self.chunk;
        core.pool = self.pool;
        core.suffix = self.suffix;
        core.gumbel_coupled = self.gumbel;
    }

    pub(crate) fn encode(&self, w: &mut Writer) {
        let [grow, keep] = self.pool;
        let mut words = vec![
            self.chunk as u64,
            grow as u64,
            keep as u64,
            self.lone.least as u64,
            self.lone.near as u64,
            self.probe as u64,
            self.suffix.min_len as u64,
            self.suffix.max_k as u64,
        ];
        if self.gumbel {
            words.push(1);
        }
        w.u64s(&words);
    }

    pub(crate) fn decode(r: &mut Reader) -> Option<Self> {
        let raw = r.u64s()?;
        let (base, gumbel) = match raw.as_slice() {
            [a, b, c, d, e, f, g, h] => ([*a, *b, *c, *d, *e, *f, *g, *h], false),
            [a, b, c, d, e, f, g, h, x] => ([*a, *b, *c, *d, *e, *f, *g, *h], *x != 0),
            _ => return None,
        };
        let [chunk, grow, keep, least, near, probe, min_len, max_k] = base.map(|v| v as usize);
        Some(Self {
            chunk,
            pool: [grow, keep],
            lone: Lone { least, near },
            probe,
            suffix: SuffixCfg { min_len, max_k },
            gumbel,
        })
    }
}
