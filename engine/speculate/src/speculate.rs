//! DFlash speculative decoding over a target and drafter.

use crate::solo::SoloKept;
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::{run_dflash_req, spec_entry};
use crate::suffix::{MtpPolicy, SuffixCfg};
use tessera_engine_hooks::{Error, Hooks};
use tessera_speculate_draft::Drafter;

/// DFlash speculative decoding over a target and drafter pair.
pub struct Speculate<'a> {
    target: &'a mut dyn Hooks,
    drafter: &'a mut Drafter,
    policy: MtpPolicy,
    prefill_chunk: Option<usize>,
    gumbel_coupled: bool,
    dflash_overlap: bool,
    kept: Option<SoloKept>,
}

impl<'a> Speculate<'a> {
    /// Pairs a tapped target engine with its DFlash drafter.
    pub fn new(target: &'a mut dyn Hooks, drafter: &'a mut Drafter) -> Result<Self, Error> {
        if target.tap_width().ok_or(Error::Taps)? != drafter.tap_width() {
            return Err(Error::Rows);
        }
        let spec = SpecLen::fixed(drafter.max_draft_k(false))
            .with_cost(CostModel::dflash())
            .with_block_draft();
        Ok(Self {
            target,
            drafter,
            policy: MtpPolicy {
                spec,
                suffix: SuffixCfg::default(),
            },
            prefill_chunk: None,
            gumbel_coupled: false,
            dflash_overlap: true,
            kept: None,
        })
    }

    /// Configures adaptive or truncated draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.policy.spec = spec_len;
        self
    }

    /// Takes runtime speculation knobs.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.policy.suffix = SuffixCfg::from_knob(&knob);
        self.gumbel_coupled = knob("spec", "gumbel_coupled").unwrap_or(0) != 0;
        self.dflash_overlap = knob("spec", "dflash_overlap").unwrap_or(1) != 0;
        self
    }

    /// Keeps rows for follow-up prompts. Gives whether reuse is on.
    pub fn reuse(&mut self) -> bool {
        let t = &*self.target;
        let paged = t.lanes().is_some();
        if t.rank().is_some() || paged || (t.stateful() && !t.exact_tail_reusable()) {
            return false;
        }
        self.kept = Some(SoloKept::new(t));
        true
    }
}

spec_entry!(
    Speculate<'a>,
    MtpPolicy,
    policy,
    gumbel = gumbel_coupled,
    |s, t, req, pol, emit| {
        let (sp, ov, kept) = (&mut s.policy.spec, s.dflash_overlap, s.kept.as_mut());
        run_dflash_req(t, s.drafter, sp, req, (pol, ov), kept, emit)
    }
);
