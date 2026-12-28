//! Native MTP speculative decoding over a target and MTP drafter.

use crate::solo::run_mtp_req;
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::spec_entry;
use crate::suffix::{DEFAULT_WIDE_CONF, MtpPolicy, SuffixCfg};
use tessera_engine_hooks::{Error, Hooks};
use tessera_speculate_core::follow::{check_solo_pair, solo_local_bad};
use tessera_speculate_draft::MtpDrafter;

/// Native MTP speculative decoding over a target and MTP pair.
pub struct MtpSpeculate<'a> {
    target: &'a mut dyn Hooks,
    drafter: &'a mut MtpDrafter,
    depth: usize,
    policy: MtpPolicy,
    prefill_chunk: Option<usize>,
}

impl<'a> MtpSpeculate<'a> {
    /// Pairs a tapped target engine with its MTP drafter.
    pub fn new(
        target: &'a mut dyn Hooks,
        drafter: &'a mut MtpDrafter,
        depth: usize,
    ) -> Result<Self, Error> {
        if target.rank().is_none() {
            check_solo_pair(target, drafter.hidden(), Some(depth), None, false)?;
            if solo_local_bad(target, drafter.solo_unmanaged()) {
                return Err(Error::Rows);
            }
        }
        let spec = SpecLen::fixed(depth)
            .with_cost(CostModel::mtp())
            .with_mtp_seeds();
        Ok(Self {
            target,
            drafter,
            depth,
            policy: MtpPolicy {
                spec,
                suffix: SuffixCfg::default(),
                draft_off: false,
                residual: true,
                wide_conf: DEFAULT_WIDE_CONF,
            },
            prefill_chunk: None,
        })
    }

    /// Configures adaptive or truncated draft length selection.
    pub fn with_spec_len(mut self, spec_len: SpecLen) -> Self {
        self.policy.spec = spec_len;
        self
    }

    /// Takes runtime speculation knobs.
    pub fn with_knobs(mut self, knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        self.policy.spec = self.policy.spec.tuned(&knob);
        self.policy.suffix = SuffixCfg::from_knob(&knob);
        self.policy.draft_off = knob("spec", "draft_mode").unwrap_or(0) == 1;
        self.policy.residual = knob("spec", "exact_sampled").unwrap_or(0) == 0;
        self
    }
}

spec_entry!(
    MtpSpeculate<'a>,
    MtpPolicy,
    policy,
    |s, target, req, pol, emit| run_mtp_req(
        target,
        s.drafter,
        s.depth,
        &mut s.policy.spec,
        req,
        pol,
        emit
    )
);
