//! Native MTP speculative decoding over a target and MTP drafter.

use crate::solo::run_mtp_req;
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::{check_solo_init, spec_entry};
use crate::suffix::{MtpPolicy, ProgVocab};
use std::sync::Arc;
use tessera_engine_hooks::{Error, Hooks};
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
        check_solo_init(
            target,
            drafter.hidden(),
            (Some(depth), None, false),
            drafter.solo_unmanaged(),
        )?;
        let spec = SpecLen::fixed(depth)
            .with_cost(CostModel::mtp())
            .with_mtp_seeds();
        Ok(Self {
            target,
            drafter,
            depth,
            policy: MtpPolicy::new(spec),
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
        let boot = self.policy.spec.clone();
        self.policy.apply_knobs(&boot, &knob);
        self
    }

    /// Attaches a digit vocabulary for progression suffix bypass.
    pub fn with_prog_vocab(mut self, vocab: Option<Arc<ProgVocab>>) -> Self {
        self.policy.prog_vocab = vocab;
        self
    }
}

spec_entry!(
    MtpSpeculate<'a>,
    MtpPolicy,
    policy,
    |s, target, req, pol, emit| {
        let mut pol = pol;
        pol.prog_vocab = s.policy.prog_vocab.clone();
        run_mtp_req(
            target,
            s.drafter,
            s.depth,
            &mut s.policy.spec,
            req,
            pol,
            emit,
        )
    }
);
