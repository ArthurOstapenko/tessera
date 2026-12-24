//! Online dual-drafter selection combining DFlash and native MTP.

use crate::solo::run_dual_req;
use crate::spec_len::{CostModel, SpecLen};
use crate::spec_loop::spec_entry;
pub(crate) use tessera_engine_hooks::split_taps;
use tessera_engine_hooks::{Error, Hooks};
pub use tessera_speculate_core::dual_selector::DualSelector;
use tessera_speculate_core::follow::{check_solo_pair, solo_local_bad};
pub(crate) use tessera_speculate_draft::dual_state::{DualState, DualStep};
use tessera_speculate_draft::{Drafter, MtpDrafter};

/// Dual-drafter speculative decoding combining DFlash and native MTP.
pub struct DualSpeculate<'a> {
    target: &'a mut dyn Hooks,
    dflash: &'a mut Drafter,
    mtp: &'a mut MtpDrafter,
    depth: usize,
    selector: DualSelector,
    prefill_chunk: Option<usize>,
}

impl<'a> DualSpeculate<'a> {
    /// Pairs a dual-tapped target engine with DFlash and MTP drafters.
    pub fn new(
        target: &'a mut dyn Hooks,
        dflash: &'a mut Drafter,
        mtp: &'a mut MtpDrafter,
        depth: usize,
    ) -> Result<Self, Error> {
        if target.rank().is_none() {
            let w = dflash.tap_width() + mtp.hidden();
            let need = depth.max(dflash.draft_k());
            check_solo_pair(target, w, Some(depth), Some(need), true)?;
            if solo_local_bad(target, dflash.paged_unmanaged() || mtp.solo_unmanaged()) {
                return Err(Error::Rows);
            }
        }
        let d_len = SpecLen::fixed(dflash.draft_k()).with_cost(CostModel::dual_dflash());
        let m_len = SpecLen::fixed(depth)
            .with_cost(CostModel::dual_mtp())
            .with_mtp_seeds();
        crate::spec_loop::drop_all_stages(dflash);
        Ok(Self {
            target,
            dflash,
            mtp,
            depth,
            selector: DualSelector::new(d_len, m_len),
            prefill_chunk: None,
        })
    }

    /// Replaces the online drafter selector configuration.
    pub fn with_selector(mut self, selector: DualSelector) -> Self {
        self.selector = selector;
        self
    }
}

spec_entry!(
    DualSpeculate<'a>,
    DualSelector,
    selector,
    |s, target, req, sel, emit| run_dual_req(target, s.dflash, s.mtp, s.depth, req, sel, emit)
);
