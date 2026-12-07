//! Which drafter a dual selector uses next.

use super::DualSelector;
use tessera_speculate_core::adaptive::Mode;

/// Chooses the drafter. Ranks name a choice by its index.
pub(super) trait Switch: Sync {
    /// Whether the next round drafts with MTP.
    fn want_mtp(&self, selector: &DualSelector) -> bool;
}

/// Every choice, in wire order.
pub(super) static SWITCHES: [&dyn Switch; 1] = [&Dwell];
pub(super) const DWELL: usize = 0;

/// Keeps a drafter for `dwell` rounds, then needs `margin`.
struct Dwell;

impl Switch for Dwell {
    fn want_mtp(&self, selector: &DualSelector) -> bool {
        let structured = selector.mode.mode() != Mode::Prose;
        if selector.use_mtp && structured {
            return false;
        }
        let dwell = if !selector.use_mtp && structured {
            selector.dwell.max(12)
        } else if !selector.use_mtp {
            (selector.dwell / 2).max(1)
        } else {
            selector.dwell
        };
        if selector.since < dwell {
            return selector.use_mtp;
        }
        let (mtp, dflash) = selector.rates();
        let gain = 1.0 + selector.active_margin();
        match selector.use_mtp {
            true => mtp * gain >= dflash,
            false => mtp > dflash * gain,
        }
    }
}
