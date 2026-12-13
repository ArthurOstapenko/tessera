//! Runtime knob overrides applied to a boot `SpecLen` policy.

use super::SpecLen;
use super::length::{ADAPTIVE, FIXED, LENGTHS, SKIP_MAX, SKIP_MIN, ZERO_STREAK_SKIP};

/// Tunable cooldown thresholds for `k = 0` skip-drafting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkipCfg {
    pub min: usize,
    pub max: usize,
    pub zero_streak: u8,
}

impl Default for SkipCfg {
    fn default() -> Self {
        Self {
            min: SKIP_MIN,
            max: SKIP_MAX,
            zero_streak: ZERO_STREAK_SKIP,
        }
    }
}

impl SpecLen {
    /// Derives a live `SpecLen` from this boot policy and `knob`.
    pub fn tuned(&self, knob: &dyn Fn(&str, &str) -> Option<usize>) -> Self {
        let mut out = self.clone();
        if let Some(k) = knob("spec", "max_k").filter(|&k| k > 0) {
            out.max_k = k.min(self.max_k);
        }
        match knob("spec", "draft_mode").unwrap_or(0) {
            0 | 1 => {
                if out.max_k != self.max_k {
                    let filtered: Vec<usize> = self
                        .levels
                        .iter()
                        .copied()
                        .filter(|&k| k >= 1 && k <= out.max_k)
                        .collect();
                    out.levels = if filtered.is_empty() {
                        vec![out.max_k]
                    } else {
                        filtered
                    };
                }
            }
            2 => {
                out.length = FIXED;
                out.allow_zero = false;
                out.conf_prior = false;
                out.levels = LENGTHS[FIXED].levels(out.max_k);
            }
            3 => {
                out.length = ADAPTIVE;
                out.conf_prior = true;
                out.allow_zero = true;
                out = out.with_fine_levels();
            }
            other => unreachable!("spec:draft_mode {other} outside knob range 0..=3"),
        }
        out.lp_scale_milli =
            knob("spec", "lp_scale").unwrap_or(self.lp_scale_milli as usize) as u32;
        if let Some(prior) = knob("spec", "cal_prior") {
            out.prior = prior as f64 / 1000.0;
        }
        if let Some(decay) = knob("spec", "cal_pos_decay") {
            out.pos_decay = decay as f64 / 1000.0;
        }
        let smin = knob("spec", "skip_min").unwrap_or(self.skip.min).max(1);
        let smax = knob("spec", "skip_max").unwrap_or(self.skip.max).max(smin);
        let streak = knob("spec", "zero_streak")
            .unwrap_or(usize::from(self.skip.zero_streak))
            .max(1) as u8;
        out.skip = SkipCfg {
            min: smin,
            max: smax,
            zero_streak: streak,
        };
        out
    }
}
