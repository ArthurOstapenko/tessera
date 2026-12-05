//! KFly tap melding and head sign gauge for Qwen4.

use super::Config;
use tessera_models_core::shared::{each_part, part};
use tessera_trace::DimName::*;
use tessera_trace::{DimExpr, Embed, Linear, Model, PathSeg, Tensor, Vector};

/// KFly tap melding mode from sidecar metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KflyMeldMode {
    L3BijectiveK2,
}

impl KflyMeldMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "l3_bijective_k2" => Some(Self::L3BijectiveK2),
            _ => None,
        }
    }
}

/// Qwen4 KFly tap melding and head sign configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KflyMeldConfig {
    pub mode: KflyMeldMode,
    /// Zero-based layer indices whose taps are melded.
    pub tap_layers: Vec<u64>,
    /// Apply `kfly.head_signs` before `lm_head`.
    pub head_lock: bool,
}

impl KflyMeldConfig {
    pub fn tap_index(&self, layer: usize) -> Option<usize> {
        self.tap_layers.iter().position(|&l| l == layer as u64)
    }
}

struct KflyTapWeights {
    in_signs: Vector,
    keep_table: Embed,
    swap_table: Embed,
    sign_table: Embed,
}

impl KflyTapWeights {
    fn declare(m: &Model, p: &mut Vec<PathSeg>) -> Self {
        let hid: DimExpr = Hidden.into();
        let exp: DimExpr = Experts.into();
        let one: DimExpr = 1u64.into();
        Self {
            in_signs: part(m, p, "in_signs", std::slice::from_ref(&hid)),
            keep_table: part(m, p, "keep_table", &[exp.clone(), one.clone()]),
            swap_table: part(m, p, "swap_table", &[exp.clone(), one]),
            sign_table: part(m, p, "sign_table", &[exp, hid]),
        }
    }
}

pub(super) struct KflyMeldWeights {
    h128: Linear,
    head_signs: Option<Vector>,
    taps: Vec<KflyTapWeights>,
}

impl KflyMeldWeights {
    pub(super) fn declare(
        m: &Model,
        p: &mut Vec<PathSeg>,
        kcfg: &KflyMeldConfig,
        with_taps: bool,
    ) -> Self {
        let hid: DimExpr = Hidden.into();
        let b128: DimExpr = 128u64.into();
        let h128 = part(m, p, "h128", &[b128.clone(), b128]);
        let head_signs = kcfg
            .head_lock
            .then(|| part(m, p, "head_signs", std::slice::from_ref(&hid)));
        let n_taps = if with_taps { kcfg.tap_layers.len() } else { 0 };
        let taps = each_part(p, "tap", n_taps, |p| KflyTapWeights::declare(m, p));
        Self {
            h128,
            head_signs,
            taps,
        }
    }

    pub(super) fn apply_head_lock(&self, h: Tensor) -> Tensor {
        match &self.head_signs {
            Some(hs) => h.mul_vector(hs),
            None => h,
        }
    }

    /// Melds a tapped hidden row using top-1 routing.
    pub(super) fn apply_tap(
        &self,
        m: &Model,
        c: &Config,
        hidden: &Tensor,
        top1_u32: &Tensor,
        ti: usize,
    ) -> Tensor {
        let hid_dim = c.stack.hidden;
        debug_assert!(hid_dim.is_multiple_of(128));
        let tw = &self.taps[ti];
        let rows_x_blocks: DimExpr = DimExpr::Dim(Rows) * (hid_dim / 128);
        let xh = hidden
            .mul_vector(&tw.in_signs)
            .reshape(vec![rows_x_blocks, 128u64.into()])
            .matmul(&self.h128)
            .reshape(vec![Rows.into(), hid_dim.into()]);
        let half = hid_dim / 2;
        let sw = xh.slice(1, half, half).concat(&xh.slice(1, 0u64, half));
        let keep = m.embed(top1_u32, &tw.keep_table).expand(1, Hidden);
        let swap = m.embed(top1_u32, &tw.swap_table).expand(1, Hidden);
        let sgn = m.embed(top1_u32, &tw.sign_table);
        xh.mul(&keep).add(&sw.mul(&swap)).mul(&sgn)
    }
}
