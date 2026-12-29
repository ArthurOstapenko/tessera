//! The MLA family's MoE router, with DeepSeek-V3 group limits.

use crate::mla::{Config, MoeOf};
use tessera_models_core::shared::{CalibTaps, ExpertSet, cat, routed_calib};
use tessera_trace::DimName::*;
use tessera_trace::{Act, DimExpr, DimName, Linear, Model, Tensor, Vector, Weights};

const GROUPS: DimName = DimName::named("Groups");
const GROUP_SIZE: DimName = DimName::named("GroupSize");
const KEEP_GROUPS: DimName = DimName::named("KeepGroups");
/// A group scores the sum of its best two experts.
const GROUP_BEST: u64 = 2;
/// Moves a one-ulp gap past the clamp at `-1`.
const STEEP: f32 = 1.267_650_6e30;
/// Pushes experts of dropped groups below every kept score.
const DROP: f32 = 1e30;

/// Masks all but the best groups. Ties may keep more.
fn group_mask(biased: &Tensor, lead: &[DimExpr]) -> Tensor {
    let axis = lead.len() as u32;
    let grouped = biased.reshape(cat(lead, [GROUPS.into(), GROUP_SIZE.into()]));
    let best = grouped.take(&grouped.top_k(GROUP_BEST));
    let score = best.mean(axis + 1).scale(GROUP_BEST as f32);
    let kept = score.take(&score.top_k(KEEP_GROUPS)).scale(-1.0);
    let floor = kept.take(&kept.top_k(1u64));
    let gap = score.add(&floor.expand(axis, GROUPS));
    let drop = gap.scale(STEEP).max(-1.0).min(0.0).scale(DROP);
    drop.reshape(cat(lead, [GROUPS.into(), 1u64.into()]))
        .expand(axis + 1, GROUP_SIZE)
        .reshape(cat(lead, [Experts.into()]))
}

/// The group sizes `route` uses, none without groups.
pub(crate) fn group_dims(c: &Config) -> Vec<(DimName, u64)> {
    if c.keep_groups < c.groups {
        let size = c.experts / c.groups;
        vec![
            (GROUPS, c.groups),
            (GROUP_SIZE, size),
            (KEEP_GROUPS, c.keep_groups),
        ]
    } else {
        Vec::new()
    }
}

/// Each row's top experts in its best groups, with weights.
pub(crate) fn route(c: &Config, router: &Linear, bias: &Vector, h: &Tensor) -> [Tensor; 2] {
    let scores = h.matmul(router).act(Act::Sigmoid);
    let mut biased = scores.add_vector(bias);
    if c.keep_groups < c.groups {
        let shape = &h.ty().shape.0;
        biased = biased.add(&group_mask(&biased, &shape[..shape.len() - 1]));
    }
    let ids = biased.top_k(TopK);
    let gates = scores.take(&ids).unit_sum().scale(c.route_scale);
    [ids, gates]
}

/// Routed experts and a shared one, however they are stored.
pub trait Routed: Weights {
    /// The block's output, recording calibration taps in `taps`.
    fn apply_calib(&self, m: &Model, c: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor;

    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        self.apply_calib(m, c, h, &CalibTaps::default())
    }

    /// Rotates a tap into this layer's input gauge, when present.
    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        h.clone()
    }
}

impl<E: ExpertSet> Routed for MoeOf<E> {
    /// Each row's top experts, weighted, plus the shared expert.
    fn apply_calib(&self, m: &Model, c: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor {
        let picks = route(c, &self.router, &self.router_bias, h);
        let shared = || self.shared.eval_tapped(h);
        routed_calib(m, &self.experts, h, picks, shared, taps)
    }

    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        self.experts.tap_gauge(h)
    }
}
