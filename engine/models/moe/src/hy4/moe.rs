//! Latent MoE blocks for Hy4.

use super::{Config, ROUTED_HIDDEN};
use tessera_models_core::shared::CalibTaps;
use tessera_models_core::shared::{Dense, ROTATION, Swiglu, cat, swiglu_tapped};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, CalibTap, DimExpr, Embed, Linear, Linears, Model, Norm, Tensor, Vector, Weights,
};

/// Clamps `gate <= limit` and `-limit <= up <= limit`.
fn clamp_swiglu(gate: Tensor, up: Tensor, limit: Option<f32>) -> [Tensor; 2] {
    match limit {
        Some(lim) => [gate.min(lim), up.min(lim).max(-lim)],
        None => [gate, up],
    }
}

/// Routed latent experts in `ROUTED_HIDDEN` space.
pub trait LatentExperts: Weights {
    type Shared: Dense;

    fn apply_routed(
        &self,
        m: &Model,
        x_lat: &Tensor,
        picks: [&Tensor; 2],
        limit: Option<f32>,
    ) -> Tensor;
}

/// Plain routed latent experts.
#[derive(Weights)]
pub struct PlainLatent {
    #[shape(Experts, ROUTED_HIDDEN, Ffn)]
    pub ex_gate: Linears,
    #[shape(Experts, ROUTED_HIDDEN, Ffn)]
    pub ex_up: Linears,
    #[shape(Experts, Ffn, ROUTED_HIDDEN)]
    pub ex_down: Linears,
}

impl LatentExperts for PlainLatent {
    type Shared = Linear;

    fn apply_routed(
        &self,
        m: &Model,
        x_lat: &Tensor,
        [ids, gates]: [&Tensor; 2],
        limit: Option<f32>,
    ) -> Tensor {
        let on = |set: &Linears, x: &Tensor| x.matmul_rows(&m.pick(set, ids));
        let [g, u] = clamp_swiglu(on(&self.ex_gate, x_lat), on(&self.ex_up, x_lat), limit);
        let inner = g.act(Act::Silu).mul(&u);
        let picks = x_lat.ty().rank() as u32 - 1;
        on(&self.ex_down, &inner).mix(picks, gates)
    }
}

/// Exlr8 rotated routed latent experts.
#[derive(Weights)]
pub struct RotatedLatent {
    #[shape(ROUTED_HIDDEN)]
    pub signs_in: Vector,
    #[shape(ROUTED_HIDDEN)]
    pub signs_out: Vector,
    #[shape(Experts, ROUTED_HIDDEN, Ffn)]
    pub ex_gate: Linears,
    #[shape(Experts, ROUTED_HIDDEN)]
    pub ex_gate_su: Embed,
    #[shape(Experts, Ffn)]
    pub ex_gate_sv: Embed,
    #[shape(Experts, ROUTED_HIDDEN, Ffn)]
    pub ex_up: Linears,
    #[shape(Experts, ROUTED_HIDDEN)]
    pub ex_up_su: Embed,
    #[shape(Experts, Ffn)]
    pub ex_up_sv: Embed,
    #[shape(Experts, Ffn, ROUTED_HIDDEN)]
    pub ex_down: Linears,
    #[shape(Experts, Ffn)]
    pub ex_down_su: Embed,
    #[shape(Experts, ROUTED_HIDDEN)]
    pub ex_down_sv: Embed,
}

impl LatentExperts for RotatedLatent {
    type Shared = Linear;

    fn apply_routed(
        &self,
        m: &Model,
        x_lat: &Tensor,
        [ids, gates]: [&Tensor; 2],
        limit: Option<f32>,
    ) -> Tensor {
        let picks = x_lat.ty().rank() as u32 - 1;
        let lead = &x_lat.ty().shape.0[..picks as usize];
        let x_rot = x_lat
            .mul_vector(&self.signs_in)
            .reshape(cat(lead, [DimExpr::Const(1), ROUTED_HIDDEN.into()]))
            .expand(picks, TopK);
        let turn = |x: &Tensor, set: &Linears, su: &Embed, sv: &Embed| {
            let turned = x
                .mul(&m.embed(ids, su))
                .hadamard(ROTATION)
                .matmul_rows(&m.pick(set, ids));
            turned.hadamard(ROTATION).mul(&m.embed(ids, sv))
        };
        let g = turn(&x_rot, &self.ex_gate, &self.ex_gate_su, &self.ex_gate_sv);
        let u = turn(&x_rot, &self.ex_up, &self.ex_up_su, &self.ex_up_sv);
        let [g, u] = clamp_swiglu(g, u, limit);
        let inner = g.act(Act::Silu).mul(&u);
        let out = turn(&inner, &self.ex_down, &self.ex_down_su, &self.ex_down_sv);
        out.mix(picks, gates).mul_vector(&self.signs_out)
    }
}

/// LatentMoE block with shared expert and combine norm.
#[derive(Weights)]
pub(super) struct LatentMoe<E: LatentExperts> {
    #[shape(Hidden)]
    post_attn_norm: Norm,
    #[shape(Hidden, Experts)]
    router: Linear,
    #[shape(Experts)]
    router_bias: Vector,
    #[shape(Hidden, ROUTED_HIDDEN)]
    routed_down: Linear,
    routed: E,
    #[shape(ROUTED_HIDDEN, Hidden)]
    routed_up: Linear,
    #[shape(Hidden, Ffn)]
    shared: Swiglu<E::Shared>,
    #[shape(Hidden)]
    combine_norm: Norm,
}

impl<E: LatentExperts> LatentMoe<E> {
    fn apply_inner(
        &self,
        m: &Model,
        c: &Config,
        h_in: &Tensor,
        taps: &CalibTaps,
    ) -> (Tensor, Tensor) {
        let h = h_in.rms_norm(&self.post_attn_norm, c.eps);
        let probs = h.matmul(&self.router).act(Act::Sigmoid);
        let scores = probs.add_vector(&self.router_bias);
        let ids = scores.top_k(TopK);
        let gates = probs.take(&ids).unit_sum().scale(c.route_scale);
        taps.note(CalibTap::RouterIds, &ids);
        taps.note(CalibTap::RouterGates, &gates);
        let x_lat = h.matmul(&self.routed_down);
        let y_lat = self
            .routed
            .apply_routed(m, &x_lat, [&ids, &gates], c.swiglu_limit);
        let y_routed = y_lat.matmul(&self.routed_up);
        let [y_shared, sh_in] =
            swiglu_tapped(&h, [&self.shared.gate, &self.shared.up, &self.shared.down]);
        taps.note(CalibTap::SharedDownIn, &sh_in);
        (
            y_routed.add(&y_shared).rms_norm(&self.combine_norm, c.eps),
            scores,
        )
    }

    pub(super) fn apply(&self, m: &Model, c: &Config, h_in: &Tensor, taps: &CalibTaps) -> Tensor {
        self.apply_inner(m, c, h_in, taps).0
    }

    pub(super) fn apply_with_top1_u32(
        &self,
        m: &Model,
        c: &Config,
        h_in: &Tensor,
        taps: &CalibTaps,
    ) -> (Tensor, Tensor) {
        let (out, scores) = self.apply_inner(m, c, h_in, taps);
        (out, scores.top_k(1u64).reshape(vec![Rows.into()]))
    }
}
