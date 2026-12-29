//! Latent MoE weights and coded two-projection experts.

use super::{ROTATION, Swiglu, cat};
use std::marker::PhantomData;
use tessera_trace::DimName::*;
use tessera_trace::{
    DimExpr, DimName, Embed, Linear, Linears, Model, Norm, PathSeg, Tensor, Vector, Weights, part,
};

/// Width of a shared expert.
pub const SHARED_FFN: DimName = DimName::named("SharedFfn");
/// Latent width that routed experts read.
pub const ROUTED_HIDDEN: DimName = DimName::named("RoutedHidden");

/// Latent MoE with down/up projections, routed norm, shared experts.
#[derive(Weights)]
pub struct LatentMoe<E: Weights, S: Weights = Swiglu> {
    #[shape(Hidden, Experts)]
    pub router: Linear,
    #[shape(Experts)]
    pub router_bias: Vector,
    #[shape(Hidden, ROUTED_HIDDEN)]
    pub down_proj: Linear,
    #[flatten]
    #[shape(S0)]
    pub experts: E,
    #[shape(ROUTED_HIDDEN)]
    pub routed_norm: Norm,
    #[shape(ROUTED_HIDDEN, Hidden)]
    pub up_proj: Linear,
    #[shape(Hidden, SHARED_FFN)]
    pub shared: S,
}

/// Width that a coded expert pair reads and writes.
pub trait ExpertIn {
    const DIM: DimName;
}

/// Experts on the model width.
pub struct HiddenIn;

impl ExpertIn for HiddenIn {
    const DIM: DimName = Hidden;
}

/// Experts on the routed latent width.
pub struct RoutedIn;

impl ExpertIn for RoutedIn {
    const DIM: DimName = ROUTED_HIDDEN;
}

/// Coded up and down experts between 128-channel Hadamard rotations.
pub struct CodedPair<I: ExpertIn> {
    pub signs_in: Vector,
    pub signs_out: Vector,
    pub up: Linears,
    pub up_su: Embed,
    pub up_sv: Embed,
    pub down: Linears,
    pub down_su: Embed,
    pub down_sv: Embed,
    width: PhantomData<I>,
}

impl<I: ExpertIn> Weights for CodedPair<I> {
    /// `s` is empty for `Ffn` inner width, else `[inner]`.
    fn declare(m: &Model, p: &mut Vec<PathSeg>, s: &[DimExpr]) -> Self {
        let f: DimExpr = match s {
            [] => Ffn.into(),
            [f] => f.clone(),
            _ => panic!("{p:?}: coded pair expects empty shape or [inner]"),
        };
        let (e, d): (DimExpr, DimExpr) = (Experts.into(), I::DIM.into());
        let ed = [e.clone(), d.clone()];
        let ef = [e.clone(), f.clone()];
        Self {
            signs_in: part(m, p, "signs_in", std::slice::from_ref(&d)),
            signs_out: part(m, p, "signs_out", std::slice::from_ref(&d)),
            up: part(m, p, "up", &[e.clone(), d.clone(), f.clone()]),
            up_su: part(m, p, "up_su", &ed),
            up_sv: part(m, p, "up_sv", &ef),
            down: part(m, p, "down", &[e, f, d]),
            down_su: part(m, p, "down_su", &ef),
            down_sv: part(m, p, "down_sv", &ed),
            width: PhantomData,
        }
    }
}

impl<I: ExpertIn> CodedPair<I> {
    /// One row per pick of `ids`, before the gate mix.
    pub fn apply_pair(
        &self,
        m: &Model,
        h: &Tensor,
        ids: &Tensor,
        act: impl Fn(Tensor) -> Tensor,
        rotate_down_input: bool,
    ) -> Tensor {
        let picks = h.ty().rank() as u32 - 1;
        let lead = &h.ty().shape.0[..picks as usize];
        let slots = h
            .mul_vector(&self.signs_in)
            .reshape(cat(lead, [DimExpr::Const(1), I::DIM.into()]))
            .expand(picks, TopK);
        let turn = |x: &Tensor, codes: &Linears, su: &Embed, sv: &Embed, rotate_in: bool| {
            let x = x.mul(&m.embed(ids, su));
            let x = if rotate_in { x.hadamard(ROTATION) } else { x };
            x.matmul_rows(&m.pick(codes, ids))
                .hadamard(ROTATION)
                .mul(&m.embed(ids, sv))
        };
        let inner = act(turn(&slots, &self.up, &self.up_su, &self.up_sv, true));
        let (su, sv) = (&self.down_su, &self.down_sv);
        turn(&inner, &self.down, su, sv, rotate_down_input).mul_vector(&self.signs_out)
    }
}
