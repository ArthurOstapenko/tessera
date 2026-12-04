//! Engram n-gram gated injection into HY4 hyper-streams.

use super::{Config, ENGRAM_DIM, ENGRAM_EPS, ENGRAM_HEAD_DIM, ENGRAM_HEADS, HC};
use tessera_models_core::shared::{cat, declare_parts, part};
use tessera_trace::DimName::Hidden;
use tessera_trace::{
    Act, DType, DimExpr, Linear, Model, Norm, PathSeg, Shape, Tensor, TensorType, Vector,
};

/// Engram n-gram gated injection into hyper-streams.
pub(super) struct EngramBlock {
    head_norms: Tensor,
    val_w: Linear,
    val_b: Vector,
    key_w: Vec<Linear>,
    key_b: Vec<Vector>,
    norm_key: Vec<Norm>,
    norm_query: Vec<Norm>,
    pre_gamma: Vector,
    hc_scales: Vec<Vector>,
}

impl EngramBlock {
    pub(super) fn declare(m: &Model, p: &mut Vec<PathSeg>, c: &Config) -> Self {
        let hid: DimExpr = Hidden.into();
        let edim: DimExpr = ENGRAM_DIM.into();
        let hc = c.hc_mult as usize;
        p.push(PathSeg::Field("head_norms".into()));
        let head_norms = m.weight(
            p,
            TensorType::new(
                Shape(vec![ENGRAM_HEADS.into(), ENGRAM_HEAD_DIM.into()]),
                DType::F32,
            ),
        );
        p.pop();
        Self {
            head_norms,
            val_w: part(m, p, "val_w", &[edim.clone(), hid.clone()]),
            val_b: part(m, p, "val_b", std::slice::from_ref(&hid)),
            key_w: declare_parts(m, p, "key_w", hc, &[edim, hid.clone()]),
            key_b: declare_parts(m, p, "key_b", hc, std::slice::from_ref(&hid)),
            norm_key: declare_parts(m, p, "norm_key", hc, std::slice::from_ref(&hid)),
            norm_query: declare_parts(m, p, "norm_query", hc, std::slice::from_ref(&hid)),
            pre_gamma: part(m, p, "pre_gamma", std::slice::from_ref(&hid)),
            hc_scales: declare_parts(m, p, "hc_scales", hc, &[hid]),
        }
    }

    pub(super) fn apply(
        &self,
        c: &Config,
        hyper: &Tensor,
        raw: &Tensor,
        lead: &[DimExpr],
        vis_mask: Option<&Tensor>,
    ) -> Tensor {
        let axis = lead.len() as u32;
        let head_shape = cat(lead, [ENGRAM_HEADS.into(), ENGRAM_HEAD_DIM.into()]);
        let emb = raw
            .reshape(head_shape)
            .rms(ENGRAM_EPS)
            .mul(&self.head_norms)
            .reshape(cat(lead, [ENGRAM_DIM.into()]));
        let val = emb.matmul(&self.val_w).add_vector(&self.val_b);
        let main_sig = val.rms(ENGRAM_EPS).mul_vector(&self.pre_gamma);

        let flat = cat(lead, [Hidden.into()]);
        let scalar = cat(lead, [1u64.into()]);
        let scale = (c.stack.hidden as f32).sqrt();
        let mut joined: Option<Tensor> = None;
        for hc in 0..c.hc_mult as usize {
            let key = emb.matmul(&self.key_w[hc]).add_vector(&self.key_b[hc]);
            let key_n = key.rms_norm(&self.norm_key[hc], ENGRAM_EPS);
            let h_hc = hyper.slice(axis, hc as u64, 1u64).reshape(flat.clone());
            let q_n = h_hc.rms_norm(&self.norm_query[hc], ENGRAM_EPS);
            let gate = key_n
                .mul(&q_n)
                .mean(axis)
                .scale(scale)
                .act(Act::SignedSqrt)
                .act(Act::Sigmoid)
                .reshape(scalar.clone())
                .expand(axis, Hidden);
            let branch = main_sig.mul_vector(&self.hc_scales[hc]);
            let delta = main_sig.mul(&gate).add(&branch);
            let out = match vis_mask {
                Some(mask) => h_hc.add(&delta.mul(mask)),
                None => h_hc.add(&delta),
            };
            joined = Some(match joined {
                None => out,
                Some(prev) => prev.concat(&out),
            });
        }
        joined
            .expect("hc_mult > 0")
            .reshape(cat(lead, [HC.into(), Hidden.into()]))
    }
}
