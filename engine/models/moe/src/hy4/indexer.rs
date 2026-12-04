//! Compressed group DSA indexer block for Hy4-flash.

use super::{Config, IDX_DIM, IDX_HEADS, IDX_NOPE, IDX_RATIO, Q_LATENT};
use tessera_models_core::shared::{ROPE, cat, part};
use tessera_trace::DimName::Hidden;
use tessera_trace::{
    DType, DimExpr, GroupIndex, Kept, Linear, Model, Norm, Pairs, PathSeg, Tensor, TensorType,
    Vector,
};

pub(super) struct CompressedIndexer {
    q_proj: Linear,
    head_w: Linear,
    tk_proj: Linear,
    tk_norm: Norm,
    kv_proj: Linear,
    kg_proj: Linear,
    ape: Tensor,
    k_norm: Vector,
}

impl CompressedIndexer {
    pub(super) fn declare(m: &Model, path: &mut Vec<PathSeg>) -> Self {
        let hid: DimExpr = Hidden.into();
        let ql: DimExpr = Q_LATENT.into();
        let d: DimExpr = IDX_DIM.into();
        path.push(PathSeg::Field("ape".into()));
        let ape = m.weight(path, TensorType::new([IDX_RATIO, IDX_DIM], DType::F32));
        path.pop();
        Self {
            q_proj: part(m, path, "q_proj", &[ql, IDX_HEADS * IDX_DIM]),
            head_w: part(m, path, "head_w", &[hid.clone(), IDX_HEADS.into()]),
            tk_proj: part(m, path, "tk_proj", &[hid, d.clone()]),
            tk_norm: part(m, path, "tk_norm", std::slice::from_ref(&d)),
            kv_proj: part(m, path, "kv_proj", &[d.clone(), d.clone()]),
            kg_proj: part(m, path, "kg_proj", &[d.clone(), d.clone()]),
            ape,
            k_norm: part(m, path, "k_norm", std::slice::from_ref(&d)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pick(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        qr: &Tensor,
        positions: &Tensor,
        mrope: Option<&Tensor>,
        lead: &[DimExpr],
        slots: Option<&Tensor>,
        caches: Option<(&Kept, &Kept)>,
    ) -> Tensor {
        let ix = c.index.expect("indexer configured");
        let q_raw = qr
            .matmul(&self.q_proj)
            .reshape(cat(lead, [IDX_HEADS.into(), IDX_DIM.into()]));
        let last = lead.len() as u32 + 1;
        let turn = |t: Tensor| match mrope {
            Some(mr) => t.mrope_pairs(mr, c.rope_theta_dsa, c.mrope_section, true, Pairs::Adjacent),
            None => t.rope(positions, c.rope_theta_dsa, Pairs::Adjacent),
        };
        let q = if c.rope == 0 || c.rope >= ix.dim {
            turn(q_raw)
        } else {
            let front = q_raw.slice(last, 0u64, IDX_NOPE);
            front.concat(&turn(q_raw.slice(last, IDX_NOPE, ROPE)))
        };
        let hw_scale = 1.0 / ((ix.heads * ix.dim) as f32).sqrt();
        let hw = h.matmul(&self.head_w).scale(hw_scale);
        let tk = h.matmul(&self.tk_proj).rms_norm(&self.tk_norm, c.eps);
        let kv = tk.matmul(&self.kv_proj);
        let kg = tk.matmul(&self.kg_proj);
        let cfg = GroupIndex {
            ratio: ix.ratio as u32,
            rope: c.rope as u32,
            theta: c.rope_theta_dsa,
            eps: c.eps,
            group_topk: ix.group_topk as u32,
            candidate_topk: ix.candidate_topk as u32,
            raw_state: None,
            group_cache: None,
        };
        let kn = self.k_norm.stored();
        match (slots, caches) {
            (Some(sl), Some((raw, grp))) => m.group_index_rows(
                cfg,
                [&q, &hw, &kv, &kg, &self.ape, kn],
                [sl, positions],
                [raw, grp],
            ),
            _ => m.group_index(cfg, [&q, &hw, &kv, &kg, &self.ape, kn, positions]),
        }
    }
}
