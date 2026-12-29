//! Compressed sparse attention for Ling text models.

use tessera_models_core::keys::{At, Keys};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub heads: u64,
    pub dim: u64,
    pub ratio: u64,
    pub budget: u64,
    pub eps: f32,
}

impl Config {
    pub(super) fn read(k: &mut Keys, at: &At, rope: u64) -> Option<Self> {
        let ratio = k.read_or(at, "index_compress_ratio", 1u64);
        if ratio <= 1 {
            return None;
        }
        let heads = k.read(at, "index_n_heads");
        let dim: u64 = k.read(at, "index_head_dim");
        let topk: u64 = k.read(at, "index_topk");
        let eps: f32 = k.read_or(at, "index_k_norm_eps", 1e-6);
        k.fix(at, "index_k_norm_type", "LayerNorm".into());
        k.fix(at, "index_weighted_pooling", true.into());
        k.fix(at, "indexer_rope_interleave", true.into());
        if heads == 0
            || dim == 0
            || dim < rope
            || !rope.is_multiple_of(2)
            || !dim.is_multiple_of(ratio)
        {
            k.misfit(
                "index_head_dim",
                "needs positive heads and dim >= even rope width",
            );
        }
        if topk == 0 || !topk.is_multiple_of(ratio) {
            k.misfit(
                "index_topk",
                "needs a positive multiple of index_compress_ratio",
            );
        }
        if !eps.is_finite() || eps <= 0.0 {
            k.misfit("index_k_norm_eps", "needs a finite positive value");
        }
        Some(Self {
            heads,
            dim,
            ratio,
            budget: topk / ratio,
            eps,
        })
    }
}

use crate::mla::{self, LATENT, Q_LATENT};
use tessera_models_core::shared::{NOPE, ROPE, cat, rows};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, DType, Dim, DimName, GroupIndex, Kept, Linear, Mask, Model, Pairs, Tensor, TensorType,
    Weights,
};

pub(crate) const CSA_LAYERS: DimName = DimName::named("CsaLayers");
pub(crate) const GATED_LAYERS: DimName = DimName::named("GatedLayers");
const IX_HEADS: DimName = DimName::named("CsaHeads");
const IX_DIM: DimName = DimName::named("CsaDim");
const IX_NOPE: DimName = DimName::named("CsaNope");
const RATIO: DimName = DimName::named("CsaRatio");
const RAW_DIM: DimName = DimName::named("CsaRawDim");
const GROUP_DIM: DimName = DimName::named("CsaGroupDim");

pub(super) fn dims(dims: &mut Vec<Dim>, ix: Option<&Config>) {
    let Some(ix) = ix else { return };
    let rope = dims
        .iter()
        .find(|d| d.name == ROPE)
        .expect("rope dimension");
    let tessera_trace::Size::Fixed(rope) = rope.size else {
        panic!("fixed rope")
    };
    for (name, size) in [
        (IX_HEADS, ix.heads),
        (IX_DIM, ix.dim),
        (IX_NOPE, ix.dim - rope),
        (RATIO, ix.ratio),
        (RAW_DIM, 2 * ix.dim),
        (GROUP_DIM, ix.dim / ix.ratio),
    ] {
        dims.push(Dim::fixed(name, size));
    }
}

pub(super) struct Raw(Tensor);

impl Weights for Raw {
    fn declare(
        m: &Model,
        path: &mut Vec<tessera_trace::PathSeg>,
        shape: &[tessera_trace::DimExpr],
    ) -> Self {
        Self(m.weight(path, TensorType::new(shape.to_vec(), DType::F32)))
    }
}

impl std::ops::Deref for Raw {
    type Target = Tensor;
    fn deref(&self) -> &Tensor {
        &self.0
    }
}

#[derive(Weights)]
pub struct Attention {
    #[flatten]
    pub(crate) base: mla::Attention<()>,
    #[shape(Heads * NOPE, LATENT)]
    w_kc: Raw,
    #[shape(Heads * LATENT, HeadDim)]
    w_vc: Raw,
    indexer: Indexer,
}

#[derive(Weights)]
pub(super) struct Indexer {
    #[shape(Q_LATENT, IX_HEADS * IX_DIM)]
    wq_b: Linear,
    #[shape(Hidden, IX_DIM)]
    wk: Linear,
    #[shape(Hidden, IX_DIM)]
    wk_gate: Linear,
    #[shape(RATIO, IX_DIM)]
    wk_gate_ape: Raw,
    #[shape(2u64, IX_DIM)]
    k_norm: Raw,
    #[shape(Hidden, IX_HEADS)]
    weights_proj: Linear,
}

pub struct Cache {
    kv: Kept,
    raw: Kept,
    groups: Kept,
}

impl Cache {
    pub fn new(m: &Model) -> Self {
        Self {
            kv: m.kept(TensorType::new(
                rows([1u64.into(), LATENT + ROPE]),
                DType::F32,
            )),
            raw: m.kept(TensorType::new([Seqs, RATIO, RAW_DIM], DType::F32)),
            groups: m.kept(TensorType::new([Seqs, Context, GROUP_DIM], DType::F32)),
        }
    }
}

impl Indexer {
    fn pick(
        &self,
        m: &Model,
        c: &crate::bailing::Config,
        h: &Tensor,
        qr: &Tensor,
        positions: &Tensor,
        step: Option<(&Tensor, &Cache)>,
    ) -> Tensor {
        let ix = c.index.expect("compressed indexer");
        let lead = if step.is_some() {
            vec![Rows.into()]
        } else {
            rows([])
        };
        let q = qr
            .matmul(&self.wq_b)
            .reshape(cat(&lead, [IX_HEADS.into(), IX_DIM.into()]));
        let last = q.ty().rank() as u32 - 1;
        let q = q
            .slice(last, 0u64, ROPE)
            .rope(positions, c.base.rope_theta, Pairs::Adjacent)
            .concat(&q.slice(last, ROPE, IX_NOPE));
        let hw = h.matmul(&self.weights_proj);
        let kv = h.matmul(&self.wk);
        let kg = h.matmul(&self.wk_gate);
        let kn = &*self.k_norm;
        let cfg = GroupIndex {
            ratio: ix.ratio as u32,
            rope: c.base.rope as u32,
            theta: c.base.rope_theta,
            eps: ix.eps,
            group_topk: ix.budget as u32,
            candidate_topk: ((ix.budget + 1) * ix.ratio) as u32,
            raw_state: None,
            group_cache: None,
            tree: false,
            layer_norm: true,
            rope_leading: true,
            include_complete_cur: true,
        };
        match step {
            Some((slots, cache)) => m.group_index_rows(
                cfg,
                [&q, &hw, &kv, &kg, &self.wk_gate_ape, kn],
                [slots, positions],
                [&cache.raw, &cache.groups],
            ),
            None => m.group_index(cfg, [&q, &hw, &kv, &kg, &self.wk_gate_ape, kn, positions]),
        }
    }
}

/// Uses the checkpoint’s split key and value projections.
pub fn attention(
    m: &Model,
    c: &crate::bailing::Config,
    (w, gate): (&Attention, &Linear),
    x: &Tensor,
    positions: &Tensor,
    step: Option<(&Tensor, &Cache)>,
) -> Tensor {
    let h = x.rms_norm(&w.base.norm, c.base.eps);
    attention_normed(m, c, (w, gate), &h, positions, step)
}

pub(crate) fn attention_normed(
    m: &Model,
    c: &crate::bailing::Config,
    (w, gate): (&Attention, &Linear),
    h: &Tensor,
    positions: &Tensor,
    step: Option<(&Tensor, &Cache)>,
) -> Tensor {
    let base = &c.base;
    let a = &w.base;
    let qr = h.matmul(&a.q_a).rms_norm(&a.q_norm, base.eps);
    let picked = w.indexer.pick(m, c, h, &qr, positions, step);
    let lead = if step.is_some() {
        vec![Rows.into()]
    } else {
        rows([])
    };
    let feature = lead.len() as u32;
    let q = qr
        .matmul(&a.q_b)
        .reshape(cat(&lead, [Heads.into(), NOPE + ROPE]));
    let nope = q.slice(feature + 1, 0u64, NOPE);
    let rope = q
        .slice(feature + 1, NOPE, ROPE)
        .rope(positions, base.rope_theta, Pairs::Adjacent);
    let (swap, back): (&[u32], &[u32]) = if step.is_some() {
        (&[1, 0, 2], &[1, 0, 2])
    } else {
        (&[2, 0, 1, 3], &[1, 2, 0, 3])
    };
    let q = nope
        .permute(swap)
        .matmul_rows(&w.w_kc.reshape([Heads, NOPE, LATENT]).permute(&[0, 2, 1]))
        .permute(back)
        .concat(&rope);
    let kv = h.matmul(&a.kv_a);
    let latent = kv
        .slice(feature, 0u64, LATENT)
        .rms_norm(&a.kv_norm, base.eps);
    let shared = kv
        .slice(feature, LATENT, ROPE)
        .rope(positions, base.rope_theta, Pairs::Adjacent);
    let keys = latent
        .concat(&shared)
        .reshape(cat(&lead, [1u64.into(), LATENT + ROPE]));
    let scale = 1.0 / ((base.nope + base.rope) as f32).sqrt();
    let out = match step {
        Some((slots, cache)) => {
            let by = [slots, positions];
            let keys = keys.append(&cache.kv, by);
            m.attend_rows(Mask::Causal, scale, [&q, &keys, &keys], by, Some(&picked))
        }
        None => m.attend(Mask::Causal, scale, [&q, &keys, &keys], Some(&picked)),
    };
    let out = out
        .slice(feature + 1, 0u64, LATENT)
        .permute(swap)
        .matmul_rows(&w.w_vc.reshape([Heads, LATENT, HeadDim]).permute(&[0, 2, 1]))
        .permute(back);
    let gate = h
        .matmul(gate)
        .act(Act::Sigmoid)
        .reshape(cat(&lead, [Heads.into(), 1u64.into()]));
    out.mul(&gate.expand(feature + 1, HeadDim))
        .reshape(cat(&lead, [Heads * HeadDim]))
        .matmul(&a.o)
}
