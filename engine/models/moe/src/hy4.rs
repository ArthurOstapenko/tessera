//! Tencent Hy4-flash: 4-stream iHC, gated MLA with sinks, LatentMoE.

use engram::EngramBlock;
use indexer::CompressedIndexer;
use moe::LatentMoe;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{
    CalibTaps, HyperWeights, NOPE, ROPE, Stack, Steps, Swiglu, cat, declare_parts, each_part,
    hc_post, part, port, push_visual, rows, step_ports_vis,
};

pub mod dfly;
mod engram;
mod indexer;
pub mod kfly;
mod moe;
pub mod vision;
pub use kfly::{KflyMeldConfig, KflyMeldMode};
pub use moe::{LatentExperts, PlainLatent, RotatedLatent};
use serde_json::json;
use std::marker::PhantomData;
use tessera_trace::DimName::*;
use tessera_trace::hf::{
    ATTENTION_BIAS, EPS, HEADS, HIDDEN, HIDDEN_ACT, LAYERS, TIED, TOP_K, VOCAB,
};
use tessera_trace::pick;
use tessera_trace::{
    Act, CalibTap, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear,
    Mask, Model, Norm, Pairs, PathSeg, Role, Size, Tensor, TensorType, Vector, Weights,
};
pub use vision::{VisionConfig, vision_program};

pub(super) const Q_LATENT: DimName = DimName::named("QLatent");
const LATENT: DimName = DimName::named("Latent");
const SWA_HEADS: DimName = DimName::named("SwaHeads");
const DENSE_FFN: DimName = DimName::named("DenseFfn");
const ROUTED_HIDDEN: DimName = DimName::named("RoutedHidden");
pub(super) const HC: DimName = DimName::named("Hc");
const HC_MIX: DimName = DimName::named("HcMix");
const HC_SCALE: DimName = DimName::named("HcScale");
const DSA_LAYERS: DimName = DimName::named("DsaLayers");
const SWA_LAYERS: DimName = DimName::named("SwaLayers");
const DENSE_LAYERS: DimName = DimName::named("DenseLayers");
const MOE_LAYERS: DimName = DimName::named("MoeLayers");
const ENGRAM_LAYERS: DimName = DimName::named("EngramLayers");
pub(super) const ENGRAM_HEADS: DimName = DimName::named("EngramHeads");
pub(super) const ENGRAM_HEAD_DIM: DimName = DimName::named("EngramHeadDim");
pub(super) const ENGRAM_DIM: DimName = DimName::named("EngramDim");
pub(super) const IDX_HEADS: DimName = DimName::named("IdxHeads");
pub(super) const IDX_DIM: DimName = DimName::named("IdxDim");
pub(super) const IDX_NOPE: DimName = DimName::named("IdxNope");
pub(super) const IDX_RATIO: DimName = DimName::named("IdxRatio");
const IDX_RAW_DIM: DimName = DimName::named("IdxRawDim");
const IDX_GRP_DIM: DimName = DimName::named("IdxGrpDim");

/// Epsilon for Engram RMSNorm layers.
pub(super) const ENGRAM_EPS: f32 = f32::EPSILON;

/// Multi-layer Engram lookup dimensions.
#[derive(Clone, Debug)]
pub struct Engram {
    /// Zero-based layer indices receiving Engram injection.
    pub layers: Vec<u64>,
    pub heads: u64,
    pub head_dim: u64,
}

impl Engram {
    pub fn dim(&self) -> u64 {
        self.heads * self.head_dim
    }
}

/// Compressed group DSA indexer dimensions.
#[derive(Clone, Copy, Debug)]
pub struct CompressedIndex {
    pub heads: u64,
    pub dim: u64,
    pub ratio: u64,
    pub group_topk: u64,
    pub candidate_topk: u64,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// DSA heads in `heads`, `v_head_dim` in `head_dim`.
    pub stack: Stack,
    pub swa_heads: u64,
    pub swa_window: u64,
    /// True for SWA layers, false for DSA layers.
    pub swa_pattern: Vec<bool>,
    pub dense_layers: u64,
    pub dense_ffn: u64,
    pub nope: u64,
    pub rope: u64,
    pub q_latent: u64,
    pub latent: u64,
    pub rope_theta_dsa: f32,
    pub rope_theta_swa: f32,
    pub hc_mult: u64,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub experts: u64,
    pub top_k: u64,
    pub routed_hidden: u64,
    pub route_scale: f32,
    pub swiglu_limit: Option<f32>,
    pub eps: f32,
    pub engram: Option<Engram>,
    pub index: Option<CompressedIndex>,
    pub mrope_section: [u32; 3],
    pub multimodal: bool,
    pub tied: bool,
    pub kfly_meld: Option<KflyMeldConfig>,
}

impl Config {
    /// Parses a Hugging Face `hy_v4_flash` `config.json`.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let at = At::text_or_top();
        for (key, want) in [
            (HIDDEN_ACT.name, json!("silu")),
            (ATTENTION_BIAS.name, json!(false)),
        ] {
            k.fix(&at, key, want);
        }
        let [vocab, hidden, layers, heads] =
            [VOCAB, HIDDEN, LAYERS, HEADS].map(|key| k.read(&at, key));
        let head_dim: u64 = k.read(&at, "v_head_dim");
        let ffn: u64 = k.read(&at, "moe_intermediate_size");
        let raw_pat: Vec<u64> = k.read(&at, "swa_pattern");
        let swa_pattern: Vec<bool> = raw_pat.iter().map(|&v| v != 0).collect();
        if swa_pattern.len() != layers as usize {
            k.misfit(
                &at.paths("swa_pattern")[0],
                format!("swa_pattern len {} != layers {layers}", swa_pattern.len()),
            );
        }
        let dsa_theta = read_rope_theta(k, &at, "deepseek_sparse_attention", 1e7);
        let swa_theta = read_rope_theta(k, &at, "sliding_attention", 1e4);
        let mrope_section: [u32; 3] = k.read_or(
            &at,
            "rope_parameters.deepseek_sparse_attention.mrope_section",
            [12, 10, 10],
        );
        let limit: f32 = k.read_or(&at, "swiglu_limit", 10.0);
        let engram_ids: Vec<u64> = k.read_or(&at, "engram_layer_ids", Vec::new());
        let engram = (!engram_ids.is_empty()).then(|| {
            let max_ng: u64 = k.read_or(&at, "engram_max_ngram_size", 3);
            let per_ng: u64 = k.read_or(&at, "engram_n_head_per_ngram", 8);
            let embed_per_ng: u64 = k.read_or(&at, "engram_n_embed_per_ngram", 768);
            let orders = max_ng.saturating_sub(1).max(1);
            let heads = per_ng * orders;
            let head_dim = (embed_per_ng * orders) / heads.max(1);
            Engram {
                layers: engram_ids
                    .into_iter()
                    .map(|id| id.saturating_sub(1))
                    .collect(),
                heads,
                head_dim,
            }
        });
        let ratio: u64 = k.read_or(&at, "compressed_indexer_compress_ratio", 0);
        let index = (ratio > 0).then(|| CompressedIndex {
            heads: k.read_or(&at, "compressed_indexer_num_attention_heads", 16),
            dim: k.read_or(&at, "compressed_indexer_head_dim", 128),
            ratio,
            group_topk: k.read_or(&at, "compressed_indexer_group_topk", 512),
            candidate_topk: k.read_or(&at, "compressed_indexer_candidate_topk", 2048),
        });
        Self {
            stack: Stack::sized(
                [vocab, hidden, layers, heads, head_dim, ffn],
                max_seqs,
                max_context,
            ),
            swa_heads: k.read(&at, "swa_num_attention_heads"),
            swa_window: k.read_or(&at, "sliding_window", 512),
            swa_pattern,
            dense_layers: k.read_or(&at, "first_k_dense_replace", 1),
            dense_ffn: k.read(&at, "intermediate_size"),
            nope: k.read(&at, "qk_nope_head_dim"),
            rope: k.read(&at, "qk_rope_head_dim"),
            q_latent: k.read(&at, "q_lora_rank"),
            latent: k.read(&at, "kv_lora_rank"),
            rope_theta_dsa: dsa_theta,
            rope_theta_swa: swa_theta,
            hc_mult: k.read_or(&at, "hc_mult", 4),
            hc_eps: k.read_or(&at, "hc_eps", 1e-6),
            hc_magnitude: k.read_or(&at, "hc_magnitude", 2.0),
            experts: k.read(&at, "n_routed_experts"),
            top_k: k.read(&at, TOP_K),
            routed_hidden: k.read(&at, "routed_expert_hidden_size"),
            route_scale: k.read_or(&at, "routed_scaling_factor", 1.0),
            swiglu_limit: (limit > 0.0).then_some(limit),
            eps: k.read(&at, EPS),
            engram,
            index,
            mrope_section,
            multimodal: false,
            tied: k.read_or(&at, TIED, false),
            kfly_meld: None,
        }
    }

    /// Hy4-flash at its released sizes.
    pub fn hy4_flash(max_seqs: u64, max_context: u64) -> Self {
        let swa_pattern: Vec<bool> = (0..42).map(|l| !(l == 0 || (l - 1) % 4 == 0)).collect();
        Self {
            stack: Stack::sized([120_832, 3072, 42, 32, 256, 1536], max_seqs, max_context),
            swa_heads: 64,
            swa_window: 512,
            swa_pattern,
            dense_layers: 1,
            dense_ffn: 13_824,
            nope: 192,
            rope: 64,
            q_latent: 1024,
            latent: 512,
            rope_theta_dsa: 1e7,
            rope_theta_swa: 1e4,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            experts: 512,
            top_k: 16,
            routed_hidden: 1536,
            route_scale: 3.998,
            swiglu_limit: Some(10.0),
            eps: 1e-5,
            engram: Some(Engram {
                layers: vec![1, 11, 21, 31],
                heads: 16,
                head_dim: 96,
            }),
            index: Some(CompressedIndex {
                heads: 16,
                dim: 128,
                ratio: 4,
                group_topk: 512,
                candidate_topk: 2048,
            }),
            mrope_section: [12, 10, 10],
            multimodal: false,
            tied: false,
            kfly_meld: None,
        }
    }

    /// Small two-layer Hy4-flash for unit and parity tests.
    pub fn hy4_small() -> Self {
        Self {
            stack: Stack::sized([32, 16, 2, 2, 8, 8], 2, 16),
            swa_heads: 4,
            swa_window: 4,
            swa_pattern: vec![false, true],
            dense_ffn: 16,
            nope: 4,
            rope: 4,
            q_latent: 8,
            latent: 8,
            rope_theta_dsa: 1e4,
            rope_theta_swa: 1e3,
            experts: 4,
            top_k: 2,
            routed_hidden: 8,
            route_scale: 2.0,
            engram: None,
            index: None,
            ..Self::hy4_flash(2, 16)
        }
    }

    /// Small two-layer Hy4-flash with compressed sparse indexing.
    pub fn hy4_small_sparse() -> Self {
        Self {
            index: Some(CompressedIndex {
                heads: 4,
                dim: 16,
                ratio: 4,
                group_topk: 2,
                candidate_topk: 8,
            }),
            ..Self::hy4_small()
        }
    }

    fn dsa_count(&self) -> u64 {
        self.swa_pattern.iter().filter(|&&s| !s).count() as u64
    }

    fn swa_count(&self) -> u64 {
        self.swa_pattern.iter().filter(|&&s| s).count() as u64
    }

    pub fn engram_slot(&self, layer: usize) -> Option<usize> {
        let eng = self.engram.as_ref()?;
        eng.layers.iter().position(|&l| l as usize == layer)
    }

    pub fn dims(&self) -> Vec<Dim> {
        let moe = self.stack.layers.saturating_sub(self.dense_layers);
        let mut own = vec![
            (SWA_HEADS, self.swa_heads),
            (Q_LATENT, self.q_latent),
            (LATENT, self.latent),
            (NOPE, self.nope),
            (ROPE, self.rope),
            (DENSE_FFN, self.dense_ffn),
            (ROUTED_HIDDEN, self.routed_hidden),
            (HC, self.hc_mult),
            (HC_MIX, self.hc_mult * 2),
            (HC_SCALE, 2),
            (Experts, self.experts),
            (TopK, self.top_k),
            (DSA_LAYERS, self.dsa_count()),
            (SWA_LAYERS, self.swa_count()),
            (DENSE_LAYERS, self.dense_layers),
            (MOE_LAYERS, moe),
        ];
        if let Some(eng) = &self.engram {
            own.extend([
                (ENGRAM_LAYERS, eng.layers.len() as u64),
                (ENGRAM_HEADS, eng.heads),
                (ENGRAM_HEAD_DIM, eng.head_dim),
                (ENGRAM_DIM, eng.dim()),
            ]);
        }
        if let Some(ix) = &self.index {
            own.extend([
                (IDX_HEADS, ix.heads),
                (IDX_DIM, ix.dim),
                (IDX_NOPE, ix.dim.saturating_sub(self.rope)),
                (IDX_RATIO, ix.ratio),
                (IDX_RAW_DIM, 2 * ix.dim),
                (IDX_GRP_DIM, ix.dim / ix.ratio.max(1)),
            ]);
        }
        self.stack.dims(&own)
    }
}

fn read_rope_theta(k: &mut Keys, at: &At, sub: &str, default: f32) -> f32 {
    let key = format!("rope_parameters.{sub}.rope_theta");
    k.read_or(at, key.as_str(), default)
}

fn hc_pre(w: &HyperWeights, hyper: &Tensor, lead: &[DimExpr], c: &Config) -> [Tensor; 2] {
    let axis = lead.len() as u32;
    let flat = hyper.reshape(cat(lead, [HC * Hidden]));
    let mixes = flat.rms(c.eps).matmul(&w.fn_w);
    let swap: Vec<u32> = (0..axis).chain([axis + 1, axis]).collect();
    let scaled = mixes
        .reshape(cat(lead, [HC_SCALE.into(), HC.into()]))
        .permute(&swap)
        .mul_vector(&w.scale)
        .permute(&swap)
        .reshape(cat(lead, [HC_MIX.into()]))
        .add_vector(&w.base);
    let pre = scaled
        .slice(axis, 0u64, HC)
        .act(Act::Sigmoid)
        .shift(c.hc_eps);
    let post = scaled
        .slice(axis, HC, HC)
        .act(Act::Sigmoid)
        .scale(c.hc_magnitude)
        .shift(c.hc_eps);
    [hyper.mix(axis, &pre), post]
}

fn hc_collapse(w: &HyperWeights, hyper: &Tensor, lead: &[DimExpr], c: &Config) -> Tensor {
    let axis = lead.len() as u32;
    let flat = hyper.reshape(cat(lead, [HC * Hidden]));
    let mixes = flat
        .rms(c.eps)
        .matmul(&w.fn_w)
        .reshape(cat(lead, [HC.into(), 1u64.into()]))
        .mul_vector(&w.scale)
        .reshape(cat(lead, [HC.into()]));
    let pre = mixes.add_vector(&w.base).act(Act::Sigmoid).shift(c.hc_eps);
    hyper.mix(axis, &pre)
}

pub(super) struct Dsa;
struct Swa;

pub(super) trait HeadCount {
    const DIM: DimName;
}

impl HeadCount for Dsa {
    const DIM: DimName = Heads;
}

impl HeadCount for Swa {
    const DIM: DimName = SWA_HEADS;
}

/// Gated absorbed MLA block with per-head sinks.
pub(super) struct GatedMla<H: HeadCount> {
    pub(super) input_norm: Norm,
    pub(super) q_a: Linear,
    pub(super) q_norm: Norm,
    pub(super) q_b: Linear,
    pub(super) kv_a: Linear,
    pub(super) kv_norm: Norm,
    pub(super) kv_b: Linear,
    pub(super) linear_gate: Linear,
    pub(super) o: Linear,
    pub(super) post_proj_norm: Norm,
    pub(super) sinks: Vector,
    _heads: PhantomData<H>,
}

impl<H: HeadCount> GatedMla<H> {
    pub(super) fn declare_with(m: &Model, path: &mut Vec<PathSeg>, q_lat: DimExpr) -> Self {
        let nh: DimExpr = H::DIM.into();
        let hid: DimExpr = Hidden.into();
        let lat: DimExpr = LATENT.into();
        let qk = nh.clone() * (NOPE + ROPE);
        let kvb = nh.clone() * (NOPE + HeadDim);
        let vo = nh.clone() * HeadDim;
        Self {
            input_norm: part(m, path, "input_norm", std::slice::from_ref(&hid)),
            q_a: part(m, path, "q_a", &[hid.clone(), q_lat.clone()]),
            q_norm: part(m, path, "q_norm", std::slice::from_ref(&q_lat)),
            q_b: part(m, path, "q_b", &[q_lat, qk]),
            kv_a: part(m, path, "kv_a", &[hid.clone(), LATENT + ROPE]),
            kv_norm: part(m, path, "kv_norm", std::slice::from_ref(&lat)),
            kv_b: part(m, path, "kv_b", &[lat, kvb]),
            linear_gate: part(m, path, "linear_gate", &[hid.clone(), vo.clone()]),
            o: part(m, path, "o", &[vo, hid.clone()]),
            post_proj_norm: part(m, path, "post_proj_norm", std::slice::from_ref(&hid)),
            sinks: part(m, path, "sinks", &[nh]),
            _heads: PhantomData,
        }
    }
}

impl<H: HeadCount> Weights for GatedMla<H> {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, _shape: &[DimExpr]) -> Self {
        Self::declare_with(m, path, Q_LATENT.into())
    }
}

impl<H: HeadCount> GatedMla<H> {
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        m: &Model,
        c: &Config,
        h_in: &Tensor,
        positions: &Tensor,
        mrope: Option<&Tensor>,
        lead: &[DimExpr],
        mask: Mask,
        theta: f32,
        step: Option<(&Kept, &Tensor)>,
        idx: Option<(&CompressedIndexer, Option<(&Kept, &Kept)>)>,
        tap_kv: bool,
        taps: &CalibTaps,
    ) -> (Tensor, Option<Tensor>) {
        let nh = H::DIM;
        let feat = lead.len() as u32;
        let head_ax = feat + 1;
        let h = h_in.rms_norm(&self.input_norm, c.eps);
        let qr = h.matmul(&self.q_a).rms_norm(&self.q_norm, c.eps);
        taps.note(CalibTap::QResid, &qr);
        let picked = idx.map(|(ix, caches)| {
            ix.pick(
                m,
                c,
                &h,
                &qr,
                positions,
                mrope,
                lead,
                step.map(|(_, s)| s),
                caches,
            )
        });
        let turn = |t: Tensor| match mrope {
            Some(mr) => t.mrope_pairs(mr, theta, c.mrope_section, true, Pairs::Adjacent),
            None => t.rope(positions, theta, Pairs::Adjacent),
        };
        let q = qr
            .matmul(&self.q_b)
            .reshape(cat(lead, [nh.into(), NOPE + ROPE]));
        let q_nope = q.slice(head_ax, 0u64, NOPE);
        let q_rope = turn(q.slice(head_ax, NOPE, ROPE));
        let kv = h.matmul(&self.kv_a);
        let latent = kv.slice(feat, 0u64, LATENT).rms_norm(&self.kv_norm, c.eps);
        taps.note(CalibTap::KvLatent, &latent);
        let shared = turn(kv.slice(feat, LATENT, ROPE));
        let scale = 1.0 / ((c.nope + c.rope) as f32).sqrt();
        let sinks = self.sinks.stored();
        let mut tapped_kv = None;
        let out = match step {
            None => {
                let q_cat = q_nope.concat(&q_rope);
                let per_head = latent
                    .matmul(&self.kv_b)
                    .reshape(cat(lead, [nh.into(), NOPE + HeadDim]));
                let sh_exp = shared
                    .reshape(cat(lead, [1u64.into(), ROPE.into()]))
                    .expand(feat, nh);
                let k = per_head.slice(head_ax, 0u64, NOPE).concat(&sh_exp);
                let v = per_head.slice(head_ax, NOPE, HeadDim);
                m.attend_sinks(mask, scale, [&q_cat, &k, &v], picked.as_ref(), sinks)
            }
            Some((kv_cache, slots)) => {
                let by = [slots, positions];
                let kv_flat = latent.concat(&shared);
                let kv_row = kv_flat.reshape(cat(lead, [1u64.into(), LATENT + ROPE]));
                let k_all = kv_row.append(kv_cache, by);
                if tap_kv {
                    tapped_kv = Some(kv_flat);
                }
                let set = || {
                    self.kv_b
                        .stored()
                        .reshape(vec![nh.into(), NOPE + HeadDim, LATENT.into()])
                };
                let swap = [1, 0, 2];
                let to_lat = set().slice(1, 0u64, NOPE).permute(&[0, 2, 1]);
                let q_abs = q_nope
                    .permute(&swap)
                    .matmul_rows(&to_lat)
                    .permute(&swap)
                    .concat(&q_rope);
                let raw = m.attend_rows_sinks(
                    mask,
                    scale,
                    [&q_abs, &k_all, &k_all],
                    by,
                    picked.as_ref(),
                    sinks,
                );
                let to_val = set().slice(1, NOPE, HeadDim);
                raw.slice(2, 0u64, LATENT)
                    .permute(&swap)
                    .matmul_rows(&to_val)
                    .permute(&swap)
            }
        };
        let gate = h.matmul(&self.linear_gate).act(Act::Sigmoid);
        let o_in = out.reshape(cat(lead, [nh * HeadDim])).mul(&gate);
        taps.note(CalibTap::OIn, &o_in);
        (
            o_in.matmul(&self.o).rms_norm(&self.post_proj_norm, c.eps),
            tapped_kv,
        )
    }
}

/// Layer-0 dense SwiGLU MLP with post-FC2 norm.
#[derive(Weights)]
struct DenseMlp {
    #[shape(Hidden)]
    post_attn_norm: Norm,
    #[shape(Hidden, DENSE_FFN)]
    mlp: Swiglu,
    #[shape(Hidden)]
    post_fc2_norm: Norm,
}

struct Hy4<E: LatentExperts> {
    embed: Embed,
    engram: Vec<EngramBlock>,
    attn_hc: Vec<HyperWeights>,
    mlp_hc: Vec<HyperWeights>,
    dsa: Vec<GatedMla<Dsa>>,
    indexers: Vec<CompressedIndexer>,
    swa: Vec<GatedMla<Swa>>,
    dense: Vec<DenseMlp>,
    moe: Vec<LatentMoe<E>>,
    hc_head: HyperWeights,
    norm: Norm,
    head: Option<Linear>,
    kfly: Option<kfly::KflyMeldWeights>,
}

impl<E: LatentExperts> Hy4<E> {
    fn declare(m: &Model, c: &Config) -> Self {
        let mut p = Vec::new();
        let hid: DimExpr = Hidden.into();
        let layers = c.stack.layers as usize;
        let eng_n = c.engram.as_ref().map_or(0, |e| e.layers.len());
        let moe_n = c.stack.layers.saturating_sub(c.dense_layers) as usize;
        let idx_n = if c.index.is_some() {
            c.dsa_count() as usize
        } else {
            0
        };
        Self {
            embed: part(m, &mut p, "embed", &[Vocab.into(), hid.clone()]),
            engram: each_part(&mut p, "engram", eng_n, |p| EngramBlock::declare(m, p, c)),
            attn_hc: declare_parts(
                m,
                &mut p,
                "attn_hc",
                layers,
                &[HC * Hidden, HC_MIX.into(), HC_SCALE.into()],
            ),
            mlp_hc: declare_parts(
                m,
                &mut p,
                "mlp_hc",
                layers,
                &[HC * Hidden, HC_MIX.into(), HC_SCALE.into()],
            ),
            dsa: declare_parts(m, &mut p, "dsa", c.dsa_count() as usize, &[]),
            indexers: each_part(&mut p, "indexers", idx_n, |p| {
                CompressedIndexer::declare(m, p)
            }),
            swa: declare_parts(m, &mut p, "swa", c.swa_count() as usize, &[]),
            dense: declare_parts(m, &mut p, "dense", c.dense_layers as usize, &[]),
            moe: declare_parts(m, &mut p, "moe", moe_n, &[]),
            hc_head: part(m, &mut p, "hc_head", &[HC * Hidden, HC.into(), 1u64.into()]),
            norm: part(m, &mut p, "norm", std::slice::from_ref(&hid)),
            head: (!c.tied).then(|| part(m, &mut p, "head", &[hid, Vocab.into()])),
            kfly: c.kfly_meld.as_ref().map(|kc| {
                p.push(PathSeg::Field("kfly".into()));
                let kw = kfly::KflyMeldWeights::declare(m, &mut p, c, kc);
                p.pop();
                kw
            }),
        }
    }
}

struct StepState<'a> {
    slots: &'a Tensor,
    taps: &'a [u64],
    kv: Vec<Kept>,
    idx_raw: Vec<Kept>,
    idx_grp: Vec<Kept>,
}

struct VisInputs<'a> {
    mrope: &'a Tensor,
    embeds: &'a Tensor,
    mask: &'a Tensor,
}

#[allow(clippy::too_many_arguments)]
fn run<E: LatentExperts>(
    m: &Model,
    c: &Config,
    w: &Hy4<E>,
    [tokens, positions]: [&Tensor; 2],
    ple: Option<&Tensor>,
    vis: Option<VisInputs<'_>>,
    step: Option<&StepState>,
    calib: &CalibTaps,
) -> (Tensor, Option<Tensor>) {
    let lead: Vec<DimExpr> = match step {
        Some(_) => vec![Rows.into()],
        None => rows([]),
    };
    let axis = lead.len() as u32;
    let base_emb = m.embed(tokens, &w.embed);
    let vis_mask = vis.as_ref().map(|v| v.mask.expand(axis, Hidden));
    let mrope = vis.as_ref().map(|v| v.mrope);
    let emb = match (&vis, &vis_mask) {
        (Some(v), Some(mask)) => base_emb.mul(mask).add(v.embeds),
        _ => base_emb,
    };
    let mut hyper = emb
        .reshape(cat(&lead, [1u64.into(), Hidden.into()]))
        .expand(axis, HC);
    let swa_mask = Mask::Back(c.swa_window.saturating_sub(1));
    let (mut di, mut si, mut mi) = (0usize, 0usize, 0usize);
    let mut tapped = Vec::new();

    let mut kfly_hid_top1: Option<Tensor> = None;
    let body = || {
        for l in 0..c.stack.layers as usize {
            let want_kv = step.is_some_and(|st| st.taps.contains(&(c.stack.layers + 2 + l as u64)));
            let want_router = step
                .is_some_and(|st| st.taps.contains(&(2 * c.stack.layers + 2 + l as u64)))
                && (l as u64) >= c.dense_layers;
            let kfly_kv_ti = if step.is_some() && want_kv {
                c.kfly_meld.as_ref().and_then(|kc| kc.kv_tap_index(l))
            } else {
                None
            };
            let kfly_need_hid_r1 = step.is_some()
                && c.kfly_meld.as_ref().is_some_and(|kc| {
                    kc.mode.uses_hid_router() && kc.hid_router_layer() == l as u64
                })
                && (l as u64) >= c.dense_layers;
            let kfly_need_kv_r1 = kfly_kv_ti.is_some()
                && c.kfly_meld
                    .as_ref()
                    .is_some_and(|kc| kc.mode.uses_kv_router());
            let need_kfly_r1 = kfly_need_kv_r1 || kfly_need_hid_r1;
            let want_layer_tap = want_kv || want_router;
            let mut layer_body = || {
                let mut h = hyper.clone();
                if let (Some(slot), Some(ple_t)) = (c.engram_slot(l), ple) {
                    let off = slot as u64 * c.engram.as_ref().expect("engram configured").dim();
                    h = w.engram[slot].apply(
                        c,
                        &h,
                        &ple_t.slice(axis, off, ENGRAM_DIM),
                        &lead,
                        vis_mask.as_ref(),
                    );
                }
                let [a_in, a_post] = hc_pre(&w.attn_hc[l], &h, &lead, c);
                let cache = step.map(|st| (&st.kv[l], st.slots));
                let mut attn_body = || {
                    if c.swa_pattern[l] {
                        let block = &w.swa[si];
                        si += 1;
                        block.apply(
                            m,
                            c,
                            &a_in,
                            positions,
                            mrope,
                            &lead,
                            swa_mask,
                            c.rope_theta_swa,
                            cache,
                            None,
                            want_kv,
                            calib,
                        )
                    } else {
                        let block = &w.dsa[di];
                        let idx = w.indexers.get(di).map(|ix| {
                            let ic = step.map(|st| (&st.idx_raw[di], &st.idx_grp[di]));
                            (ix, ic)
                        });
                        di += 1;
                        block.apply(
                            m,
                            c,
                            &a_in,
                            positions,
                            mrope,
                            &lead,
                            Mask::Causal,
                            c.rope_theta_dsa,
                            cache,
                            idx,
                            want_kv,
                            calib,
                        )
                    }
                };
                let (a_out, kv_tap) = if want_kv {
                    let [ao, kt] = m.composite(Composite::Attention, || {
                        let (ao, kt) = attn_body();
                        [ao, kt.expect("step kv tap")]
                    });
                    (ao, Some(kt))
                } else {
                    let [ao] = m.composite(Composite::Attention, || [attn_body().0]);
                    (ao, None)
                };
                h = hc_post(&h, &a_out, &a_post, &lead, HC);
                let [m_in, m_post] = hc_pre(&w.mlp_hc[l], &h, &lead, c);
                let (m_out, router_tap, top1_u32) = if (l as u64) < c.dense_layers {
                    let d = &w.dense[l];
                    let [mo] = m.composite(Composite::Mlp, || {
                        let normed = m_in.rms_norm(&d.post_attn_norm, c.eps);
                        [d.mlp.eval(&normed).rms_norm(&d.post_fc2_norm, c.eps)]
                    });
                    (mo, None, None)
                } else {
                    let moe = &w.moe[mi];
                    mi += 1;
                    if need_kfly_r1 || want_router {
                        let [mo, r_u32] = m.composite(Composite::Moe, || {
                            let (mo, r_u32) = moe.apply_with_top_ids(m, c, &m_in, calib);
                            [mo, r_u32]
                        });
                        let rt = want_router.then(|| r_u32.cast(DType::F32).slice(1, 0u64, 1u64));
                        (mo, rt, need_kfly_r1.then_some(r_u32))
                    } else {
                        let [mo] = m.composite(Composite::Moe, || [moe.apply(m, c, &m_in, calib)]);
                        (mo, None, None)
                    }
                };
                let kv_tap = match (kv_tap, kfly_kv_ti, &w.kfly, &c.kfly_meld) {
                    (Some(kt), Some(ti), Some(kw), Some(kc)) => {
                        Some(kw.apply_kv(m, c, kc.mode, &kt, top1_u32.as_ref(), ti))
                    }
                    (kt, _, _, _) => kt,
                };
                let merged_tap = match (kv_tap, router_tap) {
                    (Some(kt), Some(rt)) => Some(kt.concat(&rt)),
                    (Some(kt), None) => Some(kt),
                    (None, Some(rt)) => Some(rt),
                    (None, None) => None,
                };
                (
                    hc_post(&h, &m_out, &m_post, &lead, HC),
                    merged_tap,
                    top1_u32,
                )
            };
            let (next, kv_tap, top1_out) = if want_layer_tap && kfly_need_hid_r1 {
                let [nx, kt, r_u32] = m.composite(Composite::Layer, || {
                    let (nx, kt, r_u32) = layer_body();
                    [nx, kt.expect("layer tap"), r_u32.expect("kfly hid top1")]
                });
                (nx, Some(kt), Some(r_u32))
            } else if want_layer_tap {
                let [nx, kt] = m.composite(Composite::Layer, || {
                    let (nx, kt, _) = layer_body();
                    [nx, kt.expect("layer tap")]
                });
                (nx, Some(kt), None)
            } else if kfly_need_hid_r1 {
                let [nx, r_u32] = m.composite(Composite::Layer, || {
                    let (nx, _, r_u32) = layer_body();
                    [nx, r_u32.expect("kfly hid top1")]
                });
                (nx, None, Some(r_u32))
            } else {
                let [nx] = m.composite(Composite::Layer, || [layer_body().0]);
                (nx, None, None)
            };
            if let Some(r_u32) = top1_out {
                kfly_hid_top1 = Some(r_u32);
            }
            if let Some(kt) = kv_tap {
                tapped.push(kt);
            }
            hyper = next;
            if let Some(st) = step
                && st.taps.contains(&(l as u64 + 1))
            {
                tapped.push(hc_collapse(&w.hc_head, &hyper, &lead, c));
            }
        }
        let hidden = hc_collapse(&w.hc_head, &hyper, &lead, c).rms_norm(&w.norm, c.eps);
        if let Some(st) = step
            && st.taps.contains(&(c.stack.layers + 1))
        {
            let h_tap = match (&w.kfly, &c.kfly_meld) {
                (Some(kw), Some(kc)) => {
                    kw.apply_hid(m, c, kc.mode, &hidden, kfly_hid_top1.as_ref())
                }
                _ => hidden.clone(),
            };
            tapped.push(h_tap);
        }
        let logits = match &w.head {
            Some(head) => hidden.matmul(head),
            None => hidden.unembed(&w.embed),
        };
        (logits, tapped.into_iter().reduce(|a, b| a.concat(&b)))
    };
    let has_taps = step.is_some_and(|st| !st.taps.is_empty());
    if has_taps {
        let [logits, taps] = m.composite(Composite::Model, || {
            let (l, t) = body();
            [l, t.expect("requested taps")]
        });
        (logits, Some(taps))
    } else {
        let [logits] = m.composite(Composite::Model, || [body().0]);
        (logits, None)
    }
}

/// Whole-sequence forward graph.
pub fn program<E: LatentExperts>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w = Hy4::<E>::declare(&m, c);
    let mut ports = vec![
        port(Role::Tokens, [Seqs, Context], DType::U32),
        port(Role::Positions, [Seqs, Context], DType::U32),
    ];
    if c.engram.is_some() {
        let s = vec![Seqs.into(), Context.into(), ENGRAM_LAYERS * ENGRAM_DIM];
        ports.push(port(Role::Ple, s, DType::F32));
    }
    if c.multimodal {
        push_visual(&mut ports, &rows([]), true);
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let mut at = 2usize;
    let ple = c.engram.is_some().then(|| {
        let t = &ins[at];
        at += 1;
        t
    });
    let vis = c.multimodal.then(|| VisInputs {
        mrope: &ins[at],
        embeds: &ins[at + 1],
        mask: &ins[at + 2],
    });
    let calib = CalibTaps::default();
    let (logits, _) = run(&m, c, &w, [&ins[0], &ins[1]], ple, vis, None, &calib);
    calib.finish(&m, &logits)
}

/// Ragged step graph with kept MLA latent caches.
pub fn stepper<E: LatentExperts>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let w = Hy4::<E>::declare(&m, c);
    let masked = c.stack.steps == Steps::Masked;
    let ple = c.engram.as_ref().map(|_| {
        port(
            Role::Ple,
            vec![Rows.into(), ENGRAM_LAYERS * ENGRAM_DIM],
            DType::F32,
        )
    });
    let ([tokens, positions, slots], ple_in, vis_raw, allowed) =
        step_ports_vis(&m, masked, ple, c.multimodal, true);
    let vis = vis_raw.as_ref().map(|(mr, embeds, mask)| VisInputs {
        mrope: mr.as_ref().expect("mrope"),
        embeds,
        mask,
    });
    let (tokens, positions, slots) = (&tokens, &positions, &slots);
    let (ple_in, allowed) = (ple_in.as_ref(), allowed.as_ref());
    let kv_ty = TensorType::new(rows([DimExpr::Const(1), LATENT + ROPE]), DType::F32);
    let kv = (0..c.stack.layers).map(|_| m.kept(kv_ty.clone())).collect();
    let (idx_raw, idx_grp) = if c.index.is_some() {
        let dsa_n = c.dsa_count() as usize;
        let raw_ty = TensorType::new([Seqs, IDX_RATIO, IDX_RAW_DIM], DType::F32);
        let grp_ty = TensorType::new([Seqs, Context, IDX_GRP_DIM], DType::F32);
        (
            (0..dsa_n).map(|_| m.kept(raw_ty.clone())).collect(),
            (0..dsa_n).map(|_| m.kept(grp_ty.clone())).collect(),
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let state = StepState {
        slots,
        taps: &c.stack.taps,
        kv,
        idx_raw,
        idx_grp,
    };
    let (logits, taps) = run(
        &m,
        c,
        &w,
        [tokens, positions],
        ple_in,
        vis,
        Some(&state),
        &CalibTaps::default(),
    );
    pick(&m, &logits, allowed, taps.as_ref())
}

tessera_models_core::traced!("hy4", Config::hy4_small, Config::hy4_flash, [PlainLatent]);
