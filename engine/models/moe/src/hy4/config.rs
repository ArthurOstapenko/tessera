//! Configuration parsing and presets for Hy4 and Hy4-flash.

use super::indexer::{CompressedIndex, IndexKind, StandardIndex, read_standard};
use super::kfly::KflyMeldConfig;
use super::{
    DENSE_FFN, DENSE_LAYERS, DSA_LAYERS, ENGRAM_DIM, ENGRAM_HEAD_DIM, ENGRAM_HEADS, ENGRAM_LAYERS,
    HC, HC_MIX, HC_SCALE, IDX_DIM, IDX_GRP_DIM, IDX_HEADS, IDX_NOPE, IDX_RATIO, IDX_RAW_DIM,
    INDEX_KEEP, LATENT, MOE_LAYERS, Q_LATENT, ROUTED_HIDDEN, SWA_HEADS, SWA_LAYERS,
};
use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{NOPE, ROPE, Stack};
use tessera_trace::Dim;
use tessera_trace::DimName::*;
use tessera_trace::hf::{
    ATTENTION_BIAS, EPS, HEADS, HIDDEN, HIDDEN_ACT, LAYERS, TIED, TOP_K, VOCAB,
};

/// Multi-layer Engram lookup dimensions.
#[derive(Clone, Debug)]
pub struct Engram {
    /// Zero-based layer indices receiving Engram injection.
    pub layers: Vec<u64>,
    pub heads: u64,
    pub head_dim: u64,
    pub tables: EngramTables,
}

/// Engram lookup table keys, in `Engram::layers` order.
#[derive(Clone, Debug, Default)]
pub struct EngramTables {
    /// One-based layer ids from the config.
    pub ids: Vec<u64>,
    /// Head vocabulary sizes of each layer.
    pub vocab_sizes: Vec<Vec<i64>>,
    pub seed: u64,
    pub max_ngram: u64,
    pub pad_token: i32,
    /// Lookups round each row through per-row E4M3.
    pub fp8_embedding: bool,
}

impl Engram {
    pub fn dim(&self) -> u64 {
        self.heads * self.head_dim
    }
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
    pub latent_moe: bool,
    pub routed_hidden: u64,
    pub route_scale: f32,
    pub swiglu_limit: Option<f32>,
    pub post_proj_norm: bool,
    pub post_fc2_norm: bool,
    pub eps: f32,
    pub engram: Option<Engram>,
    pub index: Option<IndexKind>,
    pub mrope_section: [u32; 3],
    pub multimodal: bool,
    pub tied: bool,
    pub kfly_meld: Option<KflyMeldConfig>,
}

impl Config {
    /// Parses a Hugging Face `hy_v4` or `hy_v4_flash` config.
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
        let raw_pat: Option<Vec<u64>> = k.read_or(&at, "swa_pattern", None);
        let is_flash = raw_pat.is_some();
        let swa_pattern: Vec<bool> = match raw_pat {
            Some(pat) => {
                if pat.len() != layers as usize {
                    k.misfit(
                        &at.paths("swa_pattern")[0],
                        format!("swa_pattern len {} != layers {layers}", pat.len()),
                    );
                }
                pat.iter().map(|&v| v != 0).collect()
            }
            None => vec![false; layers as usize],
        };
        let dsa_theta = if is_flash {
            read_rope_theta(k, &at, "deepseek_sparse_attention", 1e7)
        } else {
            let direct: Option<f32> = k.read_or(&at, "rope_parameters.rope_theta", None);
            direct.unwrap_or_else(|| read_rope_theta(k, &at, "deepseek_sparse_attention", 1e7))
        };
        let swa_theta = if is_flash {
            read_rope_theta(k, &at, "sliding_attention", 1e4)
        } else {
            1e4
        };
        let mrope_section: [u32; 3] = if is_flash {
            k.read_or(
                &at,
                "rope_parameters.deepseek_sparse_attention.mrope_section",
                [12, 10, 10],
            )
        } else {
            k.read_or(&at, "rope_parameters.mrope_section", [12, 10, 10])
        };
        let limit: f32 = k.read_or(&at, "swiglu_limit", 10.0);
        let engram_ids: Vec<u64> = k.read_or(&at, "engram_layer_ids", Vec::new());
        let engram = (!engram_ids.is_empty()).then(|| {
            let max_ng: u64 = k.read_or(&at, "engram_max_ngram_size", 3);
            let per_ng: u64 = k.read_or(&at, "engram_n_head_per_ngram", 8);
            let embed_per_ng: u64 = k.read_or(&at, "engram_n_embed_per_ngram", 768);
            let orders = max_ng.saturating_sub(1).max(1);
            let heads = per_ng * orders;
            let head_dim = (embed_per_ng * orders) / heads.max(1);
            let mut vocab_sizes = Vec::with_capacity(engram_ids.len());
            for id in &engram_ids {
                let key = format!("engram_layer_head_vocab_sizes.{id}");
                let groups: Vec<Vec<i64>> = k.read(&at, key.as_str());
                vocab_sizes.push(groups.concat());
            }
            let tables = EngramTables {
                vocab_sizes,
                seed: k.read(&at, "engram_seed"),
                max_ngram: max_ng,
                pad_token: k.read(&at, "engram_pad_id"),
                fp8_embedding: k.read_or(&at, "engram_fp8_embedding", true),
                ids: engram_ids.clone(),
            };
            Engram {
                layers: engram_ids.iter().map(|id| id.saturating_sub(1)).collect(),
                heads,
                head_dim,
                tables,
            }
        });
        let ratio: u64 = k.read_or(&at, "compressed_indexer_compress_ratio", 0);
        let index = if ratio > 0 {
            let dim: u64 = k.read_or(&at, "compressed_indexer_head_dim", 128);
            if !dim.is_multiple_of(ratio) {
                let why = format!("must divide compressed_indexer_head_dim {dim}");
                k.misfit(&at.path("compressed_indexer_compress_ratio"), why);
            }
            Some(IndexKind::Compressed(CompressedIndex {
                heads: k.read_or(&at, "compressed_indexer_num_attention_heads", 16),
                dim,
                ratio,
                group_topk: k.read_or(&at, "compressed_indexer_group_topk", 512),
                candidate_topk: k.read_or(&at, "compressed_indexer_candidate_topk", 2048),
            }))
        } else {
            read_standard(k, &at, layers)
        };
        let routed_opt: Option<u64> = k.read_or(&at, "routed_expert_hidden_size", None);
        let latent_moe = routed_opt.is_some();
        let routed_hidden = routed_opt.unwrap_or(hidden);
        Self {
            stack: Stack::sized(
                [vocab, hidden, layers, heads, head_dim, ffn],
                max_seqs,
                max_context,
            ),
            swa_heads: if is_flash {
                k.read(&at, "swa_num_attention_heads")
            } else {
                0
            },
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
            latent_moe,
            routed_hidden,
            route_scale: k.read_or(&at, "routed_scaling_factor", 1.0),
            swiglu_limit: (limit > 0.0).then_some(limit),
            post_proj_norm: is_flash,
            post_fc2_norm: is_flash,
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
            latent_moe: true,
            routed_hidden: 1536,
            route_scale: 3.998,
            swiglu_limit: Some(10.0),
            post_proj_norm: true,
            post_fc2_norm: true,
            eps: 1e-5,
            engram: Some(Engram {
                layers: vec![1, 11, 21, 31],
                heads: 16,
                head_dim: 96,
                tables: EngramTables::default(),
            }),
            index: Some(IndexKind::Compressed(CompressedIndex {
                heads: 16,
                dim: 128,
                ratio: 4,
                group_topk: 512,
                candidate_topk: 2048,
            })),
            mrope_section: [12, 10, 10],
            multimodal: false,
            tied: false,
            kfly_meld: None,
        }
    }

    /// Hy4 (774B) at its released sizes.
    pub fn hy4_full(max_seqs: u64, max_context: u64) -> Self {
        let full_layers: Vec<bool> = (0..78).map(|l| l == 0 || (l - 1) % 4 == 0).collect();
        Self {
            stack: Stack::sized([120_832, 6144, 78, 64, 256, 2048], max_seqs, max_context),
            swa_heads: 0,
            swa_window: 0,
            swa_pattern: vec![false; 78],
            dense_layers: 1,
            dense_ffn: 18_432,
            nope: 192,
            rope: 64,
            q_latent: 2048,
            latent: 512,
            rope_theta_dsa: 1e7,
            rope_theta_swa: 1e4,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            experts: 256,
            top_k: 8,
            latent_moe: false,
            routed_hidden: 6144,
            route_scale: 2.827,
            swiglu_limit: Some(10.0),
            post_proj_norm: false,
            post_fc2_norm: false,
            eps: 1e-5,
            engram: None,
            index: Some(IndexKind::Standard(StandardIndex {
                heads: 32,
                dim: 128,
                keep: 2048,
                full_layers,
            })),
            mrope_section: [12, 10, 10],
            multimodal: false,
            tied: false,
            kfly_meld: None,
        }
    }

    /// Small three-layer Hy4 with full and shared indexers.
    pub fn hy4_full_small() -> Self {
        Self {
            stack: Stack::sized([32, 16, 3, 4, 8, 8], 2, 16),
            swa_pattern: vec![false; 3],
            dense_ffn: 16,
            nope: 4,
            rope: 4,
            q_latent: 8,
            latent: 8,
            rope_theta_dsa: 1e4,
            experts: 4,
            top_k: 2,
            routed_hidden: 16,
            route_scale: 2.0,
            index: Some(IndexKind::Standard(StandardIndex {
                heads: 2,
                dim: 8,
                keep: 4,
                full_layers: vec![true, true, false],
            })),
            ..Self::hy4_full(2, 16)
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
            index: Some(IndexKind::Compressed(CompressedIndex {
                heads: 4,
                dim: 16,
                ratio: 4,
                group_topk: 2,
                candidate_topk: 8,
            })),
            ..Self::hy4_small()
        }
    }

    pub(super) fn dsa_count(&self) -> u64 {
        self.swa_pattern.iter().filter(|&&s| !s).count() as u64
    }

    pub(super) fn swa_count(&self) -> u64 {
        self.swa_pattern.iter().filter(|&&s| s).count() as u64
    }

    /// True for DSA layers with their own standard indexer.
    pub(super) fn std_full(&self, l: usize) -> bool {
        let full = matches!(&self.index, Some(IndexKind::Standard(s)) if s.full_layers[l]);
        full && !self.swa_pattern[l]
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
        match &self.index {
            Some(IndexKind::Compressed(ix)) => own.extend([
                (IDX_HEADS, ix.heads),
                (IDX_DIM, ix.dim),
                (IDX_NOPE, ix.dim.saturating_sub(self.rope)),
                (IDX_RATIO, ix.ratio),
                (IDX_RAW_DIM, 2 * ix.dim),
                (IDX_GRP_DIM, ix.dim / ix.ratio.max(1)),
            ]),
            Some(IndexKind::Standard(ix)) => own.extend([
                (IDX_HEADS, ix.heads),
                (IDX_DIM, ix.dim),
                (IDX_NOPE, ix.dim.saturating_sub(self.rope)),
                (INDEX_KEEP, ix.keep),
            ]),
            None => {}
        }
        self.stack.dims(&own)
    }
}

fn read_rope_theta(k: &mut Keys, at: &At, sub: &str, default: f32) -> f32 {
    let key = format!("rope_parameters.{sub}.rope_theta");
    k.read_or(at, key.as_str(), default)
}
