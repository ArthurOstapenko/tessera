//! Configuration types and `config.json` parsing for Hy4 DFly2 / DFly v2.1.

use crate::hy4::Config as TargetConfig;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{NOPE, ROPE};
use tessera_trace::DimName::*;
use tessera_trace::{Dim, DimName};

pub(super) const Q_LORA: DimName = DimName::named("QLora");
pub(super) const LATENT: DimName = DimName::named("Latent");
pub(super) const HC_FFN: DimName = DimName::named("HcFfn");
pub(super) const LC_FFN: DimName = DimName::named("LcFfn");
pub(super) const LC_RANK: DimName = DimName::named("LcRank");
pub(super) const LC_SLOTS: DimName = DimName::named("LcSlots");
pub(super) const CONF_IN: DimName = DimName::named("ConfIn");
pub(super) const BLOCK: DimName = DimName::named("Block");
pub(super) const CTX_KV: DimName = DimName::named("CtxKv");
pub(super) const KFLY_HID_FFN: DimName = DimName::named("KflyHidFfn");
pub(super) const KFLY_KV_FFN: DimName = DimName::named("KflyKvFfn");

/// Anchor and target hidden fusion mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DflyFusion {
    /// Adds `gate * fused` into slot 0 only (Hy4.0 DFly2).
    #[default]
    Slot0,
    /// Adds `gate`, `gate1`, and `gate2` into slots 0..2.
    Fuse012,
}

/// Per-slot autoregressive correction head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DflyCorrection {
    /// No per-slot correction before `head`.
    None,
    /// Hy4.0 DFly2 SwiGLU hidden correction applied before `head`.
    Hidden { intermediate: u64 },
    /// Hy4.1 DFly v2.1 low-rank SwiGLU logit correction added onto `base_logits`.
    Logit {
        intermediate: u64,
        rank: u64,
        num_slots: Option<u64>,
    },
}

/// Per-slot acceptance probability predictor (`confidence_head.proj`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DflyConfidence {
    /// Concatenates scaled low-rank logit-correction features (`lc_low`) onto `h_s`.
    pub with_lc: bool,
}

/// Built-in Hy4-flash DFly2 / DFly v2.1 drafter geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct DflyConfig {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub heads: u64,
    pub q_lora: u64,
    pub kv_lora: u64,
    pub nope: u64,
    pub rope: u64,
    pub v_head: u64,
    pub intermediate: u64,
    pub fusion: DflyFusion,
    pub correction: DflyCorrection,
    /// Samples draft 0 from slot 0 (`block_width == draft_k`).
    pub sample_from_anchor: bool,
    /// Optional per-slot acceptance confidence head.
    pub confidence: Option<DflyConfidence>,
    /// Uses the drafter's own `lm_head` instead of target's.
    pub has_own_lm_head: bool,
    pub rope_theta: f32,
    pub eps: f32,
    pub mask_token: u32,
    pub target_kv_layers: Vec<u64>,
    pub draft_k: u64,
    pub slots: u64,
    pub max_context: u64,
    /// DFly2 KV ring window (`0` = causal).
    pub window: u64,
    /// Whether DFly attention layers include `post_proj_norm`.
    pub post_proj_norm: bool,
    /// Optional KFly nonlinear hidden adapter width (`0` = disabled).
    pub kfly_hid_ffn: u64,
    /// Optional KFly nonlinear KV adapter width (`0` = disabled).
    pub kfly_kv_ffn: u64,
}

impl DflyConfig {
    /// Parses DFly2 / DFly v2.1 fields from a Hy4 `config.json`.
    pub fn read(k: &mut Keys, target: &TargetConfig, draft_k: u64) -> Option<Self> {
        let top = At::top();
        let (layers, target_kv_layers) = Self::layers(k)?;
        let draft_k = draft_k.max(1);
        let mask_token: u32 = k.read_or(&top, "dfly_mask_token_id", 120_009u64) as u32;
        let local: Option<u64> = k.read_or(&top, "dfly_context_local_window", None);
        let window = local
            .filter(|&w| w > 0)
            .unwrap_or_else(|| k.read_or(&top, "dfly_target_index_topk", 2048));
        if k.read_or::<Option<bool>>(&top, "dfly_attn_causal", None) == Some(false) {
            k.misfit("dfly_attn_causal", "DFly requires causal attention");
        }
        let use_fuse012: Option<bool> = k.read_or(&top, "dfly_use_mtp_fuse012", None);
        let fusion_str: Option<String> = k.read_or(&top, "dfly_mtp_fusion", None);
        let fusion = match fusion_str.as_deref() {
            Some("slot0") => DflyFusion::Slot0,
            Some("fuse012") => DflyFusion::Fuse012,
            Some(other) => {
                k.misfit(
                    "dfly_mtp_fusion",
                    format!("expected \"slot0\" or \"fuse012\", got {other:?}"),
                );
                DflyFusion::Slot0
            }
            None if use_fuse012 == Some(true) => DflyFusion::Fuse012,
            None => DflyFusion::Slot0,
        };
        let enable_lc = k
            .read_or::<Option<bool>>(&top, "dfly_enable_logit_correction", None)
            .unwrap_or(false);
        let enable_hc = k
            .read_or::<Option<bool>>(&top, "dfly_enable_hidden_correction", None)
            .unwrap_or(!enable_lc);
        if enable_hc && enable_lc {
            k.misfit(
                "dfly_enable_logit_correction",
                "cannot enable both hidden and logit correction",
            );
        }
        let hc_inter = k
            .read_or::<Option<u64>>(&top, "dfly_hidden_correction_intermediate_size", None)
            .or_else(|| k.read_or::<Option<u64>>(&top, "dfly_hc_intermediate_size", None))
            .unwrap_or(target.stack.hidden);
        let lc_rank: Option<u64> = k.read_or(&top, "dfly_logit_correction_rank", None);
        let lc_inter = k
            .read_or::<Option<u64>>(&top, "dfly_logit_correction_intermediate_size", None)
            .unwrap_or(target.stack.hidden);
        let lc_slots: Option<u64> = k.read_or(&top, "dfly_logit_correction_num_slots", None);
        let correction = if enable_lc {
            let rank = lc_rank.unwrap_or(0);
            if rank == 0 {
                k.misfit("dfly_logit_correction_rank", "must be positive");
            }
            if let Some(ns) = lc_slots {
                if ns == 0 {
                    k.misfit("dfly_logit_correction_num_slots", "must be positive");
                } else if draft_k > ns {
                    k.misfit(
                        "dfly_logit_correction_num_slots",
                        format!("draft depth {draft_k} exceeds {ns}"),
                    );
                }
            }
            DflyCorrection::Logit {
                intermediate: lc_inter,
                rank: rank.max(1),
                num_slots: lc_slots,
            }
        } else if enable_hc {
            DflyCorrection::Hidden {
                intermediate: hc_inter,
            }
        } else {
            DflyCorrection::None
        };
        let enable_conf = k
            .read_or::<Option<bool>>(&top, "dfly_enable_confidence_head", None)
            .unwrap_or(false);
        let conf_with_lc = k
            .read_or::<Option<bool>>(&top, "dfly_confidence_head_with_lc", None)
            .unwrap_or(false);
        if enable_conf && conf_with_lc && !enable_lc {
            k.misfit(
                "dfly_confidence_head_with_lc",
                "requires dfly_enable_logit_correction=true",
            );
        }
        let confidence = enable_conf.then_some(DflyConfidence {
            with_lc: conf_with_lc,
        });
        let intermediate = k
            .read_or::<Option<u64>>(&top, "dfly_intermediate_size", None)
            .unwrap_or(3 * target.stack.hidden);
        let eps = k
            .read_or::<Option<f32>>(&top, "dfly_rms_norm_eps", None)
            .unwrap_or(target.eps);
        let post_proj_norm = k
            .read_or::<Option<bool>>(&top, "dfly_attn_post_proj_norm", None)
            .unwrap_or(target.post_proj_norm);
        let sample_from_anchor = k
            .read_or::<Option<bool>>(&top, "dfly_sample_from_anchor", None)
            .unwrap_or(false);
        let has_own_lm_head = k
            .read_or::<Option<bool>>(&top, "dfly_has_own_lm_head", None)
            .unwrap_or(false);
        Some(Self {
            layers,
            vocab: target.stack.vocab,
            hidden: target.stack.hidden,
            heads: target.stack.heads,
            q_lora: target.q_latent,
            kv_lora: target.latent,
            nope: target.nope,
            rope: target.rope,
            v_head: target.stack.head_dim,
            intermediate,
            fusion,
            correction,
            sample_from_anchor,
            confidence,
            has_own_lm_head,
            rope_theta: target.rope_theta_dsa,
            eps,
            mask_token,
            target_kv_layers,
            draft_k,
            slots: target.stack.max_seqs,
            max_context: target.stack.max_context,
            window,
            post_proj_norm,
            kfly_hid_ffn: 0,
            kfly_kv_ffn: 0,
        })
    }

    /// The drafter layer count and target KV layers, if any.
    pub fn layers(k: &mut Keys) -> Option<(u64, Vec<u64>)> {
        let top = At::top();
        let layers: u64 = k.read_or(&top, "dfly_num_hidden_layers", 0);
        let target_kv_layers: Vec<u64> =
            k.read_or(&top, "dfly_target_kv_layers", vec![25u64, 29, 33, 37, 41]);
        (layers > 0 && target_kv_layers.len() == layers as usize)
            .then_some((layers, target_kv_layers))
    }

    /// Small Hy4.0 DFly2 config for parity and TP tests.
    pub fn small() -> Self {
        Self {
            layers: 2,
            vocab: 64,
            hidden: 32,
            heads: 4,
            q_lora: 16,
            kv_lora: 16,
            nope: 8,
            rope: 8,
            v_head: 8,
            intermediate: 48,
            fusion: DflyFusion::Slot0,
            correction: DflyCorrection::Hidden { intermediate: 32 },
            sample_from_anchor: false,
            confidence: None,
            has_own_lm_head: false,
            rope_theta: 1e7,
            eps: 1e-5,
            mask_token: 63,
            target_kv_layers: vec![0, 1],
            draft_k: 3,
            slots: 2,
            max_context: 32,
            window: 2048,
            post_proj_norm: true,
            kfly_hid_ffn: 0,
            kfly_kv_ffn: 0,
        }
    }

    /// Small Hy4.1 DFly v2.1 config for parity tests.
    pub fn small_v21() -> Self {
        Self {
            fusion: DflyFusion::Fuse012,
            correction: DflyCorrection::Logit {
                intermediate: 32,
                rank: 8,
                num_slots: Some(3),
            },
            sample_from_anchor: true,
            confidence: Some(DflyConfidence { with_lc: true }),
            ..Self::small()
        }
    }

    /// Query tokens per sequence (`draft_k` or `draft_k + 1`).
    pub fn block_width(&self) -> u64 {
        if self.sample_from_anchor {
            self.draft_k
        } else {
            self.draft_k + 1
        }
    }

    /// First block slot used for drafting (`0` or `1`).
    pub fn slot_offset(&self) -> u64 {
        u64::from(!self.sample_from_anchor)
    }

    /// Width of one layer's compressed MLA KV entry (`kv_lora + rope`).
    pub fn kv_dim(&self) -> u64 {
        self.kv_lora + self.rope
    }

    /// Target tap indices: KV layers then final hidden.
    pub fn target_taps(&self, t: u64) -> Vec<u64> {
        self.target_kv_layers
            .iter()
            .map(|&l| t + 2 + l)
            .chain([t + 1])
            .collect()
    }

    fn conf_input_width(&self) -> Option<u64> {
        let cf = self.confidence?;
        let extra = match (cf.with_lc, self.correction) {
            (true, DflyCorrection::Logit { rank, .. }) => rank,
            _ => 0,
        };
        Some(self.hidden + extra)
    }

    pub(super) fn dims(&self) -> Vec<Dim> {
        let mut dims: Vec<Dim> = [
            (Vocab, self.vocab),
            (Hidden, self.hidden),
            (Heads, self.heads),
            (HeadDim, self.v_head),
            (Q_LORA, self.q_lora),
            (LATENT, self.kv_lora),
            (NOPE, self.nope),
            (ROPE, self.rope),
            (Ffn, self.intermediate),
            (Layers, self.layers),
            (BLOCK, self.block_width()),
            (CTX_KV, self.layers * self.kv_dim()),
            (Seqs, self.slots),
        ]
        .map(|(n, v)| Dim::fixed(n, v))
        .into();
        match self.correction {
            DflyCorrection::None => {}
            DflyCorrection::Hidden { intermediate } => {
                dims.push(Dim::fixed(HC_FFN, intermediate));
            }
            DflyCorrection::Logit {
                intermediate,
                rank,
                num_slots,
            } => {
                dims.push(Dim::fixed(LC_FFN, intermediate));
                dims.push(Dim::fixed(LC_RANK, rank));
                if let Some(ns) = num_slots {
                    dims.push(Dim::fixed(LC_SLOTS, ns));
                }
            }
        }
        if let Some(conf_in) = self.conf_input_width() {
            dims.push(Dim::fixed(CONF_IN, conf_in));
        }
        dims.extend([
            Dim::bounded(Context, self.max_context),
            Dim::bounded(Rows, self.max_context),
            Dim::bounded(Picks, self.slots.max(1)),
        ]);
        if self.kfly_hid_ffn > 0 {
            dims.push(Dim::fixed(KFLY_HID_FFN, self.kfly_hid_ffn));
        }
        if self.kfly_kv_ffn > 0 {
            dims.push(Dim::fixed(KFLY_KV_FFN, self.kfly_kv_ffn));
        }
        dims
    }
}
