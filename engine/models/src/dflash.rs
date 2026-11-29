//! DFlash block-diffusion drafter conditioned on tapped target states.

use crate::decoder::{HeadNorm, Layer, Mlp, Swiglu, rope_theta};
pub use crate::dflash_shard::shard;
use crate::keys::{At, Keys, Offered};
use crate::shared::{Dense, PreRotated, Rotated, Stack, join, join_rows, with_head};
use serde_json::json;
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, Embed, EntryKind, Graph, Kept, Linear, Mask, Model, Norm,
    Pairs, PathSeg, Port, Role, Tensor, TensorType, Vector, Weights,
};

/// Dynamic grouped causal convolution dimensions for DFlash2 layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvConfig {
    pub taps: u64,
    pub group_size: u64,
}

/// Bilinear candidate path selector dimensions for DFlash2 outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectorConfig {
    pub rank: u64,
    pub top_k: u64,
    /// Optional SVD rank for compressed INT4 codebooks.
    pub svd_rank: Option<u64>,
}

/// Tiered Act-PCA vocab shortlist head dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieredHeadConfig {
    pub hi_dim: u64,
    pub lo_dim: u64,
}

/// Adjacent causal injection bridge dimensions for DSpine drafters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeConfig {
    pub code_size: u64,
    pub rank: u64,
    pub top_k: u64,
    pub eps: f32,
}

const DF: &str = "dflash_config";
const BRIDGE: &str = "dflash_config.selected_prefix_code_bridge";

impl ConvConfig {
    fn read(k: &mut Keys, hidden: u64) -> Option<Self> {
        let [taps, group_size] = k.group(DF, ["conv_kernel_size", "conv_group_size"])?;
        if taps == 0 || group_size == 0 || !hidden.is_multiple_of(group_size) {
            k.misfit("conv_group_size", "conv_group_size must divide hidden_size");
        }
        Some(Self { taps, group_size })
    }
}

impl SelectorConfig {
    fn read(k: &mut Keys) -> Option<Self> {
        let svd_rank = k.or(&["dflash_config.selector_svd_rank"], None);
        let [rank, top_k] = k.group(DF, ["selector_rank", "selector_top_k"])?;
        if rank == 0 || top_k == 0 {
            k.misfit("selector_top_k", "selector rank and top_k must be positive");
        }
        Some(Self {
            rank,
            top_k,
            svd_rank,
        })
    }
}

impl TieredHeadConfig {
    fn read(k: &mut Keys) -> Option<Self> {
        let [hi_dim, lo_dim] = k.group("dflash_config.tiered_head", ["hi_dim", "lo_dim"])?;
        (hi_dim > 0 && lo_dim > 0).then_some(Self { hi_dim, lo_dim })
    }
}

impl BridgeConfig {
    fn read(k: &mut Keys, eps: f32) -> Option<Self> {
        let [code_size, rank] = (k.group(BRIDGE, ["code_size", "rank"]))
            .or_else(|| k.group("dspine_config", ["transfer_rank", "message_size"]))?;
        let top_k = k.or(
            &[
                "dflash_config.selected_prefix_last_write_refine.head_topk",
                "dspine_config.top_k",
            ],
            16u64,
        );
        let eps = k.or(&[format!("{BRIDGE}.eps")], eps);
        if code_size == 0 || rank == 0 || top_k == 0 {
            k.misfit(BRIDGE, "bridge sizes must be positive");
        }
        Some(Self {
            code_size,
            rank,
            top_k,
            eps,
        })
    }
}

/// Target model dimensions a drafter inherits when omitted.
#[derive(Clone, Copy, Debug)]
pub struct TargetSpec {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub tied: bool,
}

/// On-load quantization mode for BF16 drafter linears.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftQuant {
    /// Keep all BF16 weights in BF16.
    Bf16,
    /// Quantize layers and head, keep fc and selector BF16.
    #[default]
    MxFp8,
    /// Quantize all eligible 2D BF16 linears.
    MxFp8All,
}

/// DFlash drafter sizes and conditioning settings.
#[derive(Clone, Debug)]
pub struct Config {
    pub stack: Stack,
    pub kv_heads: u64,
    pub rope_theta: f32,
    pub eps: f32,
    /// The embedding table is also the output head.
    pub tied: bool,
    /// Anchor plus drafted tokens per parallel block.
    pub block_size: u64,
    pub mask_token: u32,
    pub target_hidden: u64,
    /// 0-based target layer indices whose states condition drafting.
    pub target_layers: Vec<u64>,
    /// Sliding attention window, when enabled by the checkpoint.
    pub sliding_window: Option<u64>,
    /// Whether draft queries attend causally within the block.
    pub causal: bool,
    /// Optional per-layer grouped dynamic causal convolutions (DFlash2).
    pub conv: Option<ConvConfig>,
    /// Optional candidate path selector over top-k logits (DFlash2).
    pub selector: Option<SelectorConfig>,
    /// Optional adjacent causal injection bridge (DSpine).
    pub bridge: Option<BridgeConfig>,
    /// Optional tiered Act-PCA vocab head (4b+2b).
    pub tiered_head: Option<TieredHeadConfig>,
    /// True when target emits pre-rotated `x_had` taps.
    pub shared_tap_gauge: bool,
    pub output_multiplier: f32,
    pub logit_softcap: Option<f32>,
    /// On-load quantization mode for eligible BF16 linear weights.
    pub quant: DraftQuant,
}

/// Evenly spaced 0-based target layer indices for `draft_layers`.
pub fn default_layers(target_layers: u64, draft_layers: u64) -> Vec<u64> {
    if draft_layers == 0 || target_layers == 0 {
        return Vec::new();
    }
    if draft_layers == 1 {
        return vec![target_layers / 2];
    }
    let start = 1u64.min(target_layers - 1);
    let end = target_layers.saturating_sub(3).max(start);
    let span = (end - start) as f64;
    let denom = (draft_layers - 1) as f64;
    let mut out = Vec::with_capacity(draft_layers as usize);
    for i in 0..draft_layers {
        let pos = start + ((i as f64 * span) / denom).round() as u64;
        out.push(pos);
    }
    out
}

impl Config {
    /// Reads a DFlash `config.json` against its `target`.
    pub fn read(k: &mut Keys, target: &TargetSpec, max_seqs: u64, max_context: u64) -> Self {
        let top = At::top();
        k.fix(&top, HIDDEN_ACT.name, json!("silu"));
        k.fix(&top, ATTENTION_BIAS.name, json!(false));
        k.fix(&top, MLP_BIAS.name, json!(false));
        let vocab = k.read_or(&top, VOCAB, target.vocab);
        let hidden = k.read_or(&top, HIDDEN, target.hidden);
        let layers = k.read(&top, LAYERS);
        let heads = k.read(&top, HEADS);
        let head_dim = k.read_or(&top, HEAD_DIM, hidden.checked_div(heads).unwrap_or(0));
        let ffn = k.read(&top, FFN);
        let kv_heads = k.read(&top, KV_HEADS);
        let rope_theta = rope_theta(k);
        let eps = k.read(&top, EPS);
        let tied = k.read_or(&top, TIED, target.tied);
        let block_size = k.or(&["block_size", "dflash_config.block_size"], 16u64);
        if block_size < 2 {
            k.misfit("block_size", "block_size must be at least 2");
        }
        let mask_token: u32 = k.need(&["dflash_config.mask_token_id", "mask_token_id"]);
        let total_target = k.or(&["num_target_layers"], target.layers);
        let explicit: Option<Vec<u64>> = k.or(
            &["dflash_config.target_layer_ids", "target_layer_ids"],
            None,
        );
        let target_layers = explicit.unwrap_or_else(|| default_layers(total_target, layers));
        if target_layers.is_empty() {
            k.misfit("target_layer_ids", "need at least one target layer");
        }
        if target_layers.iter().any(|&l| l >= target.layers) {
            k.misfit(
                "target_layer_ids",
                format!("layer id past target's {} layers", target.layers),
            );
        }
        let use_window = k.read_or(&top, USE_SLIDING_WINDOW, false);
        let sliding_window: Option<u64> = if use_window {
            k.or(&top.paths(SLIDING_WINDOW.name), None)
                .filter(|&w| w > 1)
        } else {
            None
        };
        let explicit_causal = k
            .or::<Option<bool>>(&["dflash_config.causal"], None)
            .or_else(|| k.or::<Option<bool>>(&["dflash_config.draft_block_causal"], None))
            .or_else(|| k.or::<Option<bool>>(&["is_causal"], None));
        let conv = ConvConfig::read(k, hidden);
        let selector = SelectorConfig::read(k);
        let tiered_head = TieredHeadConfig::read(k);
        let shared_tap_gauge: bool = k.or(&["dflash_config.shared_tap_gauge"], false);
        let bridge = BridgeConfig::read(k, eps);
        let causal = explicit_causal.unwrap_or(bridge.is_some());
        let output_multiplier = k.or(&["dflash_config.output_multiplier"], 1.0f32);
        let logit_softcap = k
            .or::<Option<f32>>(&["dflash_config.final_logit_softcapping"], None)
            .filter(|&v| v > 0.0);
        let quant = match k
            .or::<Option<String>>(&["dflash_config.quant"], None)
            .as_deref()
        {
            None | Some("mxfp8") => DraftQuant::MxFp8,
            Some("bf16") => DraftQuant::Bf16,
            Some("mxfp8_all") => DraftQuant::MxFp8All,
            Some(other) => {
                k.misfit("quant", format!("unknown draft quant `{other}`"));
                DraftQuant::MxFp8
            }
        };
        let sizes = [vocab, hidden, layers, heads, head_dim, ffn];
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            kv_heads,
            rope_theta,
            eps,
            tied,
            block_size,
            mask_token,
            target_hidden: target.hidden,
            target_layers,
            sliding_window,
            causal,
            conv,
            selector,
            bridge,
            tiered_head,
            shared_tap_gauge,
            output_multiplier,
            logit_softcap,
            quant,
        }
    }

    /// A small layout for tests against `target`.
    pub fn toy(
        target: &TargetSpec,
        block_size: u64,
        mask_token: u32,
        max_seqs: u64,
        max_context: u64,
    ) -> Self {
        let target_layers: Vec<u64> = (0..target.layers).collect();
        let root = json!({
            (LAYERS.name): 1,
            (HEADS.name): 4,
            (HEAD_DIM.name): 8,
            (FFN.name): 32,
            (KV_HEADS.name): 2,
            (ROPE_THETA.name): 1e4,
            (EPS.name): 1e-6,
            "block_size": block_size,
            "mask_token_id": mask_token,
            "target_layer_ids": target_layers,
        });
        let offers = [Offered::value("toy", root)];
        let mut k = Keys::new(&offers);
        let c = Self::read(&mut k, target, max_seqs, max_context);
        k.finish().expect("toy dflash config");
        c
    }

    /// 1-based layer positions for `Stack::taps` (offset +1000 for gauge taps).
    pub fn tap_layers(&self) -> Vec<u64> {
        let base = if self.shared_tap_gauge { 1001 } else { 1 };
        self.target_layers.iter().map(|&l| l + base).collect()
    }

    /// Concatenated target tap width fed to `fc`.
    pub fn tap_width(&self) -> u64 {
        self.target_hidden * self.target_layers.len() as u64
    }

    pub fn dims(&self) -> Vec<Dim> {
        let mut dims = self
            .stack
            .dims(&[(KvHeads, self.kv_heads), (Embedding, self.tap_width())]);
        let rows = self
            .stack
            .max_context
            .max(self.stack.max_seqs * self.block_size);
        dims.extend([
            Dim::bounded(Rows, rows),
            Dim::bounded(Picks, self.stack.max_seqs),
        ]);
        dims
    }
}

/// Drafter weights. Untied output heads sit beside them.
#[derive(Weights)]
pub struct Drafter<N: HeadNorm, F: Dense = Linear, D: Dense = Linear> {
    #[shape(Vocab, Hidden)]
    pub embed: Embed,
    #[shape(Embedding, Hidden)]
    pub fc: F,
    #[shape(Hidden)]
    pub hidden_norm: Norm,
    #[shape(Layers)]
    pub layers: Vec<Layer<N, Swiglu<D>, D>>,
    #[shape(Hidden)]
    pub norm: Norm,
}

/// One draft layer's kept keys and values.
type Cache = [Kept; 2];

/// Input ports for one DFlash draft launch.
struct Ports {
    block_tokens: Tensor,
    block_pos: Tensor,
    block_slots: Tensor,
    attend_pos: Tensor,
    ctx_taps: Tensor,
    kv_pos: Tensor,
    kv_slots: Tensor,
}

fn entry_ports(m: &Model, block: u64) -> Ports {
    let port = |role, shape: Vec<DimExpr>, dtype| Port {
        role,
        ty: TensorType::new(shape, dtype),
    };
    let blk: DimExpr = Picks * block;
    let kv: DimExpr = Rows + Picks * block;
    let [bt, bp, bs, ap, ct, kp, ks] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, vec![blk.clone()], DType::U32),
            port(Role::Positions, vec![blk.clone()], DType::U32),
            port(Role::Slots, vec![blk.clone()], DType::U32),
            port(Role::Positions, vec![blk], DType::U32),
            port(Role::Taps, vec![Rows.into(), Embedding.into()], DType::F32),
            port(Role::Positions, vec![kv.clone()], DType::U32),
            port(Role::Slots, vec![kv], DType::U32),
        ],
    );
    Ports {
        block_tokens: bt,
        block_pos: bp,
        block_slots: bs,
        attend_pos: ap,
        ctx_taps: ct,
        kv_pos: kp,
        kv_slots: ks,
    }
}

/// Non-causal block attention over cached context and noise KV.
fn attention<N: HeadNorm, D: Dense>(
    m: &Model,
    c: &Config,
    l: &Layer<N, Swiglu<D>, D>,
    ctx: &Tensor,
    h: &Tensor,
    p: &Ports,
    [keys, values]: &Cache,
) -> Tensor {
    let blk: DimExpr = Picks * c.block_size;
    let kv_rows: DimExpr = Rows + Picks * c.block_size;
    let kv_in = join_rows(ctx, h);
    let q =
        l.q.apply(h)
            .reshape(vec![blk.clone(), Heads.into(), HeadDim.into()]);
    let q = l
        .q_norm
        .apply(q, c.eps)
        .rope(&p.block_pos, c.rope_theta, Pairs::Halves);
    let k =
        l.k.apply(&kv_in)
            .reshape(vec![kv_rows.clone(), KvHeads.into(), HeadDim.into()]);
    let k = l
        .k_norm
        .apply(k, c.eps)
        .rope(&p.kv_pos, c.rope_theta, Pairs::Halves);
    let v =
        l.v.apply(&kv_in)
            .reshape(vec![kv_rows, KvHeads.into(), HeadDim.into()]);
    let by = [&p.kv_slots, &p.kv_pos];
    let (k, v) = (k.append(keys, by), v.append(values, by));
    let scale = 1.0 / (c.stack.head_dim as f32).sqrt();
    let mask = match c.sliding_window {
        Some(w) => Mask::Back(w - 1),
        None => Mask::Causal,
    };
    let attn = m.attend_rows(
        mask,
        scale,
        [&q, &k, &v],
        [&p.block_slots, &p.attend_pos],
        None,
    );
    l.o.apply(&attn.reshape(vec![blk, Heads * HeadDim]))
}

/// Weights for one DFlash2 grouped dynamic causal convolution.
struct ConvWeights {
    base: Tensor,
    proj: Linear,
}

impl ConvWeights {
    fn declare(m: &Model, layer: u64, kind: &str, hidden: u64, conv: ConvConfig) -> Self {
        let groups = hidden / conv.group_size;
        let path = |leaf: &str| {
            vec![
                PathSeg::Field("layers".into()),
                PathSeg::Index(layer as u32),
                PathSeg::Field(kind.into()),
                PathSeg::Field(leaf.into()),
            ]
        };
        let base = m.weight(
            &path("base_kernel"),
            TensorType::new(
                vec![2u64.into(), conv.taps.into(), Hidden.into()],
                DType::F32,
            ),
        );
        let proj = Linear::of(m.weight(
            &path("kernel_projection"),
            TensorType::new(
                vec![(2 * conv.taps * groups).into(), Hidden.into()],
                DType::F32,
            ),
        ));
        Self { base, proj }
    }

    fn convolve(
        &self,
        x: &Tensor,
        delta: &Tensor,
        side: u64,
        block: u64,
        hidden: u64,
        conv: ConvConfig,
    ) -> Tensor {
        let groups = hidden / conv.group_size;
        let gs = conv.group_size;
        let x3 = x.reshape(vec![Picks.into(), block.into(), Hidden.into()]);
        let g4 = vec![Picks.into(), block.into(), groups.into(), gs.into()];
        let x_g = x.reshape(g4.clone());
        let base = self.base.scale(1.0);
        let mut out: Option<Tensor> = None;
        for tap in 0..conv.taps {
            let b = base
                .slice(0, side, 1u64)
                .slice(1, tap, 1u64)
                .reshape(vec![1u64.into(), 1u64.into(), groups.into(), gs.into()])
                .expand(0, Picks)
                .expand(1, block);
            let d = delta
                .slice(1, tap, 1u64)
                .reshape(vec![Picks.into(), block.into(), groups.into(), 1u64.into()])
                .expand(3, gs);
            let shifted = if tap == 0 {
                x_g.clone()
            } else if tap < block {
                let zeros = x3.slice(1, 0u64, tap).scale(0.0);
                let prev = x3.slice(1, 0u64, block - tap);
                join(&zeros, &prev).reshape(g4.clone())
            } else {
                x_g.scale(0.0)
            };
            let term = b.add(&d).mul(&shifted);
            out = Some(match out {
                Some(acc) => acc.add(&term),
                None => term,
            });
        }
        out.expect("conv taps >= 1")
            .reshape(vec![Picks * block, Hidden.into()])
    }

    fn prepare(&self, x: &Tensor, block: u64, hidden: u64, conv: ConvConfig) -> (Tensor, Tensor) {
        let groups = hidden / conv.group_size;
        let blk: DimExpr = Picks * block;
        let coeff = x.matmul(&self.proj).reshape(vec![
            blk.clone(),
            2u64.into(),
            conv.taps.into(),
            groups.into(),
        ]);
        let d0 =
            coeff
                .slice(1, 0u64, 1u64)
                .reshape(vec![blk.clone(), conv.taps.into(), groups.into()]);
        let d1 = coeff
            .slice(1, 1u64, 1u64)
            .reshape(vec![blk, conv.taps.into(), groups.into()]);
        (self.convolve(x, &d0, 0, block, hidden, conv), d1)
    }

    fn finish(
        &self,
        x: &Tensor,
        delta: &Tensor,
        block: u64,
        hidden: u64,
        conv: ConvConfig,
    ) -> Tensor {
        self.convolve(x, delta, 1, block, hidden, conv)
    }
}

/// Tiered Act-PCA + H128 vocab shortlist head (`4b@hi + 2b@lo`).
struct TieredHeadWeights {
    proj: Linear,
    hi: Linear,
    lo: Linear,
}

impl TieredHeadWeights {
    fn declare(m: &Model, cfg: TieredHeadConfig) -> Self {
        let wt = |leaf: &str, shape: Vec<DimExpr>| {
            let p = [
                PathSeg::Field("tiered_head".into()),
                PathSeg::Field(leaf.into()),
            ];
            Linear::of(m.weight(&p, TensorType::new(shape, DType::F32)))
        };
        Self {
            proj: wt(
                "proj",
                vec![(cfg.hi_dim + cfg.lo_dim).into(), Hidden.into()],
            ),
            hi: wt("hi", vec![Vocab.into(), cfg.hi_dim.into()]),
            lo: wt("lo", vec![Vocab.into(), cfg.lo_dim.into()]),
        }
    }

    fn apply(&self, draft: &Tensor, cfg: TieredHeadConfig) -> Tensor {
        let x_rot = draft.matmul(&self.proj);
        let hi = x_rot.slice(1, 0u64, cfg.hi_dim).matmul(&self.hi);
        let lo = x_rot.slice(1, cfg.hi_dim, cfg.lo_dim).matmul(&self.lo);
        hi.add(&lo)
    }
}

/// Codebook table storage: dense BF16 or SVD-factored INT4.
enum SelectorCodebooks {
    Dense {
        pred: Tensor,
        succ: Tensor,
    },
    Svd {
        pred_u: Tensor,
        pred_v: Linear,
        succ_u: Tensor,
        succ_v: Linear,
        svd_rank: u64,
    },
}

/// Weights for the DFlash2 bilinear candidate path selector.
struct SelectorWeights {
    proj: Linear,
    books: SelectorCodebooks,
}

/// Gathers predecessor token rows `[anchor, prev_0..prev_{n-2}]` per slot.
fn gather_pred(
    tbl: &Tensor,
    block_tokens: &Tensor,
    cands_flat: &Tensor,
    (block, n, k, w): (u64, u64, u64, u64),
) -> Tensor {
    let anchor = tbl
        .gather(block_tokens)
        .reshape(vec![Picks.into(), block.into(), w.into()])
        .slice(1, 0u64, 1u64)
        .expand(1, k)
        .reshape(vec![Picks.into(), 1u64.into(), (k * w).into()]);
    let joined = if n > 1 {
        let prev = tbl
            .gather(cands_flat)
            .reshape(vec![Picks.into(), n.into(), (k * w).into()])
            .slice(1, 0u64, n - 1);
        join(&anchor, &prev)
    } else {
        anchor
    };
    joined.reshape(vec![Picks * n, k.into(), w.into()])
}

impl SelectorWeights {
    fn declare(m: &Model, sel: SelectorConfig) -> Self {
        let wt = |leaf: &str, shape: Vec<DimExpr>| {
            let p = [
                PathSeg::Field("candidate_selector".into()),
                PathSeg::Field(leaf.into()),
            ];
            m.weight(&p, TensorType::new(shape, DType::F32))
        };
        let proj = Linear::of(wt(
            "hidden_projection",
            vec![sel.rank.into(), Hidden.into()],
        ));
        let books = match sel.svd_rank {
            Some(r_svd) => SelectorCodebooks::Svd {
                pred_u: wt("pred_u", vec![Vocab.into(), r_svd.into()]),
                pred_v: Linear::of(wt("pred_v", vec![sel.rank.into(), r_svd.into()])),
                succ_u: wt("succ_u", vec![Vocab.into(), r_svd.into()]),
                succ_v: Linear::of(wt("succ_v", vec![sel.rank.into(), r_svd.into()])),
                svd_rank: r_svd,
            },
            None => SelectorCodebooks::Dense {
                pred: wt("predecessor_codebook", vec![Vocab.into(), sel.rank.into()]),
                succ: wt("successor_codebook", vec![Vocab.into(), sel.rank.into()]),
            },
        };
        Self { proj, books }
    }

    fn lattice(
        &self,
        c: &Config,
        sel: SelectorConfig,
        draft: &Tensor,
        logits: &Tensor,
        block_tokens: &Tensor,
    ) -> (Tensor, Tensor) {
        let (n, k, r) = (c.block_size - 1, sel.top_k, sel.rank);
        let pn: DimExpr = Picks * n;
        let cands = logits.top_k(k);
        let mut unary = logits.take(&cands);
        if c.output_multiplier != 1.0 {
            unary = unary.scale(c.output_multiplier);
        }
        if let Some(cap) = c.logit_softcap {
            unary = unary.scale(1.0 / cap).act(Act::Tanh).scale(cap);
        }
        let proj = draft.matmul(&self.proj);
        let cands_flat = cands.reshape(vec![Picks * (n * k)]);
        let gather_side = |tbl: &Tensor, width: u64, with_anchor: bool| {
            if with_anchor {
                gather_pred(tbl, block_tokens, &cands_flat, (c.block_size, n, k, width))
            } else {
                tbl.gather(&cands_flat)
                    .reshape(vec![pn.clone(), k.into(), width.into()])
            }
        };
        let (pred, succ) = match &self.books {
            SelectorCodebooks::Dense { pred, succ } => {
                (gather_side(pred, r, true), gather_side(succ, r, false))
            }
            SelectorCodebooks::Svd {
                pred_u,
                pred_v,
                succ_u,
                succ_v,
                svd_rank,
            } => (
                gather_side(pred_u, *svd_rank, true).matmul(pred_v),
                gather_side(succ_u, *svd_rank, false).matmul(succ_v),
            ),
        };
        let lhs = pred.mul(
            &proj
                .reshape(vec![pn.clone(), 1u64.into(), r.into()])
                .expand(1, k),
        );
        let pair = lhs.matmul_rows(&succ);
        let scores = pair.add(&unary.reshape(vec![pn, 1u64.into(), k.into()]).expand(1, k));
        (cands_flat, scores)
    }
}

/// Weights for the DSpine adjacent causal injection bridge.
struct BridgeWeights {
    codebook: Tensor,
    gate: Linear,
    gate_bias: Vector,
    pred_gate: Linear,
    prev: Linear,
    reads: Vec<Linear>,
    writes: Vec<Linear>,
}

impl BridgeWeights {
    fn declare(m: &Model, layers: u64, cfg: BridgeConfig) -> Self {
        let bpath = |leaf: &str| vec![PathSeg::Field("bridge".into()), PathSeg::Field(leaf.into())];
        let lpath = |i: u64, leaf: &str| {
            vec![
                PathSeg::Field("layers".into()),
                PathSeg::Index(i as u32),
                PathSeg::Field(leaf.into()),
            ]
        };
        let codebook = m.weight(
            &bpath("codebook"),
            TensorType::new(vec![Vocab.into(), cfg.code_size.into()], DType::F32),
        );
        let rc = || TensorType::new(vec![cfg.rank.into(), cfg.code_size.into()], DType::F32);
        let gate = Linear::of(m.weight(&bpath("gate"), rc()));
        let gate_bias = Vector::of(m.weight(
            &bpath("gate_bias"),
            TensorType::new(vec![cfg.rank.into()], DType::F32),
        ));
        let pred_gate = Linear::of(m.weight(&bpath("pred_gate"), rc()));
        let prev = Linear::of(m.weight(&bpath("prev"), rc()));
        let mut reads = Vec::with_capacity(layers as usize);
        let mut writes = Vec::with_capacity(layers as usize);
        for i in 0..layers {
            reads.push(Linear::of(m.weight(
                &lpath(i, "bridge_read"),
                TensorType::new(vec![cfg.code_size.into(), Hidden.into()], DType::F32),
            )));
            writes.push(Linear::of(m.weight(
                &lpath(i, "bridge_write"),
                TensorType::new(vec![Hidden.into(), cfg.rank.into()], DType::F32),
            )));
        }
        Self {
            codebook,
            gate,
            gate_bias,
            pred_gate,
            prev,
            reads,
            writes,
        }
    }

    fn apply(
        &self,
        layer: usize,
        raw: &Tensor,
        block_tokens: &Tensor,
        c: &Config,
        cfg: BridgeConfig,
    ) -> (Tensor, Tensor, Tensor) {
        let (block, hidden, n) = (c.block_size, c.stack.hidden, c.block_size - 1);
        let (blk, pn): (DimExpr, DimExpr) = (Picks * block, Picks * n);
        let normed = raw.rms(cfg.eps);
        let rms = raw
            .mul(&normed)
            .mean(1)
            .reshape(vec![blk.clone(), 1u64.into()]);
        let code_eps = (cfg.eps * cfg.eps / cfg.code_size as f32).max(1e-24);
        let proj = normed.matmul(&self.reads[layer]).rms(code_eps);
        let anchor = self
            .codebook
            .gather(block_tokens)
            .reshape(vec![Picks.into(), block.into(), cfg.code_size.into()])
            .slice(1, 0u64, 1u64)
            .scale((cfg.code_size as f32).sqrt());
        let proj_tail = proj
            .reshape(vec![Picks.into(), block.into(), cfg.code_size.into()])
            .slice(1, 1u64, n);
        let codes = join(&anchor, &proj_tail).reshape(vec![blk.clone(), cfg.code_size.into()]);
        let q = codes.matmul(&self.gate);
        let s = codes.matmul(&self.pred_gate);
        let v = codes.matmul(&self.prev);
        let slice_b = |t: &Tensor, start: u64, w: u64| {
            t.reshape(vec![Picks.into(), block.into(), w.into()])
                .slice(1, start, n)
                .reshape(vec![pn.clone(), w.into()])
        };
        let gate = slice_b(&q, 1, cfg.rank)
            .add(&slice_b(&s, 0, cfg.rank))
            .add_vector(&self.gate_bias)
            .act(Act::Sigmoid);
        let delta = gate
            .mul(&slice_b(&v, 0, cfg.rank))
            .matmul(&self.writes[layer]);
        let rms_tail = slice_b(&rms, 1, 1).expand(1, hidden);
        let raw3 = raw.reshape(vec![Picks.into(), block.into(), hidden.into()]);
        let out_tail = raw3
            .slice(1, 1u64, n)
            .reshape(vec![pn, hidden.into()])
            .add(&rms_tail.mul(&delta))
            .reshape(vec![Picks.into(), n.into(), hidden.into()]);
        let out = join(&raw3.slice(1, 0u64, 1u64), &out_tail).reshape(vec![blk, hidden.into()]);
        (out, rms, q)
    }

    fn refine(
        &self,
        m: &Model,
        c: &Config,
        cfg: BridgeConfig,
        (norm, head): (&Norm, &Embed),
        (raw, rms, q): (&Tensor, &Tensor, &Tensor),
        (logits, block_tokens): (&Tensor, &Tensor),
    ) -> (Tensor, Tensor) {
        let (n, k, cs, r, h) = (
            c.block_size - 1,
            cfg.top_k,
            cfg.code_size,
            cfg.rank,
            c.stack.hidden,
        );
        let pn: DimExpr = Picks * n;
        let cands = logits.top_k(k);
        let cands_flat = cands.reshape(vec![Picks * (n * k)]);
        let e = gather_pred(
            &self.codebook,
            block_tokens,
            &cands_flat,
            (c.block_size, n, k, cs),
        )
        .scale((cs as f32).sqrt());
        let tail_k = |t: &Tensor, w: u64| {
            t.reshape(vec![Picks.into(), c.block_size.into(), w.into()])
                .slice(1, 1u64, n)
                .reshape(vec![pn.clone(), 1u64.into(), w.into()])
                .expand(1, k)
        };
        let gate = tail_k(q, r)
            .add(&e.matmul(&self.pred_gate))
            .add_vector(&self.gate_bias)
            .act(Act::Sigmoid);
        let val = e.matmul(&self.prev);
        let delta = gate
            .mul(&val)
            .matmul(self.writes.last().expect("at least one layer"));
        let rms_tail = tail_k(rms, 1).expand(2, h);
        let refined = tail_k(raw, h)
            .add(&rms_tail.mul(&delta))
            .rms_norm(norm, c.eps);
        let head_rows = m
            .embed(&cands_flat, head)
            .reshape(vec![pn, k.into(), h.into()]);
        let scores = refined.matmul_rows(&head_rows);
        (cands_flat, scores)
    }
}

/// Cached DFlash step graph over plain BF16/MXFP8 linears.
pub fn stepper<N: HeadNorm>(c: &Config) -> Graph {
    stepper_with::<N, Linear, Linear>(c)
}

/// Cached DFlash step graph over rotated trellis linears.
pub fn stepper_rotated<N: HeadNorm>(c: &Config) -> Graph {
    if c.shared_tap_gauge {
        stepper_with::<N, PreRotated, Rotated>(c)
    } else {
        stepper_with::<N, Rotated, Rotated>(c)
    }
}

/// Cached DFlash step graph over generic `Dense` storage.
fn stepper_with<N: HeadNorm, F: Dense, D: Dense>(c: &Config) -> Graph {
    assert!(c.block_size >= 2, "dflash block_size must be at least 2");
    assert!(
        !c.target_layers.is_empty(),
        "dflash requires at least one target layer"
    );
    let m = Model::new(c.dims());
    let (w, head) = if c.tiered_head.is_some() {
        (Drafter::<N, F, D>::declare(&m, &mut Vec::new(), &[]), None)
    } else {
        with_head::<Drafter<N, F, D>>(&m, c.tied)
    };
    let tiered = c.tiered_head.map(|th| TieredHeadWeights::declare(&m, th));
    let convs: Option<Vec<[ConvWeights; 2]>> = c.conv.map(|cv| {
        (0..c.stack.layers)
            .map(|i| {
                [
                    ConvWeights::declare(&m, i, "attention_conv", c.stack.hidden, cv),
                    ConvWeights::declare(&m, i, "mlp_conv", c.stack.hidden, cv),
                ]
            })
            .collect()
    });
    let selector = c.selector.map(|sel| SelectorWeights::declare(&m, sel));
    let bridge = c
        .bridge
        .map(|cfg| BridgeWeights::declare(&m, c.stack.layers, cfg));
    let p = entry_ports(&m, c.block_size);
    let ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let kept: Vec<Cache> = w
        .layers
        .iter()
        .map(|_| [m.kept(ty.clone()), m.kept(ty.clone())])
        .collect();
    let ctx = w.fc.apply(&p.ctx_taps).rms_norm(&w.hidden_norm, c.eps);
    let mut x = m.embed(&p.block_tokens, &w.embed);
    let mut stash: Option<(Tensor, Tensor, Tensor)> = None;
    for (i, l) in w.layers.iter().enumerate() {
        let [raw] = m.composite(Composite::Layer, || {
            let h = x.rms_norm(&l.ln1, c.eps);
            let attn = match (c.conv, &convs) {
                (Some(cv), Some(cs)) => {
                    let (hc, k_attn) = cs[i][0].prepare(&h, c.block_size, c.stack.hidden, cv);
                    let [a] = m.composite(Composite::Attention, || {
                        [attention(&m, c, l, &ctx, &hc, &p, &kept[i])]
                    });
                    cs[i][0].finish(&a, &k_attn, c.block_size, c.stack.hidden, cv)
                }
                _ => m.composite(Composite::Attention, || {
                    [attention(&m, c, l, &ctx, &h, &p, &kept[i])]
                })[0]
                    .clone(),
            };
            let x = x.add(&attn);
            let h = x.rms_norm(&l.ln2, c.eps);
            let mlp = match (c.conv, &convs) {
                (Some(cv), Some(cs)) => {
                    let (hc, k_mlp) = cs[i][1].prepare(&h, c.block_size, c.stack.hidden, cv);
                    let [y] = m.composite(Swiglu::<D>::KIND, || [l.mlp.apply(&m, &hc)]);
                    cs[i][1].finish(&y, &k_mlp, c.block_size, c.stack.hidden, cv)
                }
                _ => m.composite(Swiglu::<D>::KIND, || [l.mlp.apply(&m, &h)])[0].clone(),
            };
            [x.add(&mlp)]
        });
        if let (Some(b_cfg), Some(b)) = (c.bridge, &bridge) {
            let (out, rms, q) = b.apply(i, &raw, &p.block_tokens, c, b_cfg);
            x = out;
            stash = Some((raw, rms, q));
        } else {
            x = raw;
        }
    }
    let h = x.rms_norm(&w.norm, c.eps);
    let n = c.block_size - 1;
    let draft = h
        .reshape(vec![Picks.into(), c.block_size.into(), Hidden.into()])
        .slice(1, 1u64, n)
        .reshape(vec![Picks * n, Hidden.into()]);
    let logits = match (c.tiered_head, &tiered) {
        (Some(th_cfg), Some(th)) => th.apply(&draft, th_cfg),
        _ => {
            let head = head.as_ref().unwrap_or(&w.embed);
            draft.unembed(head)
        }
    };
    if let (Some(b_cfg), Some(b), Some((raw, rms, q))) = (c.bridge, &bridge, stash) {
        let head = head.as_ref().unwrap_or(&w.embed);
        let (cands, scores) = b.refine(
            &m,
            c,
            b_cfg,
            (&w.norm, head),
            (&raw, &rms, &q),
            (&logits, &p.block_tokens),
        );
        return m.finish([
            (Role::Candidates, &cands),
            (Role::Taps, &scores),
            (Role::Logits, &logits),
        ]);
    }
    if let (Some(sel_cfg), Some(sel)) = (c.selector, &selector) {
        let (cands, scores) = sel.lattice(c, sel_cfg, &draft, &logits, &p.block_tokens);
        return m.finish([
            (Role::Candidates, &cands),
            (Role::Taps, &scores),
            (Role::Logits, &logits),
        ]);
    }
    let ids = logits.top_k(1u64).reshape(vec![Picks * n]);
    m.finish([(Role::Tokens, &ids), (Role::Logits, &logits)])
}
