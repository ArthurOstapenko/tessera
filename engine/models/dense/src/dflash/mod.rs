//! DFlash block-diffusion drafter conditioned on tapped target states.

mod config;
#[cfg(test)]
mod config_test;
#[cfg(test)]
mod dflash_test;

pub use config::{
    BridgeConfig, Config, ConvConfig, DraftQuant, MarkovConfig, MixAsk, SelectorConfig, TargetSpec,
    TieredHeadConfig, default_layers,
};
use config::{KFLY_TAP_FFN, VALID_VOCAB};

use crate::decoder::{HeadNorm, Layer, Mlp};
use tessera_models_core::shared::Swiglu;
use tessera_models_core::shared::{
    Dense, PreRotated, Rotated, each_part, join, join_rows, part, port, with_head,
};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear, Mask, Model,
    Norm, Pairs, PathSeg, Role, Tensor, TensorType, Vector, Weights,
};

struct KflyTapLayer {
    norm: Norm,
    ffn: Swiglu,
}

impl KflyTapLayer {
    fn declare(m: &Model, p: &mut Vec<PathSeg>) -> Self {
        let hid: DimExpr = Hidden.into();
        let ffn_d: DimExpr = KFLY_TAP_FFN.into();
        let norm = part(m, p, "norm", std::slice::from_ref(&hid));
        let ffn = <Swiglu as Weights>::declare(m, p, &[hid, ffn_d]);
        Self { norm, ffn }
    }
}

struct KflyTapAdapter {
    taps: Vec<KflyTapLayer>,
}

impl KflyTapAdapter {
    fn declare(m: &Model, n_taps: usize) -> Self {
        let mut p = vec![PathSeg::Field("kfly_ad".into())];
        let taps = each_part(&mut p, "tap", n_taps, |p| KflyTapLayer::declare(m, p));
        Self { taps }
    }

    fn apply(&self, ctx_taps: &Tensor, c: &Config) -> Tensor {
        let th = c.target_hidden;
        let mut parts = Vec::with_capacity(self.taps.len());
        for (ti, lay) in self.taps.iter().enumerate() {
            let x = ctx_taps.slice(1, ti as u64 * th, th);
            let xn = x.clone().rms_norm(&lay.norm, c.eps);
            let up_in = if c.kfly_ad_norm_up { &xn } else { &x };
            let g = xn
                .matmul(&lay.ffn.gate)
                .act(Act::Silu)
                .mul(&up_in.matmul(&lay.ffn.up));
            parts.push(g.matmul(&lay.ffn.down));
        }
        parts
            .into_iter()
            .reduce(|a, b| a.concat(&b))
            .expect("at least one tap")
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

/// Drafter weights without `embed`, for host `Role::Ple` lookup.
#[derive(Weights)]
struct DrafterBody<N: HeadNorm, F: Dense = Linear, D: Dense = Linear> {
    #[shape(Embedding, Hidden)]
    fc: F,
    #[shape(Hidden)]
    hidden_norm: Norm,
    #[shape(Layers)]
    layers: Vec<Layer<N, Swiglu<D>, D>>,
    #[shape(Hidden)]
    norm: Norm,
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
    ple: Option<Tensor>,
}

fn entry_ports(m: &Model, block: u64, host_embed: bool) -> Ports {
    let blk: DimExpr = Picks * block;
    let kv: DimExpr = Rows + Picks * block;
    let mut ports = vec![
        port(Role::Tokens, vec![blk.clone()], DType::U32),
        port(Role::Positions, vec![blk.clone()], DType::U32),
        port(Role::Slots, vec![blk.clone()], DType::U32),
        port(Role::Positions, vec![blk.clone()], DType::U32),
        port(Role::Taps, vec![Rows.into(), Embedding.into()], DType::F32),
        port(Role::Positions, vec![kv.clone()], DType::U32),
        port(Role::Slots, vec![kv], DType::U32),
    ];
    if host_embed {
        ports.push(port(Role::Ple, vec![blk, Hidden.into()], DType::F32));
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let mut next = || ins.next().unwrap();
    Ports {
        block_tokens: next(),
        block_pos: next(),
        block_slots: next(),
        attend_pos: next(),
        ctx_taps: next(),
        kv_pos: next(),
        kv_slots: next(),
        ple: ins.next(),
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

fn f32_wt(m: &Model, path: &[PathSeg], dims: impl Into<Vec<DimExpr>>) -> Tensor {
    m.weight(path, TensorType::new(dims.into(), DType::F32))
}

fn pair_wt(m: &Model, group: &str, leaf: &str, dims: impl Into<Vec<DimExpr>>) -> Tensor {
    let p = [PathSeg::Field(group.into()), PathSeg::Field(leaf.into())];
    f32_wt(m, &p, dims)
}

/// Weights for one DFlash2 grouped dynamic causal convolution.
struct ConvWeights {
    base: Tensor,
    proj: Linear,
}

impl ConvWeights {
    fn declare(m: &Model, layer: u64, kind: &str, hidden: u64, conv: ConvConfig) -> Self {
        let groups = hidden / conv.group_size;
        let p = |leaf: &str| {
            [
                PathSeg::Field("layers".into()),
                PathSeg::Index(layer as u32),
                PathSeg::Field(kind.into()),
                PathSeg::Field(leaf.into()),
            ]
        };
        Self {
            base: f32_wt(
                m,
                &p("base_kernel"),
                [2u64.into(), conv.taps.into(), Hidden.into()],
            ),
            proj: Linear::of(f32_wt(
                m,
                &p("kernel_projection"),
                [(2 * conv.taps * groups).into(), Hidden.into()],
            )),
        }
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
        let wt = |leaf, dims: [DimExpr; 2]| Linear::of(pair_wt(m, "tiered_head", leaf, dims));
        Self {
            proj: wt("proj", [(cfg.hi_dim + cfg.lo_dim).into(), Hidden.into()]),
            hi: wt("hi", [Vocab.into(), cfg.hi_dim.into()]),
            lo: wt("lo", [Vocab.into(), cfg.lo_dim.into()]),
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
    fn declare(m: &Model, sel: SelectorConfig, vocab: DimName) -> Self {
        let wt = |leaf, dims: [DimExpr; 2]| pair_wt(m, "candidate_selector", leaf, dims);
        let proj = Linear::of(wt("hidden_projection", [sel.rank.into(), Hidden.into()]));
        let books = match sel.svd_rank {
            Some(r) => SelectorCodebooks::Svd {
                pred_u: wt("pred_u", [vocab.into(), r.into()]),
                pred_v: Linear::of(wt("pred_v", [sel.rank.into(), r.into()])),
                succ_u: wt("succ_u", [vocab.into(), r.into()]),
                succ_v: Linear::of(wt("succ_v", [sel.rank.into(), r.into()])),
                svd_rank: r,
            },
            None => SelectorCodebooks::Dense {
                pred: wt("predecessor_codebook", [vocab.into(), sel.rank.into()]),
                succ: wt("successor_codebook", [vocab.into(), sel.rank.into()]),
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
        let softcap = |t: Tensor, cap: f32| t.scale(1.0 / cap).act(Act::Tanh).scale(cap);
        let (n, k, r) = (c.block_size - 1, sel.top_k, sel.rank);
        let pn: DimExpr = Picks * n;
        let cands = logits.top_k(k);
        let mut unary = logits.take(&cands);
        if c.output_multiplier != 1.0 {
            unary = unary.scale(c.output_multiplier);
        }
        if !c.softcap_after_correction
            && let Some(cap) = c.logit_softcap
        {
            unary = softcap(unary, cap);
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
        let mut scores = pair.add(&unary.reshape(vec![pn, 1u64.into(), k.into()]).expand(1, k));
        if c.softcap_after_correction
            && let Some(cap) = c.logit_softcap
        {
            scores = softcap(scores, cap);
        }
        (cands_flat, scores)
    }
}

/// Weights for the KFly adjacent causal injection bridge.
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
        let rc = || [cfg.rank.into(), cfg.code_size.into()];
        let lwt = |i: u64, leaf: &str, dims: [DimExpr; 2]| {
            let p = [
                PathSeg::Field("layers".into()),
                PathSeg::Index(i as u32),
                PathSeg::Field(leaf.into()),
            ];
            Linear::of(f32_wt(m, &p, dims))
        };
        let mut reads = Vec::with_capacity(layers as usize);
        let mut writes = Vec::with_capacity(layers as usize);
        for i in 0..layers {
            reads.push(lwt(i, "bridge_read", [cfg.code_size.into(), Hidden.into()]));
            writes.push(lwt(i, "bridge_write", [Hidden.into(), cfg.rank.into()]));
        }
        Self {
            codebook: pair_wt(
                m,
                "bridge",
                "codebook",
                [Vocab.into(), cfg.code_size.into()],
            ),
            gate: Linear::of(pair_wt(m, "bridge", "gate", rc())),
            gate_bias: Vector::of(pair_wt(m, "bridge", "gate_bias", [cfg.rank.into()])),
            pred_gate: Linear::of(pair_wt(m, "bridge", "pred_gate", rc())),
            prev: Linear::of(pair_wt(m, "bridge", "prev", rc())),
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

/// Weights for the DSpark sequential Markov and confidence heads.
struct MarkovWeights {
    w1: Tensor,
    w2: Linear,
    conf: Option<(Linear, Vector)>,
}

impl MarkovWeights {
    fn declare(m: &Model, mk: MarkovConfig, vocab: DimName, hidden: u64) -> Self {
        let w1 = pair_wt(
            m,
            "markov_head",
            "markov_w1",
            [Vocab.into(), mk.rank.into()],
        );
        let w2 = Linear::of(pair_wt(
            m,
            "markov_head",
            "markov_w2",
            [vocab.into(), mk.rank.into()],
        ));
        let conf = mk.confidence.map(|with_markov| {
            let in_dim = if with_markov {
                hidden + mk.rank
            } else {
                hidden
            };
            let proj = Linear::of(pair_wt(
                m,
                "confidence_head",
                "proj",
                [1u64.into(), in_dim.into()],
            ));
            let bias = Vector::of(pair_wt(m, "confidence_head", "bias", [1u64.into()]));
            (proj, bias)
        });
        Self { w1, w2, conf }
    }

    fn walk(
        &self,
        c: &Config,
        mk: MarkovConfig,
        vocab: DimName,
        draft: &Tensor,
        logits: &Tensor,
        block_tokens: &Tensor,
    ) -> (Tensor, Option<Tensor>, Tensor) {
        let n = c.draft_len();
        let base3 = logits.reshape(vec![Picks.into(), n.into(), vocab.into()]);
        let anchor_emb = self
            .w1
            .gather(block_tokens)
            .reshape(vec![Picks.into(), c.block_size.into(), mk.rank.into()])
            .slice(1, 0u64, 1u64)
            .reshape(vec![Picks.into(), mk.rank.into()]);
        let mut prev: Option<Tensor> = None;
        let mut toks = Vec::with_capacity(n as usize);
        let mut embs = Vec::with_capacity(n as usize);
        let mut out_logits = Vec::with_capacity(n as usize);
        for step in 0..n {
            let base = base3
                .slice(1, step, 1u64)
                .reshape(vec![Picks.into(), vocab.into()]);
            let emb = match &prev {
                None => anchor_emb.clone(),
                Some(tok) => self
                    .w1
                    .gather(tok)
                    .reshape(vec![Picks.into(), mk.rank.into()]),
            };
            let bias = emb.matmul(&self.w2);
            let mut cur = base.add(&bias);
            if c.output_multiplier != 1.0 {
                cur = cur.scale(c.output_multiplier);
            }
            if let Some(cap) = c.logit_softcap {
                cur = cur.scale(1.0 / cap).act(Act::Tanh).scale(cap);
            }
            let tok = cur.top_k(1u64);
            toks.push(tok.cast(DType::F32));
            prev = Some(tok);
            embs.push(emb.reshape(vec![Picks.into(), 1u64.into(), mk.rank.into()]));
            out_logits.push(cur.reshape(vec![Picks.into(), 1u64.into(), vocab.into()]));
        }
        let ids = toks
            .into_iter()
            .reduce(|a, b| a.concat(&b))
            .expect("at least one draft step")
            .reshape(vec![Picks * n])
            .cast(DType::U32);
        let corrected = out_logits
            .into_iter()
            .reduce(|a, b| join(&a, &b))
            .expect("at least one draft step")
            .reshape(vec![Picks * n, vocab.into()]);
        let conf = self.conf.as_ref().map(|(proj, bias)| {
            let with_markov = mk.confidence.unwrap_or(false);
            let feat = if with_markov {
                let stacked = embs
                    .into_iter()
                    .reduce(|a, b| join(&a, &b))
                    .expect("at least one draft step")
                    .reshape(vec![Picks * n, mk.rank.into()]);
                draft.concat(&stacked)
            } else {
                draft.clone()
            };
            feat.matmul(proj)
                .add_vector(bias)
                .act(Act::Sigmoid)
                .reshape(vec![Picks * n])
        });
        (ids, conf, corrected)
    }
}

/// Cached DFlash step graph over plain BF16/MXFP8 linears.
pub fn stepper<N: HeadNorm>(c: &Config) -> Graph {
    stepper_with::<N, Linear, Linear>(c, false)
}

/// Cached DFlash step graph with host `Role::Ple` embeddings.
pub fn stepper_host_embed<N: HeadNorm>(c: &Config) -> Graph {
    stepper_with::<N, Linear, Linear>(c, true)
}

/// Cached DFlash step graph over rotated trellis linears.
pub fn stepper_rotated<N: HeadNorm>(c: &Config) -> Graph {
    stepper_rotated_of::<N>(c, false)
}

/// Rotated DFlash step graph with host `Role::Ple` embeddings.
pub fn stepper_rotated_host_embed<N: HeadNorm>(c: &Config) -> Graph {
    stepper_rotated_of::<N>(c, true)
}

fn stepper_rotated_of<N: HeadNorm>(c: &Config, host_embed: bool) -> Graph {
    if c.shared_tap_gauge {
        stepper_with::<N, PreRotated, Rotated>(c, host_embed)
    } else {
        stepper_with::<N, Rotated, Rotated>(c, host_embed)
    }
}

/// Cached DFlash step graph over generic `Dense` storage.
fn stepper_with<N: HeadNorm, F: Dense, D: Dense>(c: &Config, host_embed: bool) -> Graph {
    assert!(
        c.draft_len() >= 1,
        "dflash requires at least one draft token"
    );
    assert!(
        !c.target_layers.is_empty(),
        "dflash requires at least one target layer"
    );
    assert!(
        !host_embed || (!c.tied && !(c.tiered_head.is_some() && c.bridge.is_some())),
        "dflash host embed requires untied output head"
    );
    let m = Model::new(c.dims());
    let (embed, fc, hidden_norm, layers, norm, head) = if host_embed {
        let (b, head) = if c.tiered_head.is_some() {
            (
                DrafterBody::<N, F, D>::declare(&m, &mut Vec::new(), &[]),
                None,
            )
        } else {
            with_head::<DrafterBody<N, F, D>>(&m, c.tied)
        };
        (None, b.fc, b.hidden_norm, b.layers, b.norm, head)
    } else {
        let (w, head) = if c.tiered_head.is_some() {
            (Drafter::<N, F, D>::declare(&m, &mut Vec::new(), &[]), None)
        } else {
            with_head::<Drafter<N, F, D>>(&m, c.tied)
        };
        (Some(w.embed), w.fc, w.hidden_norm, w.layers, w.norm, head)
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
    let vocab_dim = if c.valid_vocab.is_some() {
        VALID_VOCAB
    } else {
        Vocab
    };
    let embed_norm = c.embed_norm.then(|| {
        Norm::of(m.weight(
            &[PathSeg::Field("embed_norm".into())],
            TensorType::new([Hidden], DType::F32),
        ))
    });
    let selector = c
        .selector
        .map(|sel| SelectorWeights::declare(&m, sel, vocab_dim));
    let bridge = c
        .bridge
        .map(|cfg| BridgeWeights::declare(&m, c.stack.layers, cfg));
    let markov = c
        .markov
        .map(|mk| MarkovWeights::declare(&m, mk, vocab_dim, c.stack.hidden));
    let kfly_ad = c
        .kfly_tap_ffn
        .map(|_| KflyTapAdapter::declare(&m, c.target_layers.len()));
    let p = entry_ports(&m, c.block_size, host_embed);
    let ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let kept: Vec<Cache> = layers
        .iter()
        .map(|_| [m.kept(ty.clone()), m.kept(ty.clone())])
        .collect();
    let ctx_in = match &kfly_ad {
        Some(ad) => ad.apply(&p.ctx_taps, c),
        None => p.ctx_taps.clone(),
    };
    let ctx = fc.apply(&ctx_in).rms_norm(&hidden_norm, c.eps);
    let mut x = match &p.ple {
        Some(ple) => ple.clone(),
        None => m.embed(&p.block_tokens, embed.as_ref().expect("embed")),
    };
    if let Some(en) = &embed_norm {
        x = x.rms_norm(en, c.eps);
    }
    let mut stash: Option<(Tensor, Tensor, Tensor)> = None;
    for (i, l) in layers.iter().enumerate() {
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
    let h = x.rms_norm(&norm, c.eps);
    let n = c.draft_len();
    let draft = if c.sample_from_anchor {
        h
    } else {
        h.reshape(vec![Picks.into(), c.block_size.into(), Hidden.into()])
            .slice(1, 1u64, n)
            .reshape(vec![Picks * n, Hidden.into()])
    };
    let logits = match (c.tiered_head, &tiered) {
        (Some(th_cfg), Some(th)) => th.apply(&draft, th_cfg),
        _ => draft.unembed(head.as_ref().or(embed.as_ref()).expect("head")),
    };
    let logits = if c.valid_vocab.is_some() {
        logits.slice(1, 0u64, VALID_VOCAB)
    } else {
        logits
    };
    if let (Some(b_cfg), Some(b), Some((raw, rms, q))) = (c.bridge, &bridge, stash) {
        let head = head.as_ref().or(embed.as_ref()).expect("head");
        let (cands, scores) = b.refine(
            &m,
            c,
            b_cfg,
            (&norm, head),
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
    if let (Some(mk_cfg), Some(mk)) = (c.markov, &markov) {
        let (ids, conf, corrected) =
            mk.walk(c, mk_cfg, vocab_dim, &draft, &logits, &p.block_tokens);
        return match conf {
            Some(conf) => m.finish([
                (Role::Tokens, &ids),
                (Role::Taps, &conf),
                (Role::Logits, &corrected),
            ]),
            None => m.finish([(Role::Tokens, &ids), (Role::Logits, &corrected)]),
        };
    }
    let ids = logits.top_k(1u64).reshape(vec![Picks * n]);
    m.finish([(Role::Tokens, &ids), (Role::Logits, &logits)])
}
