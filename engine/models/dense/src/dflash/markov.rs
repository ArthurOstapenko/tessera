//! DSpark sequential Markov head, shortlist walk, and branch scorer.

use super::{Config, MarkovConfig, pair_wt};
use tessera_models_core::shared::{join, port};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, DType, Dim, DimExpr, DimName, EntryKind, Graph, Linear, Model, Role, Tensor, Vector,
};

fn post_logits(mut x: Tensor, mult: f32, cap: Option<f32>) -> Tensor {
    if mult != 1.0 {
        x = x.scale(mult);
    }
    if let Some(cap) = cap {
        x = x.scale(1.0 / cap).act(Act::Tanh).scale(cap);
    }
    x
}

/// Weights for the DSpark sequential Markov and confidence heads.
pub(super) struct MarkovWeights {
    w1: Tensor,
    w2: Tensor,
    conf: Option<(Linear, Vector)>,
}

impl MarkovWeights {
    pub(super) fn declare(m: &Model, mk: MarkovConfig, vocab: DimName, hidden: u64) -> Self {
        let w1 = pair_wt(
            m,
            "markov_head",
            "markov_w1",
            [Vocab.into(), mk.rank.into()],
        );
        let w2 = pair_wt(
            m,
            "markov_head",
            "markov_w2",
            [vocab.into(), mk.rank.into()],
        );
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

    pub(super) fn walk(
        &self,
        c: &Config,
        mk: MarkovConfig,
        vocab: DimName,
        draft: &Tensor,
        logits: &Tensor,
        block_tokens: &Tensor,
    ) -> (Tensor, Option<Tensor>, Tensor) {
        if let Some(k) = c.active_shortlist() {
            self.walk_shortlist(c, mk, k, draft, logits, block_tokens)
        } else {
            self.walk_exact(c, mk, vocab, draft, logits, block_tokens)
        }
    }

    fn walk_shortlist(
        &self,
        c: &Config,
        mk: MarkovConfig,
        k: u64,
        draft: &Tensor,
        logits: &Tensor,
        block_tokens: &Tensor,
    ) -> (Tensor, Option<Tensor>, Tensor) {
        let n = c.draft_len();
        let active_vocab = c.valid_vocab.unwrap_or(c.stack.vocab);
        let cands = logits.top_k(k);
        let base_vals = logits.take(&cands);
        let cands_f = cands.cast(DType::F32);
        let pad_mask = cands_f
            .shift(-((active_vocab - 1) as f32))
            .max(0.0)
            .min(1.0)
            .scale(-1e30)
            .scale(1e10);
        let cands_flat = cands.reshape(vec![Picks * (n * k)]);
        let w2_sub = self.w2.gather(&cands_flat).reshape(vec![
            Picks.into(),
            n.into(),
            k.into(),
            mk.rank.into(),
        ]);
        let anchor_emb = self
            .w1
            .gather(block_tokens)
            .reshape(vec![Picks.into(), c.block_size.into(), mk.rank.into()])
            .slice(1, 0u64, 1u64)
            .reshape(vec![Picks.into(), mk.rank.into()]);
        let base_vals3 = base_vals.reshape(vec![Picks.into(), n.into(), k.into()]);
        let cands_f3 = cands_f.reshape(vec![Picks.into(), n.into(), k.into()]);
        let pad3 = pad_mask.reshape(vec![Picks.into(), n.into(), k.into()]);
        let mut prev: Option<Tensor> = None;
        let mut toks = Vec::with_capacity(n as usize);
        for step in 0..n {
            let base_s = base_vals3
                .slice(1, step, 1u64)
                .reshape(vec![Picks.into(), k.into()]);
            let cands_s = cands_f3
                .slice(1, step, 1u64)
                .reshape(vec![Picks.into(), k.into()]);
            let pad_s = pad3
                .slice(1, step, 1u64)
                .reshape(vec![Picks.into(), k.into()]);
            let w2_s =
                w2_sub
                    .slice(1, step, 1u64)
                    .reshape(vec![Picks.into(), k.into(), mk.rank.into()]);
            let emb = match &prev {
                None => anchor_emb.clone(),
                Some(tok) => self
                    .w1
                    .gather(tok)
                    .reshape(vec![Picks.into(), mk.rank.into()]),
            };
            let bias_s = emb
                .reshape(vec![Picks.into(), 1u64.into(), mk.rank.into()])
                .matmul_rows(&w2_s)
                .reshape(vec![Picks.into(), k.into()]);
            let cur_s =
                post_logits(base_s.add(&bias_s), c.output_multiplier, c.logit_softcap).add(&pad_s);
            let pick = cur_s.top_k(1u64);
            let tok_f = cands_s.take(&pick);
            let tok = tok_f.cast(DType::U32);
            toks.push(tok_f);
            prev = Some(tok);
        }
        let ids = toks
            .into_iter()
            .reduce(|a, b| a.concat(&b))
            .expect("at least one draft step")
            .reshape(vec![Picks * n])
            .cast(DType::U32);
        let anchor_tok_f = block_tokens
            .cast(DType::F32)
            .reshape(vec![Picks.into(), c.block_size.into()])
            .slice(1, 0u64, 1u64);
        let prev_toks = if n == 1 {
            anchor_tok_f.reshape(vec![Picks * n]).cast(DType::U32)
        } else {
            let ids_2d = ids.cast(DType::F32).reshape(vec![Picks.into(), n.into()]);
            anchor_tok_f
                .concat(&ids_2d.slice(1, 0u64, n - 1))
                .reshape(vec![Picks * n])
                .cast(DType::U32)
        };
        let stacked = self.w1.gather(&prev_toks);
        let conf = self.conf.as_ref().map(|(proj, bias)| {
            let with_markov = mk.confidence.unwrap_or(false);
            let feat = if with_markov {
                draft.concat(&stacked)
            } else {
                draft.clone()
            };
            feat.matmul(proj)
                .add_vector(bias)
                .act(Act::Sigmoid)
                .reshape(vec![Picks * n])
        });
        let w2_lin = Linear::of(self.w2.clone());
        let full_bias = stacked.matmul(&w2_lin);
        let corrected = post_logits(logits.add(&full_bias), c.output_multiplier, c.logit_softcap);
        (ids, conf, corrected)
    }

    fn walk_exact(
        &self,
        c: &Config,
        mk: MarkovConfig,
        vocab: DimName,
        draft: &Tensor,
        logits: &Tensor,
        block_tokens: &Tensor,
    ) -> (Tensor, Option<Tensor>, Tensor) {
        let n = c.draft_len();
        let w2_lin = Linear::of(self.w2.clone());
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
            let bias = emb.matmul(&w2_lin);
            let cur = post_logits(base.add(&bias), c.output_multiplier, c.logit_softcap);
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

/// Parent-conditioned Markov shortlist scores `b_i(v) + <W_1[u], W_2[v]>`.
pub fn score_branch(
    cands: &[u32],
    base_vals: &[f32],
    w2_sub: &[f32],
    w1_row: &[f32],
    vocab: u32,
    mult: f32,
    softcap: Option<f32>,
) -> Vec<f32> {
    let rank = w1_row.len();
    let k = base_vals.len();
    debug_assert_eq!(cands.len(), k);
    debug_assert_eq!(w2_sub.len(), k * rank);
    let mut out = Vec::with_capacity(k);
    for (j, (&cid, &b)) in cands.iter().zip(base_vals).enumerate() {
        if cid >= vocab {
            out.push(f32::NEG_INFINITY);
            continue;
        }
        let row = &w2_sub[j * rank..(j + 1) * rank];
        let dot: f32 = w1_row.iter().zip(row).map(|(&x, &y)| x * y).sum();
        let mut z = (b + dot) * mult;
        if let Some(cap) = softcap {
            z = (z / cap).tanh() * cap;
        }
        out.push(z);
    }
    out
}

/// Top `m` valid shortlist `(token_id, log_prob)` children from branch scores.
pub fn top_children(cands: &[u32], scores: &[f32], vocab: u32, m: usize) -> Vec<(u32, f32)> {
    debug_assert_eq!(cands.len(), scores.len());
    if cands.is_empty() || m == 0 {
        return Vec::new();
    }
    let valid: Vec<usize> = (0..cands.len()).filter(|&i| cands[i] < vocab).collect();
    if valid.is_empty() {
        return Vec::new();
    }
    let clean = |s: f32| {
        if s.is_nan() {
            f32::NEG_INFINITY
        } else if s == 0.0 {
            0.0
        } else {
            s
        }
    };
    let pos_inf = valid
        .iter()
        .filter(|&&i| scores[i].is_infinite() && scores[i].is_sign_positive())
        .count();
    let max_s = valid
        .iter()
        .map(|&i| scores[i])
        .filter(|s| s.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let lse_shifted: f64 = if pos_inf == 0 && max_s.is_finite() {
        valid
            .iter()
            .map(|&i| {
                let s = scores[i];
                if s.is_finite() {
                    ((s as f64) - (max_s as f64)).exp()
                } else {
                    0.0
                }
            })
            .sum::<f64>()
            .ln()
    } else {
        0.0
    };
    let mut order = valid;
    order.sort_by(|&a, &b| {
        clean(scores[b])
            .total_cmp(&clean(scores[a]))
            .then_with(|| a.cmp(&b))
    });
    order.truncate(m.min(order.len()));
    order
        .into_iter()
        .map(|i| {
            let s = scores[i];
            let lp = if pos_inf > 0 {
                if s.is_infinite() && s.is_sign_positive() {
                    -(pos_inf as f64).ln() as f32
                } else {
                    f32::NEG_INFINITY
                }
            } else if s.is_finite() {
                (((s as f64) - (max_s as f64)) - lse_shifted) as f32
            } else {
                f32::NEG_INFINITY
            };
            (cands[i], lp)
        })
        .collect()
}

/// Graph scoring `branches` parent tokens against one shortlist step.
pub fn branch_graph(
    vocab: u64,
    rank: u64,
    k: u64,
    branches: u64,
    shared_step: bool,
    mult: f32,
    softcap: Option<f32>,
) -> Graph {
    let m = Model::new(vec![Dim::fixed(Vocab, vocab)]);
    let w1 = pair_wt(&m, "markov_head", "markov_w1", [Vocab.into(), rank.into()]);
    let base_rows = if shared_step { 1 } else { branches };
    let [parents, base_in, w2_in] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, vec![DimExpr::from(branches)], DType::U32),
            port(
                Role::Taps,
                vec![DimExpr::from(base_rows), DimExpr::from(k)],
                DType::F32,
            ),
            port(
                Role::Ple,
                vec![
                    DimExpr::from(base_rows),
                    DimExpr::from(k),
                    DimExpr::from(rank),
                ],
                DType::F32,
            ),
        ],
    );
    let base = if shared_step && branches > 1 {
        base_in.expand(0, branches)
    } else {
        base_in
    };
    let w2 = if shared_step && branches > 1 {
        w2_in.expand(0, branches)
    } else {
        w2_in
    };
    let emb = w1
        .gather(&parents)
        .reshape(vec![branches.into(), 1u64.into(), rank.into()]);
    let bias = emb
        .matmul_rows(&w2)
        .reshape(vec![branches.into(), k.into()]);
    let scores = post_logits(base.add(&bias), mult, softcap);
    m.finish([(Role::Logits, &scores)])
}
