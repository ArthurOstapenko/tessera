//! Exact lossless (`KL = 0.0`) speculative tree verification primitives.

use crate::{MAX_TREE_NODES, SpecTree, TreeError};
use tessera_engine_hooks::gumbel::GumbelKey;
use tessera_engine_hooks::sample::{Sampler, Weights, top_logprobs};
use tessera_engine_hooks::{Allowed, Rules, TokenLogprob};

/// Accepted root-to-leaf path and bonus token from tree verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeVerify {
    /// Accepted node indices starting with root `0`.
    pub accepted_indices: Vec<usize>,
    /// Accepted draft tokens excluding root and bonus.
    pub accepted_tokens: Vec<u32>,
    /// Next target token predicted at the final accepted node.
    pub bonus: u32,
}

/// Tree verification result paired with optional token logprobs.
#[derive(Clone, Debug)]
pub struct SampledVerify {
    pub verify: TreeVerify,
    pub logprobs: Vec<Option<TokenLogprob>>,
}

/// Draw-ordered without-replacement proposal tree for residual verification.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualTree {
    tree: SpecTree,
    draft_probs: Vec<Vec<f64>>,
}

impl ResidualTree {
    /// Builds a single-proposal residual tree with its sampling weights.
    pub fn single(root: u32, token: u32, draft: Vec<f64>) -> Result<Self, TreeError> {
        let q = normalize_dist(&draft)?;
        if (token as usize) >= q.len() || q[token as usize] <= 0.0 {
            return Err(TreeError::Geometry);
        }
        Ok(Self {
            tree: SpecTree::linear(root, &[token])?,
            draft_probs: vec![draft, Vec::new()],
        })
    }

    /// Samples up to `width` distinct children without replacement in order.
    pub fn sample_wor(
        root: u32,
        draft: &[f64],
        width: usize,
        units: &[f64],
    ) -> Result<Self, TreeError> {
        if width >= MAX_TREE_NODES || units.len() < width {
            return Err(TreeError::Geometry);
        }
        let mut raw = draft.to_vec();
        let _ = normalize_dist(&raw)?;
        let mut tokens = vec![root];
        let mut parents = vec![-1i32];
        let mut u_idx = 0usize;
        for _ in 0..width {
            let Ok(q) = normalize_dist(&raw) else {
                break;
            };
            let u = take_unit(units, &mut u_idx)?;
            let pick = draw_cdf(&q, u);
            tokens.push(pick);
            parents.push(0);
            raw[pick as usize] = 0.0;
        }
        let tree = SpecTree::from_parents(tokens, parents)?;
        let mut draft_probs = vec![Vec::new(); tree.len()];
        draft_probs[0] = draft.to_vec();
        Ok(Self { tree, draft_probs })
    }

    /// Underlying validated speculative tree.
    pub fn tree(&self) -> &SpecTree {
        &self.tree
    }
}

/// Exact greedy (`T = 0`) tree verification from target argmax ids.
pub fn verify_greedy(
    tree: &SpecTree,
    target_ids: &[u32],
    fixed: usize,
) -> Result<TreeVerify, TreeError> {
    tree.validate()?;
    let len = tree.len();
    if target_ids.len() != len {
        return Err(TreeError::Length {
            want: len,
            got: target_ids.len(),
        });
    }
    if fixed >= len {
        return Err(TreeError::Geometry);
    }
    let mut accepted_indices = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;
    loop {
        let depth = usize::from(tree.depths[cur]);
        if depth < fixed {
            let &[child] = tree.children[cur].as_slice() else {
                return Err(TreeError::Geometry);
            };
            accepted_indices.push(child);
            accepted_tokens.push(tree.tokens[child]);
            cur = child;
            continue;
        }
        let tok = target_ids[cur];
        if let Some(child) = tree.find_child(cur, tok) {
            accepted_indices.push(child);
            accepted_tokens.push(tok);
            cur = child;
        } else {
            return Ok(TreeVerify {
                accepted_indices,
                accepted_tokens,
                bonus: tok,
            });
        }
    }
}

/// Direct-draw verification matching sequential sampler draws.
pub fn verify_direct(
    tree: &SpecTree,
    weights: &[Weights],
    units: &[f32],
) -> Result<TreeVerify, TreeError> {
    tree.validate()?;
    let len = tree.len();
    if weights.len() != len {
        return Err(TreeError::Length {
            want: len,
            got: weights.len(),
        });
    }
    let max_steps = tree.max_depth() + 1;
    if units.len() < max_steps {
        return Err(TreeError::Length {
            want: max_steps,
            got: units.len(),
        });
    }
    let mut accepted_indices = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;
    let mut step = 0usize;
    loop {
        let u = units[step];
        if !u.is_finite() || !(0.0..1.0).contains(&u) || !weights[cur].share(0).is_finite() {
            return Err(TreeError::Geometry);
        }
        let tok = weights[cur].draw(u);
        if let Some(child) = tree.find_child(cur, tok) {
            accepted_indices.push(child);
            accepted_tokens.push(tok);
            cur = child;
            step += 1;
        } else {
            return Ok(TreeVerify {
                accepted_indices,
                accepted_tokens,
                bonus: tok,
            });
        }
    }
}

/// Shared lazy sampled tree walk for Gumbel and CDF modes.
fn walk_sampled(
    tree: &SpecTree,
    logits: &mut [f32],
    vocab: usize,
    sampler: &mut Sampler,
    rules: &[Rules],
    (fixed, top_n): (usize, Option<usize>),
    gumbel: Option<GumbelKey>,
) -> Result<SampledVerify, TreeError> {
    tree.validate()?;
    let len = tree.len();
    check_logits(len, vocab, logits.len(), fixed)?;
    // Validate forced prefix and rule token bounds before mutating state.
    let mut pre = 0usize;
    for _ in 0..fixed {
        let &[child] = tree.children[pre].as_slice() else {
            return Err(TreeError::Geometry);
        };
        if (tree.tokens[child] as usize) >= vocab {
            return Err(TreeError::Geometry);
        }
        pre = child;
    }
    for (al, _) in rules.iter().take(len) {
        match al {
            Allowed::One(id) if (*id as usize) >= vocab => return Err(TreeError::Geometry),
            Allowed::Few(ids) if ids.iter().any(|&id| (id as usize) >= vocab) => {
                return Err(TreeError::Geometry);
            }
            Allowed::Bits(words)
                if words.iter().enumerate().any(|(wi, &w)| {
                    w != 0
                        && wi
                            .saturating_mul(u32::BITS as usize)
                            .saturating_add((u32::BITS - 1 - w.leading_zeros()) as usize)
                            >= vocab
                }) =>
            {
                return Err(TreeError::Geometry);
            }
            _ => {}
        }
    }
    let (mut think, stop_owned) = (sampler.think, sampler.stop.clone());
    let mut phase = sampler.think_phase;
    if let Some((lim, _)) = think
        && lim
            .close
            .as_slice()
            .iter()
            .any(|&id| (id as usize) >= vocab)
    {
        return Err(TreeError::Geometry);
    }
    let mut accepted_indices = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;
    let mut drawn = 0u64;
    let bonus = loop {
        let depth = usize::from(tree.depths[cur]);
        if depth < fixed {
            let &[child] = tree.children[cur].as_slice() else {
                return Err(TreeError::Geometry);
            };
            let tok = tree.tokens[child];
            if (tok as usize) >= vocab {
                return Err(TreeError::Geometry);
            }
            // Forced prefix tokens were already observed by `Sampler::saw`.
            accepted_indices.push(child);
            accepted_tokens.push(tok);
            cur = child;
            continue;
        }
        let row = &mut logits[cur * vocab..(cur + 1) * vocab];
        let (al, ed) = rules
            .get(cur)
            .map_or((None, &[][..]), |(a, e)| (Some(a), e.as_slice()));
        let nar = think.and_then(|(lim, t)| lim.narrow(t, al, None, &stop_owned));
        let eff = nar.as_ref().or(al);
        if let Some(Allowed::One(id)) = eff
            && (*id as usize) >= vocab
        {
            return Err(TreeError::Geometry);
        }
        let temp = sampler.cfg.temp_for(phase.is_some_and(|(_, s)| s.inside));
        let w = sampler.weights_with_temp(temp, row, eff, ed);
        let tok = match gumbel {
            Some(key) => {
                let pos = key.pos.wrapping_add(drawn);
                drawn += 1;
                w.draw_gumbel(key.seed, pos)
            }
            None => {
                let u = sampler.unit();
                w.draw(u)
            }
        };
        if let Some(child) = tree.find_child(cur, tok) {
            if let Some((lim, t)) = &mut think {
                *t = lim.after(*t, tok);
            }
            if let Some((p, state)) = &mut phase {
                *state = p.after(*state, tok);
            }
            accepted_indices.push(child);
            accepted_tokens.push(tok);
            cur = child;
        } else {
            break tok;
        }
    };
    if gumbel.is_some()
        && let Some((_, pos)) = &mut sampler.gumbel
    {
        *pos = pos.wrapping_add(drawn);
    }
    let verify = TreeVerify {
        accepted_indices,
        accepted_tokens,
        bonus,
    };
    let logprobs = collect_logprobs(&verify, logits, vocab, fixed, top_n);
    Ok(SampledVerify { verify, logprobs })
}

/// Philox Gumbel-Max tree verification matching sequential Gumbel draws.
pub fn verify_gumbel(
    tree: &SpecTree,
    logits: &mut [f32],
    vocab: usize,
    sampler: &mut Sampler,
    rules: &[Rules],
    fixed: usize,
    top_n: Option<usize>,
) -> Result<SampledVerify, TreeError> {
    let key = sampler.gumbel_key(0).ok_or(TreeError::Geometry)?;
    walk_sampled(
        tree,
        logits,
        vocab,
        sampler,
        rules,
        (fixed, top_n),
        Some(key),
    )
}

/// Sampled tree verification matching sequential Gumbel or CDF draws.
pub fn verify_sampled(
    tree: &SpecTree,
    logits: &mut [f32],
    vocab: usize,
    sampler: &mut Sampler,
    rules: &[Rules],
    fixed: usize,
    top_n: Option<usize>,
) -> Result<SampledVerify, TreeError> {
    let key = sampler.gumbel_key(0);
    walk_sampled(tree, logits, vocab, sampler, rules, (fixed, top_n), key)
}

/// Exact residual rejection verification over draw-ordered proposal trees.
pub fn verify_residual(
    proposal: &ResidualTree,
    target_probs: &[Vec<f64>],
    units: &[f64],
) -> Result<TreeVerify, TreeError> {
    let tree = proposal.tree();
    tree.validate()?;
    let len = tree.len();
    if target_probs.len() != len {
        return Err(TreeError::Length {
            want: len,
            got: target_probs.len(),
        });
    }
    let mut accepted_indices = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;
    let mut u_idx = 0usize;
    loop {
        let mut r = normalize_dist(&target_probs[cur])?;
        let mut matched = None;
        if !tree.children[cur].is_empty() {
            let mut raw_q = proposal.draft_probs[cur].clone();
            if r.len() != raw_q.len() {
                return Err(TreeError::Geometry);
            }
            for &child in &tree.children[cur] {
                let tok = tree.tokens[child] as usize;
                if tok >= r.len() {
                    return Err(TreeError::Geometry);
                }
                let q = normalize_dist(&raw_q)?;
                let qt = q[tok];
                if qt <= 0.0 {
                    return Err(TreeError::Geometry);
                }
                let u = take_unit(units, &mut u_idx)?;
                let alpha = (r[tok] / qt).min(1.0);
                if u < alpha {
                    matched = Some(child);
                    break;
                }
                let mut next_r = vec![0.0; r.len()];
                let mut r_sum = 0.0;
                for ((dst, &rv), &qv) in next_r.iter_mut().zip(&r).zip(&q) {
                    let d = (rv - qv).max(0.0);
                    *dst = d;
                    r_sum += d;
                }
                if r_sum <= 0.0 || !r_sum.is_finite() {
                    break;
                }
                for v in &mut next_r {
                    *v /= r_sum;
                }
                r = next_r;
                raw_q[tok] = 0.0;
            }
        }
        if let Some(child) = matched {
            accepted_indices.push(child);
            accepted_tokens.push(tree.tokens[child]);
            cur = child;
        } else {
            let u = take_unit(units, &mut u_idx)?;
            let bonus = draw_cdf(&r, u);
            return Ok(TreeVerify {
                accepted_indices,
                accepted_tokens,
                bonus,
            });
        }
    }
}

fn take_unit(units: &[f64], idx: &mut usize) -> Result<f64, TreeError> {
    let u = *units.get(*idx).ok_or(TreeError::Geometry)?;
    if !u.is_finite() || !(0.0..1.0).contains(&u) {
        return Err(TreeError::Geometry);
    }
    *idx += 1;
    Ok(u)
}

fn check_logits(len: usize, vocab: usize, got: usize, fixed: usize) -> Result<(), TreeError> {
    if vocab == 0 || fixed >= len {
        return Err(TreeError::Geometry);
    }
    let want = len.checked_mul(vocab).ok_or(TreeError::Geometry)?;
    if got != want {
        return Err(TreeError::Length { want, got });
    }
    Ok(())
}

fn collect_logprobs(
    verify: &TreeVerify,
    logits: &[f32],
    vocab: usize,
    fixed: usize,
    top_n: Option<usize>,
) -> Vec<Option<TokenLogprob>> {
    let Some(n) = top_n else {
        return Vec::new();
    };
    let n = n.min(vocab);
    verify
        .accepted_indices
        .iter()
        .enumerate()
        .skip(fixed)
        .map(|(step, &node)| {
            let token = verify
                .accepted_tokens
                .get(step)
                .copied()
                .unwrap_or(verify.bonus);
            let row = &logits[node * vocab..(node + 1) * vocab];
            let (logprob, top) = top_logprobs(row, token, n);
            Some(TokenLogprob {
                token,
                logprob,
                top,
            })
        })
        .collect()
}

fn normalize_dist(dist: &[f64]) -> Result<Vec<f64>, TreeError> {
    if dist.is_empty() {
        return Err(TreeError::Geometry);
    }
    let mut max_v = 0.0f64;
    for &v in dist {
        if !v.is_finite() || v < 0.0 {
            return Err(TreeError::Geometry);
        }
        if v > max_v {
            max_v = v;
        }
    }
    if max_v <= 0.0 {
        return Err(TreeError::Geometry);
    }
    let mut scaled: Vec<f64> = dist.iter().map(|&v| v / max_v).collect();
    let sum: f64 = scaled.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return Err(TreeError::Geometry);
    }
    for v in &mut scaled {
        *v /= sum;
    }
    Ok(scaled)
}

fn draw_cdf(dist: &[f64], u: f64) -> u32 {
    let mut acc = 0.0;
    let mut last = 0u32;
    for (i, &p) in dist.iter().enumerate() {
        if p > 0.0 {
            last = i as u32;
            acc += p;
            if u < acc {
                return last;
            }
        }
    }
    last
}
