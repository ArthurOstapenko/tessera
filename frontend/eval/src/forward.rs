//! Forward passes: each prompt's next-token picks.

use crate::Failure;
use serde::Serialize;
use std::cmp::Ordering;
use std::path::Path;
use std::time::Instant;
use tessera_bundle::tokenize::hf::Hf;
use tessera_bundle::{Overrides, forward as open};
use tessera_engine::{DimName, Model, Recipe, Tensor};

/// Picks reported after each prompt's last row.
const TOP: usize = 5;

#[derive(Serialize)]
struct Pick {
    id: u32,
    text: String,
    p: f32,
}

#[derive(Serialize)]
struct Pass {
    tokens: usize,
    /// The first pass, which compiles a new bucket's kernels.
    first_ms: f64,
    /// The second pass, with every row's logits read back.
    again_ms: f64,
    top: Vec<Pick>,
}

#[derive(Serialize)]
pub struct Picks {
    device: String,
    load_s: f64,
    passes: Vec<Pass>,
}

/// Each text in `texts` through `dir`'s text model, twice.
pub fn forward(dir: &Path, texts: &Path) -> Result<Picks, Failure> {
    let settings = tessera_frontend_settings::read();
    let tokenizer = Hf::open(&dir.join("tokenizer.json"))?;
    let texts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(texts)?)?;
    let mut prompts = Vec::with_capacity(texts.len());
    for text in &texts {
        let ids = tokenizer.encode(text)?;
        if ids.is_empty() {
            return Err(format!("{text:?} is empty").into());
        }
        prompts.push(ids);
    }
    // The longest prompt bounds the graph and caps the buckets.
    let longest = prompts.iter().map(Vec::len).max().unwrap_or(1) as u64;
    let start = Instant::now();
    let (graph, weights, pins) = open(dir, [1, longest], &Overrides::default())?;
    let recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    let model = Model::open(graph, &recipe, &settings)?;
    if model.interpreted() {
        return Err("the graph has no plan on this device".into());
    }
    let mut model = model.bucketed(&[DimName::Context]);
    weights.each(|at, w| model.load_one(at, w))?;
    let load_s = start.elapsed().as_secs_f64();
    let mut passes = Vec::with_capacity(prompts.len());
    for ids in &prompts {
        passes.push(pass(&mut model, &tokenizer, ids)?);
    }
    Ok(Picks {
        device: model.device(),
        load_s,
        passes,
    })
}

/// `ids` forward twice, timed, then the last row's picks.
fn pass(model: &mut Model, tokenizer: &Hf, ids: &[u32]) -> Result<Pass, Failure> {
    let shape = vec![1, ids.len()];
    let positions = (0..ids.len() as u32).collect();
    let inputs = [
        Tensor::u32(shape.clone(), ids.to_vec()),
        Tensor::u32(shape, positions),
    ];
    let mut ms = [0.0; 2];
    let mut out = Vec::new();
    for at in &mut ms {
        let start = Instant::now();
        out = model.run(&inputs)?;
        *at = start.elapsed().as_secs_f64() * 1e3;
    }
    let logits = out[0].floats()?;
    let vocab = logits.len() / ids.len();
    let last = &logits[logits.len() - vocab..];
    let top = top_picks(last, TOP)
        .into_iter()
        .map(|(id, p)| Pick {
            id: id as u32,
            text: tokenizer.decode(&[id as u32]),
            p,
        })
        .collect();
    Ok(Pass {
        tokens: ids.len(),
        first_ms: ms[0],
        again_ms: ms[1],
        top,
    })
}

/// The `top` highest-logit ids and their softmax probabilities.
pub(crate) fn top_picks(last: &[f32], top: usize) -> Vec<(usize, f32)> {
    let k = top.min(last.len());
    if k == 0 {
        return Vec::new();
    }
    let most = max_f32(last);
    let total: f32 = last.iter().map(|v| (v - most).exp()).sum();
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(k);
    for (i, &v) in last.iter().enumerate().take(k) {
        insert_top(&mut best, k, i, v);
    }
    let rest = &last[k..];
    let (chunks, tail) = rest.as_chunks::<16>();
    let mut base = k;
    for chunk in chunks {
        let cut = best[k - 1].1;
        let all_lt = chunk.iter().fold(true, |ok, &v| ok & (v < cut));
        if !all_lt {
            for (j, &v) in chunk.iter().enumerate() {
                insert_top(&mut best, k, base + j, v);
            }
        }
        base += 16;
    }
    for (j, &v) in tail.iter().enumerate() {
        insert_top(&mut best, k, base + j, v);
    }
    best.into_iter()
        .map(|(id, v)| (id, (v - most).exp() / total))
        .collect()
}

/// Inserts `(id, v)` into descending `best`, keeping earliest ties.
#[inline]
fn insert_top(best: &mut Vec<(usize, f32)>, k: usize, id: usize, v: f32) {
    if best.len() < k {
        let mut pos = best.len();
        while pos > 0 && v.total_cmp(&best[pos - 1].1) == Ordering::Greater {
            pos -= 1;
        }
        best.insert(pos, (id, v));
        return;
    }
    if v.total_cmp(&best[k - 1].1) != Ordering::Greater {
        return;
    }
    let mut pos = k - 1;
    while pos > 0 && v.total_cmp(&best[pos - 1].1) == Ordering::Greater {
        best[pos] = best[pos - 1];
        pos -= 1;
    }
    best[pos] = (id, v);
}

/// Maximum over `xs`, seeded at `f32::MIN`.
fn max_f32(xs: &[f32]) -> f32 {
    let mut acc = [f32::MIN; 8];
    let (chunks, tail) = xs.as_chunks::<8>();
    for chunk in chunks {
        for i in 0..8 {
            acc[i] = acc[i].max(chunk[i]);
        }
    }
    let mut most = acc.into_iter().fold(f32::MIN, f32::max);
    for &v in tail {
        most = most.max(v);
    }
    most
}
