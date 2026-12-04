// SPDX-License-Identifier: MIT
// Ported from spaCy. Copyright ExplosionAI GmbH, see LICENSE.md.

//! A spaCy pipeline folder: tokenizer, tagger graph, weights and tables.

mod features;
#[cfg(test)]
mod features_test;
mod symbols;
mod thinc;

use features::{Features, thinc_hash};
use std::cell::RefCell;
use std::path::Path;
use tessera_engine::tagger::{Config, KEYS, PIECES, path, piece, program};
use tessera_engine::{Graph, PathSeg, Tensor, Weight, bind};
use tessera_tokenize::Error;
use tessera_tokenize::spacy::{Spacy, Word};
use thinc::{Array, Node};

/// Tokens past this need a longer graph.
pub(crate) const MAX_CONTEXT: u64 = 4096;

/// Precomputed divider for fast `u32` remainders.
#[derive(Clone, Copy)]
enum FastMod {
    U32 { mult: u64, d: u32 },
    Wide(u64),
}

impl FastMod {
    fn new(d: u64) -> Self {
        if d <= u64::from(u32::MAX) {
            Self::U32 {
                mult: (u64::MAX / d).wrapping_add(1),
                d: d as u32,
            }
        } else {
            Self::Wide(d)
        }
    }

    #[inline(always)]
    fn rem(self, k: u32) -> u64 {
        match self {
            Self::U32 { mult, d } => {
                let low = mult.wrapping_mul(u64::from(k));
                ((u128::from(low) * u128::from(d)) >> 64) as u64
            }
            Self::Wide(d) => u64::from(k) % d,
        }
    }
}

pub struct Pipeline {
    pub tokenizer: Spacy,
    pub tags: Vec<String>,
    features: Features,
    /// Per feature: hash seed, row divider, and first joined row.
    seeds: Vec<u32>,
    mods: Vec<FastMod>,
    offsets: Vec<u64>,
}

fn nodes(dir: &Path, part: &str) -> Result<Vec<Node>, Error> {
    thinc::read(&std::fs::read(dir.join(part).join("model"))?)
}

fn take_param(n: &mut Node, name: &str) -> Result<Array, Error> {
    n.params
        .remove(name)
        .ok_or_else(|| format!("{} without {name}", n.name).into())
}

/// Splits Thinc's `[units, pieces, ..]` into one vector per piece.
fn by_piece(a: &Array) -> Vec<Vec<f32>> {
    let (units, pieces) = (a.shape[0], a.shape[1]);
    let row = a.data.len() / (units * pieces);
    let mut out: Vec<Vec<f32>> = (0..pieces)
        .map(|_| Vec::with_capacity(units * row))
        .collect();
    for u in 0..units {
        for (p, dst) in out.iter_mut().enumerate() {
            let at = (u * pieces + p) * row;
            dst.extend_from_slice(&a.data[at..at + row]);
        }
    }
    out
}

impl Pipeline {
    /// Reads `dir`. Also returns the tagger graph and weights.
    pub fn open(dir: &Path) -> Result<(Self, Graph, Vec<Weight>), Error> {
        let mut t2v = nodes(dir, "tok2vec")?;
        let mut tables = Vec::new();
        let mut maxouts = Vec::new();
        let mut norms = Vec::new();
        for (i, n) in t2v.iter().enumerate() {
            match n.name.as_str() {
                "hashembed" => tables.push(i),
                "maxout" => maxouts.push(i),
                "layernorm" => norms.push(i),
                _ => {}
            }
        }
        tables.sort_by_key(|&i| t2v[i].attrs.get("column").copied());
        let mut tagger = nodes(dir, "tagger")?;
        let softmax = tagger
            .iter_mut()
            .find(|n| n.name == "softmax")
            .ok_or("tagger without softmax")?;
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("tagger/cfg"))?)?;
        let tags: Vec<String> = serde_json::from_value(cfg["labels"].clone())?;

        let joined_len: usize = tables
            .iter()
            .filter_map(|&i| t2v[i].params.get("E").map(|e| e.data.len()))
            .sum();
        let cap = 1 + maxouts.len() * (2 * PIECES as usize + 2) + 2;
        let mut weights: Vec<(Vec<PathSeg>, Vec<f32>)> = Vec::with_capacity(cap);
        let mut seeds = Vec::with_capacity(tables.len());
        let mut rows = Vec::with_capacity(tables.len());
        let mut offsets = Vec::with_capacity(tables.len());
        let mut joined = Vec::with_capacity(joined_len);
        let mut offset = 0u64;
        for &i in &tables {
            let e = take_param(&mut t2v[i], "E")?;
            let seed = *t2v[i].attrs.get("seed").ok_or("hashembed without seed")? as u32;
            seeds.push(seed);
            offsets.push(offset);
            let r = e.shape[0] as u64;
            offset += r;
            rows.push(r);
            joined.extend_from_slice(&e.data);
        }
        weights.push((vec![PathSeg::Field("embed".into())], joined));
        let mut width = None;
        for (i, (&mi, &ni)) in maxouts.iter().zip(&norms).enumerate() {
            let w = take_param(&mut t2v[mi], "W")?;
            if w.shape.get(1) != Some(&(PIECES as usize)) {
                return Err(format!("maxout with {:?} pieces", w.shape.get(1)).into());
            }
            let b = take_param(&mut t2v[mi], "b")?;
            let i = i as u32;
            let (ws, bs) = (by_piece(&w), by_piece(&b));
            for (p, (wp, bp)) in ws.into_iter().zip(bs).enumerate() {
                weights.push((piece("maxout", i, "w", p as u32), wp));
                weights.push((piece("maxout", i, "b", p as u32), bp));
            }
            let g = take_param(&mut t2v[ni], "G")?.data;
            if width.is_none() {
                width = Some(g.len() as u64);
            }
            let nb = take_param(&mut t2v[ni], "b")?.data;
            let i = Some(i);
            weights.push((path("norm", i, "g"), g));
            weights.push((path("norm", i, "b"), nb));
        }
        weights.push((path("tagger", None, "w"), take_param(softmax, "W")?.data));
        weights.push((path("tagger", None, "b"), take_param(softmax, "b")?.data));

        let width = match width {
            Some(w) => w,
            None => {
                let first = *norms.first().ok_or("tok2vec without layers")?;
                take_param(&mut t2v[first], "G")?.data.len() as u64
            }
        };
        let config = Config {
            rows: rows.clone(),
            width,
            depth: maxouts.len() as u64 - 1,
            tags: tags.len() as u64,
            max_context: MAX_CONTEXT,
        };
        let graph = program(&config);
        let weights = RefCell::new(weights);
        let find = |p: &[PathSeg]| {
            let mut list = weights.borrow_mut();
            let at = list.iter().position(|(path, _)| path == p)?;
            let (_, v) = list.swap_remove(at);
            Some(Tensor::f32(vec![v.len()], v))
        };
        let weights = bind(&graph, find)?
            .into_iter()
            .map(Weight::Floats)
            .collect();
        let lexeme = thinc::lexeme_norms(&std::fs::read(dir.join("vocab/lookups.bin"))?)?;
        let mods = rows.into_iter().map(FastMod::new).collect();
        let pipeline = Self {
            tokenizer: Spacy::open(dir)?,
            tags,
            features: Features::new(lexeme),
            seeds,
            mods,
            offsets,
        };
        Ok((pipeline, graph, weights))
    }

    /// Row ids per token: `KEYS` for each feature.
    pub fn row_ids(&self, text: &str, words: &[Word]) -> Vec<u32> {
        let mut ids = Vec::with_capacity(words.len() * self.seeds.len() * KEYS as usize);
        for w in words {
            let feats = self.features.of(&text[w.span.clone()], w);
            for (c, f) in feats.iter().enumerate() {
                let divider = self.mods[c];
                let offset = self.offsets[c];
                for k in thinc_hash(*f, self.seeds[c]) {
                    ids.push((divider.rem(k) + offset) as u32);
                }
            }
        }
        ids
    }
}
