//! Split MLA reference math and separated sparse-selection fixtures.

use crate::group_index::{reference_keys, reference_pick};
use std::collections::HashMap;
use tessera_graph::{Graph, GroupIndex, PathSeg};
use tessera_mem::Tensor as T;

pub type Params = HashMap<String, Vec<f32>>;

fn linear(x: &[f32], w: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}
fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let inv = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6)
        .sqrt()
        .recip();
    x.iter().zip(w).map(|(v, w)| v * inv * w).collect()
}
fn rotate(x: &mut [f32], pos: usize) {
    let len = x.len();
    for (i, pair) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let angle = pos as f32 * 20_000_000f32.powf(-((2 * i) as f32) / len as f32);
        let (s, c) = angle.sin_cos();
        (pair[0], pair[1]) = (pair[0] * c - pair[1] * s, pair[1] * c + pair[0] * s);
    }
}

// Independent projections and attention. Selection uses the F64 reference.
pub fn reference(x: &[f32], w: &Params, n: usize) -> (Vec<f32>, Vec<usize>) {
    let mut queries = Vec::new();
    let mut keys = Vec::new();
    let mut gates = Vec::new();
    let (mut iq, mut hw, mut ik, mut ig) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (p, input) in x.as_chunks::<8>().0.iter().enumerate() {
        let h = norm(input, &w["norm"]);
        let qr = norm(&linear(&h, &w["q_a"]), &w["q_norm"]);
        let mut q = linear(&qr, &w["q_b"]);
        let mut query = Vec::new();
        for head in 0..2 {
            let at = &mut q[head * 8..head * 8 + 8];
            for latent in 0..4 {
                query.push(
                    (0..4)
                        .map(|d| at[d] * w["w_kc"][(head * 4 + d) * 4 + latent])
                        .sum::<f32>(),
                );
            }
            rotate(&mut at[4..], p);
            query.extend_from_slice(&at[4..]);
        }
        queries.push(query);
        let kv = linear(&h, &w["kv_a"]);
        let mut key = norm(&kv[..4], &w["kv_norm"]);
        let mut rope = kv[4..].to_vec();
        rotate(&mut rope, p);
        key.extend(rope);
        keys.push(key);
        gates.push(linear(&h, &w["gate"]));
        let mut q = linear(&qr, &w["indexer.wq_b"]);
        for head in q.as_chunks_mut::<8>().0 {
            rotate(&mut head[..4], p);
        }
        iq.extend(q);
        hw.extend(linear(&h, &w["indexer.weights_proj"]));
        ik.extend(linear(&h, &w["indexer.wk"]));
        ig.extend(linear(&h, &w["indexer.wk_gate"]));
    }
    let kn = w["indexer.k_norm"].clone();
    let args = [
        T::f32(vec![1, n, 2, 8], iq),
        T::f32(vec![1, n, 2], hw),
        T::f32(vec![1, n, 8], ik),
        T::f32(vec![1, n, 8], ig),
        T::f32(vec![4, 8], w["indexer.wk_gate_ape"].clone()),
        T::f32(vec![2, 8], kn),
        T::u32(vec![1, n], (0..n as u32).collect()),
    ];
    let cfg = GroupIndex {
        theta: 20_000_000.0,
        eps: 1e-6,
        ..crate::group_index::csa_config()
    };
    let group_keys = reference_keys(&args, cfg);
    if n == 4096 {
        // Positive scores with gaps above F32 rounding.
        assert!(group_keys.iter().all(|k| k[7] > 0.0));
        assert!(group_keys.windows(2).all(|k| k[1][7] - k[0][7] > 1e-4));
    }
    let mut out = Vec::new();
    let mut picks = Vec::new();
    for p in 0..n {
        picks.extend(reference_pick(&args, &group_keys, cfg, p));
        let selected: Vec<_> = reference_pick(&args, &group_keys, cfg, p)
            .into_iter()
            .filter(|&k| k <= p)
            .collect();
        let mut joined = Vec::new();
        for head in 0..2 {
            let q = &queries[p][head * 8..head * 8 + 8];
            let scores: Vec<f64> = selected
                .iter()
                .map(|&k| {
                    q.iter()
                        .zip(&keys[k])
                        .map(|(&q, &k)| f64::from(q) * f64::from(k))
                        .sum::<f64>()
                        / 8f64.sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let probs: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f64 = probs.iter().sum();
            let context: Vec<f64> = (0..4)
                .map(|d| {
                    selected
                        .iter()
                        .zip(&probs)
                        .map(|(&k, &prob)| f64::from(keys[k][d]) * prob / sum)
                        .sum()
                })
                .collect();
            let gate = 1.0 / (1.0 + (-f64::from(gates[p][head])).exp());
            for d in 0..4 {
                joined.push(
                    ((0..4)
                        .map(|r| context[r] * f64::from(w["w_vc"][(head * 4 + r) * 4 + d]))
                        .sum::<f64>()
                        * gate) as f32,
                );
            }
        }
        out.extend(linear(&joined, &w["o"]));
    }
    (out, picks)
}

// Random MLA contractions with a well-conditioned long sparse selector.
fn separated_weights(g: &Graph, ws: &mut [T]) {
    for (w, t) in g.weights.iter().zip(ws) {
        let name = PathSeg::dotted(&w.path);
        let mut v = t.floats().unwrap().to_vec();
        match name.as_str() {
            "norm" | "q_norm" => v.fill(1.0),
            "indexer.k_norm" => {
                v[..8].fill(1.0);
                v[8..].fill(0.0);
                v[15] = 2.0;
            }
            "q_a" => {
                v.fill(0.0);
                for i in 0..8 {
                    v[i * 8 + i] = 1.0;
                }
            }
            "indexer.wq_b" => {
                v.fill(0.0);
                for h in 0..2 {
                    v[(h * 8 + 7) * 8] = 1.0;
                }
            }
            "indexer.weights_proj" => {
                v.fill(0.0);
                v[0] = 1.0;
                v[8] = 1.0;
            }
            "indexer.wk" => {
                v.fill(0.0);
                v[6 * 8] = 1.0;
                v[7 * 8 + 1] = 1.0;
            }
            "indexer.wk_gate" => v.fill(0.0),
            _ => continue,
        }
        *t = T::f32(t.shape.clone(), v);
    }
}

/// Parameters and inputs for tiny split-attention parity.
pub fn fixture(g: &Graph, n: usize) -> (Vec<T>, Params, Vec<f32>) {
    let mut ws = crate::weights(g, &mut crate::Noise(33));
    if n == 4096 {
        separated_weights(g, &mut ws);
    }
    let params: Params = g
        .weights
        .iter()
        .zip(&ws)
        .map(|(w, t)| (PathSeg::dotted(&w.path), t.floats().unwrap().to_vec()))
        .collect();
    let x: Vec<f32> = (0..n * 8)
        .map(|i| {
            if n == 4096 {
                match i % 8 {
                    0 => 1.0,
                    1 => (i / 8) as f32 / n as f32 - 0.5,
                    d => d as f32 / 8.0,
                }
            } else {
                ((i * 31 % 251) as f32 - 125.0) / 128.0
            }
        })
        .collect();
    (ws, params, x)
}

/// Checks the unchanged split-attention error budget.
pub fn assert_close(got: &[f32], expected: &[f32], pos: usize) {
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 3e-4 * (1.0 + b.abs()),
            "position {pos} offset {i}: {a} vs {b}"
        );
    }
}

/// Selection order is immaterial, but selected tokens must match.
pub fn assert_picks(out: &T, picked: &[usize], n: usize) {
    let actual = out.indices().unwrap();
    for p in 0..n {
        let mut got = actual[p * 2052..(p + 1) * 2052].to_vec();
        let mut want = picked[p * 2052..(p + 1) * 2052].to_vec();
        got.sort_unstable();
        want.sort_unstable();
        if got != want {
            let diff: Vec<_> = got.iter().filter(|v| !want.contains(v)).collect();
            let missing: Vec<_> = want.iter().filter(|v| !got.contains(v)).collect();
            panic!(
                "indexer selection differs at position {p}: extra {diff:?}, missing {missing:?}"
            );
        }
    }
}
