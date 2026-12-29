//! Shared group-index fixtures and an independent mathematical reference.

use crate::graphs::{GroupStep, group_step};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimName, EntryKind::Step, Graph, GroupIndex, Port, Role, TensorType, verify,
};
use tessera_mem::Tensor;
use tessera_trace::Model;

/// Seeded F32 tensor for group-index fixtures.
pub fn f32t(shape: &[usize], mut s: u64) -> Tensor {
    let n: usize = shape.iter().product();
    let xs = (0..n).map(|_| {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 0.5
    });
    Tensor::f32(shape.to_vec(), xs.collect())
}

/// One-dimensional row IDs.
pub fn u32t(v: Vec<u32>) -> Tensor {
    Tensor::u32(vec![v.len()], v)
}

/// Complete-block selection with biased LayerNorm and leading RoPE.
pub fn csa_config() -> GroupIndex {
    GroupIndex {
        ratio: 4,
        rope: 4,
        theta: 10_000.0,
        eps: 1e-5,
        group_topk: 512,
        candidate_topk: 2052,
        layer_norm: true,
        rope_leading: true,
        include_complete_cur: true,
        raw_state: None,
        group_cache: None,
        tree: false,
    }
}

// Independent f64 pooling, normalization, rotation, and stable ranking.
pub fn reference_keys(a: &[Tensor; 7], cfg: GroupIndex) -> Vec<Vec<f64>> {
    let dim = 8;
    let kv = a[2].floats().unwrap();
    let kg = a[3].floats().unwrap();
    let ape = a[4].floats().unwrap();
    let kn = a[5].floats().unwrap();
    (0..a[0].shape[1] / 4)
        .map(|g| {
            let mut key: Vec<f64> = (0..dim)
                .map(|d| {
                    let weights: Vec<f64> = (0..4)
                        .map(|j| {
                            (f64::from(kg[(4 * g + j) * dim + d]) + f64::from(ape[j * dim + d]))
                                .exp()
                        })
                        .collect();
                    (0..4)
                        .map(|j| weights[j] * f64::from(kv[(4 * g + j) * dim + d]))
                        .sum::<f64>()
                        / weights.iter().sum::<f64>()
                })
                .collect();
            let mean = if cfg.layer_norm {
                key.iter().sum::<f64>() / dim as f64
            } else {
                0.0
            };
            let variance = key.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / dim as f64;
            for d in 0..dim {
                key[d] = (key[d] - mean) / (variance + f64::from(cfg.eps)).sqrt()
                    * f64::from(kn[d])
                    + if cfg.layer_norm {
                        f64::from(kn[dim + d])
                    } else {
                        0.0
                    };
            }
            let start = if cfg.rope_leading {
                0
            } else {
                dim - cfg.rope as usize
            };
            for pair in 0..cfg.rope as usize / 2 {
                let angle = (4 * g) as f64
                    * f64::from(cfg.theta).powf(-((2 * pair) as f64) / f64::from(cfg.rope));
                let (sn, cs) = angle.sin_cos();
                let d = start + 2 * pair;
                (key[d], key[d + 1]) =
                    (key[d] * cs - key[d + 1] * sn, key[d + 1] * cs + key[d] * sn);
            }
            key
        })
        .collect()
}

/// Stable selection from independent reference keys.
pub fn reference_pick(
    a: &[Tensor; 7],
    keys: &[Vec<f64>],
    cfg: GroupIndex,
    pos: usize,
) -> Vec<usize> {
    let q = a[0].floats().unwrap();
    let hw = a[1].floats().unwrap();
    let complete = if cfg.include_complete_cur {
        (pos + 1) / 4
    } else {
        pos / 4
    };
    let dense = if cfg.include_complete_cur {
        complete <= cfg.group_topk as usize
    } else {
        complete < cfg.group_topk as usize
    };
    let mut groups: Vec<_> = (0..complete).collect();
    if !dense {
        let score = |g: usize| {
            (0..2)
                .map(|h| {
                    let dot = (0..8)
                        .map(|d| f64::from(q[pos * 16 + h * 8 + d]) * keys[g][d])
                        .sum::<f64>();
                    dot.max(0.0) * f64::from(hw[pos * 2 + h])
                })
                .sum::<f64>()
        };
        let scores: Vec<_> = groups.iter().map(|&g| score(g)).collect();
        groups.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        groups.truncate(cfg.group_topk as usize - usize::from(!cfg.include_complete_cur));
    }
    let mut out: Vec<usize> = groups.into_iter().flat_map(|g| g * 4..g * 4 + 4).collect();
    let tail_end = if cfg.include_complete_cur {
        pos + 1
    } else {
        pos / 4 * 4 + 4
    };
    if !cfg.include_complete_cur || !(pos + 1).is_multiple_of(4) {
        out.extend(pos / 4 * 4..tail_end);
    }
    out.resize(cfg.candidate_topk as usize, u32::MAX as usize);
    out
}

/// Deterministic keys and separated large-context score ordering.
pub fn csa_inputs(n: usize, cfg: GroupIndex, ties: bool) -> [Tensor; 7] {
    [
        if n > 16 {
            let mut q = vec![0.0; n * 16];
            for row in q.as_chunks_mut::<16>().0 {
                row[7] = 1.0;
            }
            Tensor::f32(vec![1, n, 2, 8], q)
        } else {
            f32t(&[1, n, 2, 8], 15)
        },
        if ties {
            Tensor::f32(vec![1, n, 2], vec![0.0; n * 2])
        } else if n > 16 {
            Tensor::f32(vec![1, n, 2], vec![1.0; n * 2])
        } else {
            f32t(&[1, n, 2], 17)
        },
        f32t(&[1, n, 8], 19),
        f32t(&[1, n, 8], 23),
        f32t(&[4, 8], 29),
        f32t(if cfg.layer_norm { &[2, 8] } else { &[8] }, 31),
        Tensor::u32(vec![1, n], (0..n as u32).collect()),
    ]
}

/// Whole or ragged complete-block indexer graph.
fn csa_graph(whole: bool) -> Graph {
    use tessera_graph::{DType, DimExpr, Op, TensorType};
    let mut g = group_step(&GroupStep {
        heads: 2,
        dim: 8,
        seqs: 1,
        max_rows: 4096,
        context: 4096,
        ratio: 4,
        rope: 4,
        group_topk: 512,
        cand_topk: 2052,
    });
    let norm = TensorType::new(vec![DimExpr::Const(2), DimExpr::Const(8)], DType::F32);
    g.entries[0].inputs[5].ty = norm.clone();
    for node in &mut g.nodes {
        match &mut node.op {
            Op::Input { port: 5, .. } => node.ty = norm.clone(),
            Op::GroupIndex(cfg) => {
                node.numerics = Some(Default::default());
                cfg.layer_norm = true;
                cfg.rope_leading = true;
                cfg.include_complete_cur = true;
            }
            _ => {}
        }
    }
    if whole {
        for port in [0, 1, 2, 3, 7] {
            g.entries[0].inputs[port].ty.shape.0.insert(0, 1u64.into());
        }
        for node in &mut g.nodes {
            match &mut node.op {
                Op::Input { port, .. } => node.ty = g.entries[0].inputs[*port as usize].ty.clone(),
                Op::GroupIndex(cfg) => {
                    cfg.raw_state = None;
                    cfg.group_cache = None;
                    node.args.remove(6);
                    node.ty.shape.0.insert(0, 1u64.into());
                }
                _ => {}
            }
        }
        g.kept.clear();
    }
    tessera_graph::verify(&g).unwrap();
    g
}

/// Indexer plus Append, so Context grows with positions.
pub fn growing_graph(cfg: GroupIndex) -> Graph {
    let [h, d, r, rw, gw] = ["H", "D", "R", "RW", "GW"].map(DimName::named);
    let m = Model::new(vec![
        Dim::bounded(Rows, 1),
        Dim::bounded(Context, 16),
        Dim::fixed(Seqs, 1),
        Dim::fixed(h, 2),
        Dim::fixed(d, 8),
        Dim::fixed(r, 4),
        Dim::fixed(rw, 16),
        Dim::fixed(gw, 2),
    ]);
    let pt = |dims: &[DimName], dtype| Port {
        role: Role::Tokens,
        ty: TensorType::new(
            dims.iter().copied().map(Into::into).collect::<Vec<_>>(),
            dtype,
        ),
    };
    let raw = m.kept(TensorType::new([Seqs, r, rw], DType::F32));
    let cache = m.kept(TensorType::new([Seqs, Context, gw], DType::F32));
    let appended = m.kept(TensorType::new([Seqs, Context, d], DType::F32));
    let e = m.entry(
        Step,
        [
            pt(&[Rows, h, d], DType::F32),
            pt(&[Rows, h], DType::F32),
            pt(&[Rows, d], DType::F32),
            pt(&[Rows, d], DType::F32),
            pt(&[r, d], DType::F32),
            pt(&[h, d], DType::F32),
            pt(&[Rows], DType::U32),
            pt(&[Rows], DType::U32),
        ],
    );
    let ids = m.group_index_rows(
        cfg,
        std::array::from_fn(|i| &e[i]),
        [&e[6], &e[7]],
        [&raw, &cache],
    );
    let appended = e[2].append(&appended, [&e[6], &e[7]]);
    let g = m.finish([(Role::Logits, &ids), (Role::Tokens, &appended)]);
    verify(&g).unwrap();
    g
}

/// One query/key row and the shared pooling weights.
pub fn csa_row(a: &[Tensor; 7], pos: usize) -> [Tensor; 8] {
    let row = |i: usize, shape: Vec<usize>, width: usize| {
        Tensor::f32(
            shape,
            a[i].floats().unwrap()[pos * width..(pos + 1) * width].to_vec(),
        )
    };
    [
        row(0, vec![1, 2, 8], 16),
        row(1, vec![1, 2], 2),
        row(2, vec![1, 8], 8),
        row(3, vec![1, 8], 8),
        a[4].clone(),
        a[5].clone(),
        u32t(vec![0]),
        u32t(vec![pos as u32]),
    ]
}

/// Head-wise projections read through permutation and batched matmul.
fn head_graph() -> Graph {
    use tessera_graph::DimName::{Ffn, HeadDim, Heads, Hidden};
    use tessera_graph::PathSeg;
    let m = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 4),
        Dim::fixed(Ffn, 8),
        Dim::fixed(Heads, 4),
        Dim::fixed(HeadDim, 2),
    ]);
    let weight = |i, dims: &[DimName]| {
        m.weight(
            &[PathSeg::Index(i)],
            TensorType::new(
                dims.iter().copied().map(Into::into).collect::<Vec<_>>(),
                DType::F32,
            ),
        )
    };
    let up = weight(0, &[Ffn, Hidden]);
    let down = weight(1, &[Hidden, Ffn]);
    let per_head = weight(2, &[Heads, HeadDim, HeadDim]);
    let [x] = m.entry(
        Step,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        }],
    );
    let q = x
        .matmul_rows(&up)
        .reshape([Rows, Heads, HeadDim])
        .permute(&[1, 0, 2]);
    let y = q
        .matmul_rows(&per_head.permute(&[0, 2, 1]))
        .permute(&[1, 0, 2])
        .reshape([Rows, Ffn])
        .matmul_rows(&down);
    let out = x.add(&y);
    m.finish([(Role::Logits, &out)])
}

/// Compares whole and row execution with the mathematical reference.
pub fn check_csa(
    n: usize,
    cfg: GroupIndex,
    ties: bool,
    forward: impl Fn([&Tensor; 7]) -> Tensor,
    step: impl Fn([&Tensor; 8], &mut [f32], &mut [f32]) -> Tensor,
) {
    let a = csa_inputs(n, cfg, ties);
    let keys = reference_keys(&a, cfg);
    let got = forward(std::array::from_fn(|i| &a[i])).indices().unwrap();
    let width = cfg.candidate_topk as usize;
    let mut raw = vec![0.0; 4 * 2 * 8];
    let mut cache = vec![0.0; n * 2];
    for pos in 0..n {
        let expected = reference_pick(&a, &keys, cfg, pos);
        assert_eq!(
            &got[pos * width..(pos + 1) * width],
            expected,
            "forward pos {pos}"
        );
        let inputs = csa_row(&a, pos);
        let step = step(std::array::from_fn(|i| &inputs[i]), &mut raw, &mut cache)
            .indices()
            .unwrap();
        assert_eq!(step, expected, "decode pos {pos}");
        if pos % 4 == 3 {
            for d in 0..8 {
                let want = keys[pos / 4][d];
                assert!(
                    (f64::from(cache[pos / 4 * 8 + d]) - want).abs() < 2e-5,
                    "pooled pos {pos} dim {d}"
                );
            }
        }
        if cfg.include_complete_cur && cfg.group_topk == 512 {
            let count = expected.iter().filter(|&&v| v != u32::MAX as usize).count();
            match pos {
                2050 | 2054 => assert_eq!(count, 2051),
                2051 | 2055 => assert_eq!(count, 2048),
                _ => {}
            }
            assert!(expected.iter().all(|&v| v <= pos || v == u32::MAX as usize));
        }
    }
}

/// Checks head projection splitting without partitioning indexer outputs.
pub fn check_shards(shard: impl Fn(&Graph) -> Graph) {
    let projected = shard(&head_graph());
    assert_eq!(
        projected.weights[2].ty.placement,
        tessera_graph::Placement::split(0)
    );
    let indexed = shard(&csa_graph(false));
    assert!(
        indexed
            .nodes
            .iter()
            .all(|n| n.ty.placement == tessera_graph::Placement::Replicated)
    );
    verify(&projected).unwrap();
    verify(&indexed).unwrap();
}

/// Whole-sequence and boundary-crossing ragged input batches.
pub fn csa_batches(whole: bool) -> (Graph, Vec<[Tensor; 8]>) {
    let a = csa_inputs(4096, csa_config(), false);
    let ends: &[usize] = if whole {
        &[16, 2055, 2056, 4096]
    } else {
        &[16, 2050, 2051, 2052, 2053, 2054, 2055, 2056, 4096]
    };
    let mut start = 0;
    let mut batches = Vec::new();
    for &end in ends {
        let n = end - start;
        let row = |i: usize, width: usize, tail: &[usize]| {
            let mut shape = if whole { vec![1, n] } else { vec![n] };
            shape.extend_from_slice(tail);
            Tensor::f32(
                shape,
                a[i].floats().unwrap()[start * width..end * width].to_vec(),
            )
        };
        batches.push([
            row(0, 16, &[2, 8]),
            row(1, 2, &[2]),
            row(2, 8, &[8]),
            row(3, 8, &[8]),
            a[4].clone(),
            a[5].clone(),
            Tensor::u32(vec![n], vec![0; n]),
            Tensor::u32(
                if whole { vec![1, n] } else { vec![n] },
                (start as u32..end as u32).collect(),
            ),
        ]);
        if !whole {
            start = end;
        }
    }
    (csa_graph(whole), batches)
}
