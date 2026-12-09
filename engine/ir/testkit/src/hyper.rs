//! Hyper-connection pre-mix, post inject and head collapse.

use serde::Deserialize;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, Port, TensorType};
use tessera_mem::Tensor as Data;
use tessera_trace::{Act, EntryKind, Model, Norm, Role, Tensor, Vector};

use crate::Noise;

/// One hyper-connection graph with `count` streams.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hyper {
    pub rows: u64,
    pub count: u64,
    pub hidden: u64,
    /// `Rows` is bounded by `rows`, not fixed.
    pub bounded: bool,
    /// The final head collapse, not a block.
    pub head: bool,
}

fn ty(dims: impl IntoIterator<Item = DimExpr>) -> TensorType {
    TensorType::new(dims.into_iter().collect::<Vec<_>>(), DType::F32)
}

fn port(dims: impl IntoIterator<Item = DimExpr>) -> Port {
    Port {
        role: Role::Logits,
        ty: ty(dims),
    }
}

/// Mix weights scaled per branch, plus a base.
fn scaled(m: &Model, mixes: &Tensor, count: u64, branches: u64) -> Tensor {
    let width = branches * count;
    let weight = |name: &str, n: u64| m.weight(&[PathSeg::Field(name.into())], ty([n.into()]));
    let s = Vector::of(weight("scale", branches));
    let b = Vector::of(weight("base", width));
    let flat = vec![Rows.into(), width.into()];
    if branches == 1 {
        return mixes
            .reshape(vec![Rows.into(), count.into(), 1u64.into()])
            .mul_vector(&s)
            .reshape(flat)
            .add_vector(&b);
    }
    let perm = [0u32, 2, 1];
    mixes
        .reshape(vec![Rows.into(), branches.into(), count.into()])
        .permute(&perm)
        .mul_vector(&s)
        .permute(&perm)
        .reshape(flat)
        .add_vector(&b)
}

/// The graph `spec` names.
pub fn hyper(spec: &Hyper) -> Graph {
    let rows = if spec.bounded {
        Dim::bounded(Rows, spec.rows)
    } else {
        Dim::fixed(Rows, spec.rows)
    };
    let m = Model::new(vec![rows, Dim::fixed(Hidden, spec.hidden)]);
    let count = spec.count;
    let streams = port([Rows.into(), count.into(), Hidden.into()]);
    if spec.head {
        let [hyper, mixes] = m.entry(
            EntryKind::Forward,
            [streams, port([Rows.into(), count.into()])],
        );
        let pre = scaled(&m, &mixes, count, 1).act(Act::Sigmoid).shift(0.01);
        return m.finish([(Role::Logits, &hyper.mix(1, &pre))]);
    }
    let [hyper, mixes, y] = m.entry(
        EntryKind::Forward,
        [
            streams,
            port([Rows.into(), (2 * count).into()]),
            port([Rows.into(), Hidden.into()]),
        ],
    );
    let scaled = scaled(&m, &mixes, count, 2);
    let pre = scaled.slice(1, 0u64, count).act(Act::Sigmoid).shift(0.01);
    let post = scaled
        .slice(1, count, count)
        .act(Act::Sigmoid)
        .scale(2.0)
        .shift(0.01);
    let mixed = hyper.mix(1, &pre);
    let y_rows = y
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, count);
    let gains = post
        .reshape(vec![Rows.into(), count.into(), 1u64.into()])
        .expand(2, Hidden);
    let next = hyper.add(&y_rows.mul(&gains));
    m.finish([(Role::Logits, &next), (Role::Logits, &mixed)])
}

/// Full 4-stream mHC block with Sinkhorn, pre-norm, and post-mix.
pub fn mhc_block(r: u64, d: u64, iters: usize) -> Graph {
    let m = Model::new(vec![]);
    let ins = [
        port([r.into(), 4u64.into(), d.into()]),
        port([r.into(), 24u64.into()]),
        port([3u64.into()]),
        port([24u64.into()]),
        port([d.into()]),
        port([r.into(), d.into()]),
    ];
    let [h, p, s, b, g, y] = m.entry(EntryKind::Forward, ins);
    let sc = s
        .slice(0, 0, 1)
        .expand(0, 4)
        .concat(&s.slice(0, 1, 1).expand(0, 4))
        .concat(&s.slice(0, 2, 1).expand(0, 16));
    let sh: Vec<DimExpr> = vec![1u64.into(), 24u64.into()];
    let x = p
        .mul(&sc.reshape(sh.clone()).expand(0, r))
        .add(&b.reshape(sh).expand(0, r));
    let pre = x.slice(1, 0, 4).act(Act::Sigmoid).shift(1e-6);
    let post = x.slice(1, 4, 4).act(Act::Sigmoid).scale(2.0);
    let csh = vec![r.into(), 4u64.into(), 4u64.into()];
    let mut c = x
        .slice(1, 8, 16)
        .reshape(csh)
        .softmax()
        .shift(1e-6)
        .permute(&[0, 2, 1])
        .unit_sum();
    for _ in 1..iters {
        c = c
            .permute(&[0, 2, 1])
            .unit_sum()
            .permute(&[0, 2, 1])
            .unit_sum();
    }
    let normed = h.mix(1, &pre).rms_norm(&Norm::of(g), 1e-6);
    let ye = y
        .reshape(vec![r.into(), 1u64.into(), d.into()])
        .expand(1, 4);
    let pe = post
        .reshape(vec![r.into(), 4u64.into(), 1u64.into()])
        .expand(2, d);
    let next = c.matmul_rows(&h.permute(&[0, 2, 1])).add(&ye.mul(&pe));
    m.finish([(Role::Logits, &normed), (Role::Logits, &next)])
}

/// Standalone 4-stream mHC pre-mix or pre-norm graph.
pub fn mhc_pre(r: u64, d: u64, stride24: bool, norm: bool, share: bool) -> Graph {
    let m = Model::new(vec![]);
    let cols = if stride24 { 24u64 } else { 4u64 };
    let (h, raw, g) = if norm {
        let [h, raw, g] = m.entry(
            EntryKind::Forward,
            [
                port([r.into(), 4u64.into(), d.into()]),
                port([r.into(), cols.into()]),
                port([d.into()]),
            ],
        );
        (h, raw, Some(g))
    } else {
        let [h, raw] = m.entry(
            EntryKind::Forward,
            [
                port([r.into(), 4u64.into(), d.into()]),
                port([r.into(), cols.into()]),
            ],
        );
        (h, raw, None)
    };
    let src = if stride24 { raw.slice(1, 0, 4) } else { raw };
    let pre = src.act(Act::Sigmoid).shift(1e-6);
    let mix = h.mix(1, &pre);
    match (g, share) {
        (Some(g), true) => m.finish([
            (Role::Logits, &mix.rms_norm(&Norm::of(g), 1e-6)),
            (Role::Logits, &mix),
        ]),
        (Some(g), false) => m.finish([(Role::Logits, &mix.rms_norm(&Norm::of(g), 1e-6))]),
        (None, _) => m.finish([(Role::Logits, &mix)]),
    }
}

/// Standard 4-stream mHC block and pre-mix/norm parity cases.
pub fn mhc_cases(bf16: bool) -> Vec<(Graph, Vec<Data>)> {
    let mut rng = Noise(20261209);
    let mut out = Vec::new();
    for &(r, d, it) in &[(1, 64, 20), (7, 2560, 20), (33, 4096, 20), (3, 5120, 5)] {
        let xs = vec![
            rng.scaled(&[r, 4, d], bf16, 0.5),
            rng.scaled(&[r, 24], bf16, 0.5),
            rng.scaled(&[3], bf16, 0.5),
            rng.scaled(&[24], bf16, 0.25),
            rng.scaled(&[d], bf16, 0.8),
            rng.scaled(&[r, d], bf16, 0.5),
        ];
        out.push((mhc_block(r as u64, d as u64, it), xs));
    }
    for (s24, norm) in [(true, false), (false, false), (false, true)] {
        let mut xs = vec![
            rng.scaled(&[19, 4, 2560], bf16, 0.5),
            rng.scaled(&[19, if s24 { 24 } else { 4 }], bf16, 0.5),
        ];
        if norm {
            xs.push(rng.scaled(&[2560], bf16, 0.8));
        }
        out.push((mhc_pre(19, 2560, s24, norm, false), xs));
    }
    out
}
