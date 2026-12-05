//! Hyper-connection pre-mix, post inject and head collapse.

use serde::Deserialize;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, Port, TensorType};
use tessera_trace::{Act, EntryKind, Model, Role, Tensor, Vector};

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
