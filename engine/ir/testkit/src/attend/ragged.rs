//! Ragged attention over kept or given keys.

use serde::Deserialize;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName, Graph, Mask, PathSeg, TensorType};
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Weights};

const REL_DIM: DimName = DimName::named("RelDim");
const REL_WIN: DimName = DimName::named("RelWin");
const DOUBLE_HEAD: DimName = DimName::named("DoubleHead");

/// The shape of the sink input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sinks {
    PerHead,
    PerRow,
}

/// A relative bias over a window of keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Relative {
    Given(u64),
    /// A weight projects 16 features to the window.
    Projected(u64),
}

/// An input that scales the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutGate {
    Plain,
    /// The sigmoid of the upper half of a double-width input.
    SlicedSigmoid,
}

fn one() -> u64 {
    1
}

/// Attention where each row names its slot and position.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ragged {
    pub seqs: u64,
    pub context: u64,
    pub max_rows: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub mask: Mask,
    /// Appends each row to kept keys and values.
    pub kept: bool,
    /// Query rows for each unit of `Rows`.
    #[serde(default = "one")]
    pub rows_scale: u64,
    #[serde(default)]
    pub sinks: Option<Sinks>,
    #[serde(default)]
    pub relative: Option<Relative>,
    #[serde(default)]
    pub gate: Option<OutGate>,
    /// Key ids that each row lists.
    #[serde(default)]
    pub picks: Option<u64>,
}

fn port(role: Role, shape: Vec<DimExpr>, dtype: DType) -> Port {
    let ty = TensorType::new(shape, dtype);
    Port { role, ty }
}

fn floats(shape: Vec<DimExpr>) -> Port {
    port(Role::Tokens, shape, DType::F32)
}

/// The graph `spec` names.
pub fn ragged(spec: &Ragged) -> Graph {
    let mut dims = vec![
        Dim::fixed(Seqs, spec.seqs),
        Dim::bounded(Context, spec.context),
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(Heads, spec.heads),
        Dim::fixed(KvHeads, spec.kv_heads),
        Dim::fixed(HeadDim, spec.head_dim),
    ];
    match spec.relative {
        Some(Relative::Given(window)) => dims.push(Dim::fixed(REL_WIN, window)),
        Some(Relative::Projected(window)) => {
            dims.extend([Dim::fixed(REL_WIN, window), Dim::fixed(REL_DIM, 16)]);
        }
        None => {}
    }
    if spec.gate == Some(OutGate::SlicedSigmoid) {
        dims.push(Dim::fixed(DOUBLE_HEAD, spec.head_dim * 2));
    }
    if let Some(picks) = spec.picks {
        dims.push(Dim::fixed(Picks, picks));
    }
    let m = Model::new(dims);
    let rows: DimExpr = match spec.rows_scale {
        1 => Rows.into(),
        scale => Rows * scale,
    };
    let by_row = |rest: &[DimName]| {
        let mut shape = vec![rows.clone()];
        shape.extend(rest.iter().map(|&d| DimExpr::from(d)));
        shape
    };
    let whole = [Seqs, Context, KvHeads, HeadDim];
    let kept = spec.kept.then(|| {
        let ty = TensorType::new(whole, DType::F32);
        (m.kept(ty.clone()), m.kept(ty))
    });
    let proj = matches!(spec.relative, Some(Relative::Projected(_))).then(|| {
        let mut path = vec![PathSeg::Field("rel_proj".into())];
        Linear::declare(&m, &mut path, &[REL_DIM.into(), REL_WIN.into()])
    });
    let kv = if spec.kept {
        by_row(&[KvHeads, HeadDim])
    } else {
        whole.map(DimExpr::from).to_vec()
    };
    let mut ports = vec![
        floats(by_row(&[Heads, HeadDim])),
        floats(kv.clone()),
        floats(kv),
        port(Role::Slots, by_row(&[]), DType::U32),
        port(Role::Positions, by_row(&[]), DType::U32),
    ];
    match spec.sinks {
        Some(Sinks::PerHead) => ports.push(floats(vec![Heads.into()])),
        Some(Sinks::PerRow) => ports.push(floats(by_row(&[Heads]))),
        None => {}
    }
    match spec.relative {
        Some(Relative::Given(_)) => ports.push(floats(by_row(&[Heads, REL_WIN]))),
        Some(Relative::Projected(_)) => ports.push(floats(by_row(&[Heads, REL_DIM]))),
        None => {}
    }
    match spec.gate {
        Some(OutGate::Plain) => ports.push(floats(by_row(&[Heads, HeadDim]))),
        Some(OutGate::SlicedSigmoid) => ports.push(floats(by_row(&[Heads, DOUBLE_HEAD]))),
        None => {}
    }
    if spec.picks.is_some() {
        ports.push(port(Role::Picks, by_row(&[Picks]), DType::U32));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let mut extra = ins[5..].iter();
    let mut next = || extra.next().expect("a port for each option");
    let by = [&ins[3], &ins[4]];
    let (k, v) = match &kept {
        Some((keys, values)) => (ins[1].append(keys, by), ins[2].append(values, by)),
        None => (ins[1].clone(), ins[2].clone()),
    };
    let sink = spec.sinks.map(|_| next());
    let relative = spec.relative.map(|_| match (next(), &proj) {
        (x, Some(p)) => x.matmul(p),
        (x, None) => x.clone(),
    });
    let gate = spec.gate.map(|kind| match kind {
        OutGate::Plain => next().clone(),
        OutGate::SlicedSigmoid => next()
            .slice(2, spec.head_dim, spec.head_dim)
            .act(Act::Sigmoid),
    });
    let ids = spec.picks.map(|_| next());
    let (scale, qkv) = ((spec.head_dim as f32).sqrt().recip(), [&ins[0], &k, &v]);
    let mut out = if sink.is_some() || relative.is_some() {
        m.attend_rows_biased(spec.mask, scale, qkv, by, ids, [sink, relative.as_ref()])
    } else {
        m.attend_rows(spec.mask, scale, qkv, by, ids)
    };
    if let Some(gate) = &gate {
        out = out.mul(gate);
    }
    m.finish([(Role::Logits, &out)])
}
