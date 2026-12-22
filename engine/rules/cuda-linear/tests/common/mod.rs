//! Shared CUDA test platforms, runners, graphs and step helpers.
#![allow(dead_code)]

use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, Op, PathSeg, Row, Stage, TensorType};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::Pins;
use tessera_lower::form::Load as Stored;
use tessera_testkit::graphs::push_node;
use tessera_trace::{Act, EntryKind, Linear, Model, Role};

pub use tessera_rule_cases::testing::linear::*;
use tessera_rule_cases::testing::logits;

/// Value of leading `#define <key> <val>` in `text`, rejecting duplicates.
pub fn prefix_def(text: &str, key: &str) -> Option<String> {
    let mut found = None;
    for line in text.lines().take_while(|l| l.starts_with("#define ")) {
        let p: Vec<_> = line.split_whitespace().collect();
        assert!(p.len() >= 2, "bad define: {line}");
        if p[1] == key {
            assert!(found.is_none(), "dup define {key}: {line}");
            found = Some(p.get(2).copied().unwrap_or("").to_string());
        }
    }
    found
}

pub fn proj_graph(ns: &[u64], k: u64, epi: u8) -> Graph {
    proj_graph_batch(ns, k, None, epi, DType::F32)
}

pub fn proj_graph_batch(ns: &[u64], k: u64, batch: Option<u64>, epi: u8, dt: DType) -> Graph {
    let mut dims = vec![DimExpr::from(Rows)];
    dims.extend(batch.map(DimExpr::from));
    dims.push(k.into());
    let (m, ty) = (
        Model::new(vec![Dim::bounded(Rows, 64)]),
        TensorType::new(dims, dt),
    );
    let [x] = m.entry(EntryKind::Forward, [logits(ty)]);
    let mk = |(i, &n): (usize, &u64)| {
        let nm = if ns.len() == 1 {
            "proj".into()
        } else {
            format!("proj_{i}")
        };
        let wt = TensorType::new(vec![n.into(), k.into()], dt);
        x.matmul(&Linear::of(m.weight(&[PathSeg::Field(nm)], wt)))
    };
    let outs: Vec<_> = ns.iter().enumerate().map(mk).collect();
    let out = outs.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
    let mut g = m.finish([(Role::Logits, &out)]);
    let st: &[Stage] = match epi {
        1 => &[Stage::Scale(0.5), Stage::Act(Act::Silu)],
        2 => &[
            Stage::Scale(0.25),
            Stage::Act(Act::Sigmoid),
            Stage::Scale(2.0),
        ],
        3 => &[Stage::Scale(1.2), Stage::Act(Act::Silu)],
        _ => &[],
    };
    for stage in st.iter().cloned() {
        let prev = g.entries[0].outputs[0].node;
        let ty = g.nodes[prev.0 as usize].ty.clone();
        let id = push_node(&mut g, Op::Row(Row(vec![stage])), vec![prev], ty);
        g.entries[0].outputs[0].node = id;
    }
    g
}

pub fn pin_projs(count: usize, act: &'static dyn Stored, weight: &'static dyn Stored) -> Pins {
    if count == 1 {
        return Pins::all(act).pin("proj", weight);
    }
    (0..count).fold(Pins::all(act), |p, i| p.pin(&format!("proj_{i}"), weight))
}
