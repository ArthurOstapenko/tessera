use crate::cache::Cache;
use crate::cost::Device;
use crate::kernels::{Map, MapStage};
use crate::{Draft, Propose, Rule, T, Term, Tree, Wants, assign, schedule, select};
use std::sync::Arc;
use tessera_graph::{
    DType, Dim, DimName, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Placement, Port, Role,
    Row, Shape, Stage, TensorType,
};

struct TestMap;

impl Propose for TestMap {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let node = tree.node(at);
        let stage = match node.term {
            Term::Stage(Stage::Scale(s)) => MapStage::Scale(s),
            Term::Stage(Stage::Add) => MapStage::Add,
            _ => return None,
        };
        Some(vec![Draft::new(
            Map::plain(vec![stage]),
            node.args.iter().copied(),
            tree.elements(at),
        )])
    }
}

static TEST_RULE: Rule = Rule {
    name: "test_cache_map",
    propose: &TestMap,
    module: "test_rules",
};

fn test_device() -> Device {
    Device::default().adding(&TEST_RULE)
}

fn chain_graph(layers: usize) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(DimName::Rows, 16)]);
    let ty = TensorType {
        dtype: DType::F32,
        shape: Shape(vec![DimName::Rows.into(), 8u64.into()]),
        placement: Placement::Replicated,
    };
    let mut push = |op: Op, args: Vec<NodeId>| -> NodeId {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty: ty.clone(),
            numerics: None,
        });
        id
    };
    let inp = push(Op::Input { entry: 0, port: 0 }, vec![]);
    let mut cur = inp;
    for _ in 0..layers {
        let a = push(Op::Row(Row(vec![Stage::Scale(1.0)])), vec![cur]);
        let b = push(Op::Row(Row(vec![Stage::Add])), vec![a, cur]);
        cur = b;
    }
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![Port {
            role: Role::Tokens,
            ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: cur,
        }],
    });
    g
}

#[test]
fn cache_evicts_by_steps() {
    let g = chain_graph(3);
    let dev = test_device();
    let (s1, s2, s4) = (
        [(DimName::Rows, 1)],
        [(DimName::Rows, 2)],
        [(DimName::Rows, 4)],
    );
    let (p1, _) = Cache::default()
        .wanting_shared(&g, 0, Wants::ALL, &s1, &[], &dev)
        .unwrap();
    let per_plan = p1.steps.len();
    assert!(per_plan > 0);

    // Budget holds at most two plans.
    let mut cache = Cache::bounded(8, per_plan * 2);
    let (a, _) = cache
        .wanting_shared(&g, 0, Wants::ALL, &s1, &[], &dev)
        .unwrap();
    let (a2, _) = cache
        .wanting_shared(&g, 0, Wants::ALL, &s1, &[], &dev)
        .unwrap();
    assert!(Arc::ptr_eq(&a, &a2));
    assert_eq!(cache.hits, 1);

    let (b, _) = cache
        .wanting_shared(&g, 0, Wants::ALL, &s2, &[], &dev)
        .unwrap();
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.total_steps(), per_plan * 2);

    // Touch `s1` so `s2` evicts on `s4`.
    let (a3, _) = cache
        .wanting_shared(&g, 0, Wants::ALL, &s1, &[], &dev)
        .unwrap();
    assert!(Arc::ptr_eq(&a, &a3));
    let (c, _) = cache
        .wanting_shared(&g, 0, Wants::ALL, &s4, &[], &dev)
        .unwrap();
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.total_steps(), per_plan * 2);
    assert!(!Arc::ptr_eq(&b, &c));

    // `s1` stays cached while `s2` re-lowers as a fresh Arc.
    let (a4, _) = cache
        .wanting_shared(&g, 0, Wants::ALL, &s1, &[], &dev)
        .unwrap();
    assert!(Arc::ptr_eq(&a, &a4));
    let (b2, _) = cache
        .wanting_shared(&g, 0, Wants::ALL, &s2, &[], &dev)
        .unwrap();
    assert!(!Arc::ptr_eq(&b, &b2));
}

#[test]
fn assign_skips_multirank_live() {
    let g = chain_graph(3);
    let dev = test_device();
    let mut selected = select(&g, 0, &[(DimName::Rows, 4)], &dev).unwrap();
    for (i, op) in selected.ops.iter_mut().enumerate() {
        op.site = Some(format!("layer.{i}.op"));
    }
    let order = schedule(&selected);

    let single = assign(&selected, &order);
    assert!(!single.layer_live.is_empty());
    for (_, spans) in &single.layer_live {
        assert_eq!(spans.capacity(), spans.len());
    }

    selected.ranks = 6;
    let ranked = assign(&selected, &order);
    assert!(ranked.layer_live.is_empty());
}
