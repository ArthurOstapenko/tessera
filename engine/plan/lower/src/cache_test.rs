use crate::assign::scratch_bytes;
use crate::cache::Cache;
use crate::cost::Device;
use crate::kernels::{Map, MapStage};
use crate::{Draft, Propose, Rule, T, Term, Tree, Wants, assign, schedule, select};
use std::sync::Arc;
use tessera_graph::{
    DType, Dim, DimName, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Row, Stage,
    TensorType,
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
    let ty = TensorType::new(vec![DimName::Rows.into(), 8u64.into()], DType::F32);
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
        cur = push(Op::Row(Row(vec![Stage::Add])), vec![a, cur]);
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
    let rows = |n| [(DimName::Rows, n)];
    let get = |cache: &mut Cache, n| {
        let (plan, _) = cache
            .wanting_shared(&g, 0, Wants::ALL, &rows(n), &[], &dev)
            .unwrap();
        plan
    };
    let per_plan = get(&mut Cache::default(), 1).steps.len();
    assert!(per_plan > 0);

    // Budget holds at most two plans.
    let mut cache = Cache::bounded(8, per_plan * 2);
    let a = get(&mut cache, 1);
    assert!(Arc::ptr_eq(&a, &get(&mut cache, 1)));
    assert_eq!(cache.hits, 1);

    let b = get(&mut cache, 2);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.total_steps(), per_plan * 2);

    // Touch rows 1 so rows 2 evicts on rows 4.
    assert!(Arc::ptr_eq(&a, &get(&mut cache, 1)));
    let c = get(&mut cache, 4);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.total_steps(), per_plan * 2);
    assert!(!Arc::ptr_eq(&b, &c));

    // Rows 1 stays cached. Rows 2 lowers again.
    assert!(Arc::ptr_eq(&a, &get(&mut cache, 1)));
    assert!(!Arc::ptr_eq(&b, &get(&mut cache, 2)));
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
    assert_eq!(scratch_bytes(&selected, &order), ranked.scratch());
}
