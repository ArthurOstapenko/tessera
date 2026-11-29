//! Per-way zone fitness checks for mixed CPU/GPU rules.

use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{
    DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Placement, Port, Role, Row,
    Shape, Stage, TensorType,
};
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::rule::ProposeFn;
use tessera_lower::{
    ByBackend, Cluster, Device, Draft, Kernel, Launch, Limits, Link, Load, Needs, Platform, Rule,
    Source, Step, T, Term, Tree, Zone, ZoneKind, lower,
};
use tessera_sim::Tag;

#[derive(Clone, Copy, Debug)]
struct FixedGpu {
    heavy: bool,
}

impl Kernel for FixedGpu {
    fn name(&self) -> &'static str {
        if self.heavy {
            "heavy_gpu_only"
        } else {
            "fixed_gpu_only"
        }
    }

    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::default(),
            entry: self.name(),
        }
    }

    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }

    fn needs(&self) -> Needs {
        Needs::text()
    }

    fn guess(&self) -> f64 {
        if self.heavy { 0.0 } else { 1e-9 }
    }

    fn load(&self, len: usize) -> Option<Load> {
        self.heavy.then(|| Load {
            threads: len,
            group: 256,
            trips: 1.0,
            reads: vec![512e6],
            written: (len * 4) as f64,
            ..Load::default()
        })
    }
}

fn propose_mixed(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if !matches!(node.term, Term::Stage(Stage::Softmax)) {
        return None;
    }
    let len = tree.elements(at);
    let x = node.args[0];
    Some(vec![
        Draft::new(Map::plain(vec![MapStage::Scale(1.0)]), [x], len).choice(0),
        Draft::new(FixedGpu { heavy: false }, [x], len).choice(1),
    ])
}

fn propose_heavy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if !matches!(node.term, Term::Stage(Stage::Softmax)) {
        return None;
    }
    let len = tree.elements(at);
    let x = node.args[0];
    Some(vec![Draft::new(FixedGpu { heavy: true }, [x], len)])
}

fn softmax_graph(dims: Vec<Dim>) -> Graph {
    let mut g = Graph::new(dims);
    let ty = TensorType {
        dtype: DType::F32,
        shape: Shape(vec![Rows.into(), 16u64.into()]),
        placement: Placement::Replicated,
    };
    let x = NodeId(0);
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: ty.clone(),
        numerics: None,
    });
    let out = NodeId(1);
    g.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Softmax])),
        args: vec![x],
        ty: ty.clone(),
        numerics: None,
    });
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: ty.clone(),
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

fn gb10_platform() -> Platform {
    Platform {
        backend: "cuda".into(),
        name: "NVIDIA GB10".into(),
        ..Platform::assumed(Limits::assumed())
    }
}

#[test]
fn cpu_keeps_made() {
    let g = softmax_graph(vec![Dim::bounded(Rows, 8)]);
    let rule = Rule::made("mixed_ways", "way_zone_test", propose_mixed as ProposeFn);
    let cpu = Device::default().zoned(Cluster::cpu("cpu")).adding(rule);
    let plan = lower(&g, 0, &[(Rows, 4)], &cpu).unwrap();
    assert_eq!(plan.steps.len(), 1);
    assert_eq!(plan.steps[0].kernel.name(), "map");
    let favored = lower(&g, 0, &[(Rows, 4)], &cpu.favoring("mixed_ways")).unwrap();
    assert_eq!(favored.steps[0].kernel.name(), "map");
}

#[test]
fn gpu_zones_match() {
    let g = softmax_graph(vec![Dim::bounded(Seqs, 30), Dim::bounded(Rows, 240)]);
    let rule = Rule::made("heavy_gpu", "way_zone_test", propose_heavy as ProposeFn);
    let dev = Device::default()
        .on(gb10_platform())
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .adding(rule);
    let len = 240 * 16;
    let heavy = FixedGpu { heavy: true };
    assert_eq!(
        dev.seconds_in(0, &heavy, len, false),
        dev.seconds_in(1, &heavy, len, false),
        "peer GPU zones must use the same cost model as zone 0"
    );
    let plan = lower(&g, 0, &[(Seqs, 30), (Rows, 240)], &dev).unwrap();
    assert!(!plan.zoned());
    assert!(plan.zones.iter().all(|&z| z == 0));
}

#[test]
fn ranked_plans_one_zone() {
    let g = softmax_graph(vec![Dim::bounded(Seqs, 30), Dim::bounded(Rows, 240)]);
    let rule = Rule::made("heavy_gpu", "way_zone_test", propose_heavy as ProposeFn);
    let ranked_mesh = Device::default()
        .on(gb10_platform())
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .ranked(vec![0, 1])
        .adding(rule);
    let plan = lower(&g, 0, &[(Seqs, 30), (Rows, 240)], &ranked_mesh).unwrap();
    assert!(!plan.zoned());
    assert!(plan.zones.iter().all(|&z| z == 0));

    // Zero-latency host links still stay on zone 0.
    let mut mixed = Cluster::one("gpu");
    let host = mixed.add(Zone {
        name: "host".into(),
        kind: ZoneKind::Cpu,
        parent: None,
    });
    for (from, to) in [(0, host), (host, 0)] {
        mixed.links.push(Link {
            from,
            to,
            latency: 0.0,
            rate: 1e12,
            tag: Tag::Assumed,
        });
    }
    let mix_rule = Rule::made("mixed_ways", "way_zone_test", propose_mixed as ProposeFn);
    let ranked_mixed = Device::default()
        .on(gb10_platform())
        .zoned(mixed)
        .ranked(vec![0, 1])
        .adding(mix_rule);
    let plan = lower(&g, 0, &[(Seqs, 30), (Rows, 240)], &ranked_mixed).unwrap();
    assert!(!plan.zoned());
    assert!(plan.zones.iter().all(|&z| z == 0));
}
