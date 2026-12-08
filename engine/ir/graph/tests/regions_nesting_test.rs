use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{
    Composite, DType, Dim, Entry, EntryKind, ErrorKind, Graph, Node, NodeId, Op, Output, Port,
    Region, Role, Row, Stage, TensorType, verify,
};

fn chain_graph(n: usize) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 8), Dim::fixed(Hidden, 4)]);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: ty.clone(),
        }],
        outputs: vec![],
    });
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: ty.clone(),
        numerics: None,
    });
    for i in 1..n {
        let prev = NodeId((i - 1) as u32);
        g.nodes.push(Node {
            op: Op::Row(Row(vec![Stage::Add])),
            args: vec![prev, prev],
            ty: ty.clone(),
            numerics: None,
        });
    }
    g
}

fn region(g: &Graph, kind: Composite, start: u32, end: u32, out: u32) -> Region {
    let (start, end) = (NodeId(start), NodeId(end));
    Region {
        kind,
        start,
        end,
        inputs: g.reads(start, end),
        outputs: vec![NodeId(out)],
        named: None,
    }
}

#[test]
fn region_nesting_edges() {
    let mut g = chain_graph(12);
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: NodeId(11),
    });
    // Valid nested regions given in unsorted order.
    g.regions = vec![
        region(&g, Composite::Mlp, 5, 9, 8),
        region(&g, Composite::Layer, 1, 9, 8),
        region(&g, Composite::Attention, 1, 5, 4),
    ];
    verify(&g).unwrap();

    // Unlisted non-calib entry output inside a region leaks.
    let mut leak_entry = g.clone();
    leak_entry.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: NodeId(3),
    });
    assert_eq!(
        verify(&leak_entry).unwrap_err().error.kind,
        ErrorKind::Region
    );

    // Partial overlap in reverse order fails nesting check.
    let mut overlap = chain_graph(12);
    overlap.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: NodeId(11),
    });
    overlap.regions = vec![
        region(&overlap, Composite::Mlp, 4, 8, 7),
        region(&overlap, Composite::Attention, 2, 6, 5),
    ];
    assert_eq!(verify(&overlap).unwrap_err().error.kind, ErrorKind::Region);

    // Duplicate span fails nesting check.
    let mut dup = g.clone();
    dup.regions.push(region(&dup, Composite::Mlp, 5, 9, 8));
    assert_eq!(verify(&dup).unwrap_err().error.kind, ErrorKind::Region);
}
