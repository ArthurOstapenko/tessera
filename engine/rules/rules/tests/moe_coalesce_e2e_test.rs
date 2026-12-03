use tessera_graph::{
    Composite, DType, Dim, DimExpr, DimName::*, Entry, EntryKind, Graph, Node, NodeId, Numerics,
    Op, Output, Placement, Port, Region, Role, Row, Shape, Stage, TensorType, View,
    coalesce_moe_sums, verify,
};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cluster, Device, Pins, Site, lower};
use tessera_rules as _;
use tessera_run::{Loopback, testing::host};

fn node(
    op: Op,
    args: &[u32],
    shape: &[DimExpr],
    placement: Placement,
    numerics: Option<Numerics>,
) -> Node {
    Node {
        op,
        args: args.iter().copied().map(NodeId).collect(),
        ty: TensorType {
            shape: Shape(shape.to_vec()),
            dtype: DType::F32,
            placement,
        },
        numerics,
    }
}

fn router_pin_graph() -> Graph {
    let sh_a = [DimExpr::Dim(Rows), DimExpr::Dim(Hidden)];
    let sh_b = [DimExpr::Dim(Rows), DimExpr::Const(2), DimExpr::Const(2)];
    let sum = || Op::Row(Row(vec![Stage::AllReduce]));
    let num = || Some(Numerics::default());
    let nodes = vec![
        node(
            Op::Input { entry: 0, port: 0 },
            &[],
            &sh_a,
            Placement::Partial,
            None,
        ),
        node(
            Op::Input { entry: 0, port: 1 },
            &[],
            &sh_b,
            Placement::Partial,
            None,
        ),
        node(sum(), &[0], &sh_a, Placement::Replicated, num()),
        node(sum(), &[1], &sh_b, Placement::Replicated, num()),
        node(
            Op::View(View::Reshape(Shape(sh_a.to_vec()))),
            &[3],
            &sh_a,
            Placement::Replicated,
            None,
        ),
        node(
            Op::Row(Row(vec![Stage::Add])),
            &[2, 4],
            &sh_a,
            Placement::Replicated,
            None,
        ),
    ];
    let inputs = [nodes[0].ty.clone(), nodes[1].ty.clone()]
        .into_iter()
        .map(|ty| Port {
            role: Role::Logits,
            ty,
        })
        .collect();
    Graph {
        version: tessera_graph::VERSION,
        dims: vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 4)],
        weights: vec![],
        kept: vec![],
        nodes,
        entries: vec![Entry {
            kind: EntryKind::Forward,
            inputs,
            outputs: vec![Output {
                role: Role::Logits,
                node: NodeId(5),
            }],
        }],
        regions: vec![Region {
            kind: Composite::Moe,
            start: NodeId(2),
            end: NodeId(6),
            inputs: vec![NodeId(0), NodeId(1)],
            outputs: vec![NodeId(5)],
        }],
    }
}

#[test]
fn router_pin_loopback() {
    let g = router_pin_graph().wired(DType::F32);
    let c = coalesce_moe_sums(&g, 2);
    verify(&c).unwrap();
    let settings = host();
    let pins = Pins::all(F32_FORM)
        .activations(F32_FORM)
        .outputs(F32_FORM)
        .site(Site::Router, BF16_FORM);
    let dev = Device::guess(&settings)
        .pinned(pins)
        .zoned(Cluster::two("a", "b"))
        .ranked(vec![0, 1]);
    let x = Tensor::f32(vec![2, 4], vec![1.0 + 1.0 / 512.0; 8]);
    let y = Tensor::f32(vec![2, 2, 2], vec![-1.0; 8]);
    let eval = |gr: &Graph| {
        let plans = [0, 1].map(|r| lower(gr, 0, &[], &dev.clone().as_rank(r)).unwrap());
        let mut lb = Loopback::open(&plans, &settings).unwrap();
        lb.run(&[x.view(), y.view()]).unwrap()[0]
            .view()
            .to_f32()
            .unwrap()
    };
    let a = eval(&g);
    let b = eval(&c);
    assert_eq!(a, b);
    assert_eq!(b, vec![1.0 / 256.0; 8]);
}
