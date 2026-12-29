use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, DimName::*, Entry, EntryKind, Graph, Node, NodeId,
    Numerics, Op, Output, Parts, PathSeg, Placement, Port, Region, Role, Row, Shape, Stage,
    TensorType, View, Weight, verify,
};
use tessera_graph_passes::{MoeShard, coalesce_moe_sums, own_rows, shard, shard_mode};
use tessera_interp::{Tensor, run, run_ranks};

fn sum() -> Op {
    Op::Row(Row(vec![Stage::AllReduce]))
}

fn sum_count(g: &Graph) -> usize {
    g.nodes.iter().filter(|n| n.op == sum()).count()
}

fn first_sum(g: &Graph) -> u32 {
    g.nodes.iter().position(|n| n.op == sum()).unwrap() as u32
}

fn typed(shape: Vec<DimExpr>, dtype: DType, placement: Placement) -> TensorType {
    TensorType::new(Shape(shape), dtype).placed(placement)
}

fn node(op: Op, args: Vec<NodeId>, ty: TensorType, numerics: Option<Numerics>) -> Node {
    Node {
        op,
        args,
        ty,
        numerics,
    }
}

fn push(nodes: &mut Vec<Node>, n: Node) -> NodeId {
    nodes.push(n);
    NodeId(nodes.len() as u32 - 1)
}

fn graph(dims: Vec<Dim>, nodes: Vec<Node>, inputs: Vec<Port>, out: NodeId) -> Graph {
    let mut g = Graph::new(dims);
    g.nodes = nodes;
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

fn moe_graph(kind: Composite, n_branches: usize) -> Graph {
    let ty = |sh: [tessera_graph::DimName; 2]| TensorType::new(sh, DType::F32);
    let mut nodes = vec![node(
        Op::Input { entry: 0, port: 0 },
        vec![],
        ty([Rows, Hidden]),
        None,
    )];
    let mut weights = Vec::new();
    let mut pairs = Vec::with_capacity(n_branches);
    for b in 0..n_branches as u32 {
        let mut ids = [NodeId(0); 2];
        for (j, sh) in [[Ffn, Hidden], [Hidden, Ffn]].into_iter().enumerate() {
            let i = b * 2 + j as u32;
            let path = vec![PathSeg::Index(i)];
            weights.push(Weight { path, ty: ty(sh) });
            ids[j] = push(&mut nodes, node(Op::Weight(i), vec![], ty(sh), None));
        }
        pairs.push(ids);
    }
    let start = NodeId(nodes.len() as u32);
    let num = Some(Numerics::default());
    let row = |s| Op::Row(Row(vec![s]));
    let mut outs = Vec::with_capacity(n_branches);
    for [up, dn] in pairs {
        let m = push(
            &mut nodes,
            node(Op::Matmul, vec![NodeId(0), up], ty([Rows, Ffn]), num),
        );
        let act = row(Stage::Act(Act::Relu));
        let a = push(&mut nodes, node(act, vec![m], ty([Rows, Ffn]), None));
        let d = push(
            &mut nodes,
            node(Op::Matmul, vec![a, dn], ty([Rows, Hidden]), num),
        );
        let rms = row(Stage::Rms { eps: 1e-6 });
        outs.push(push(
            &mut nodes,
            node(rms, vec![d], ty([Rows, Hidden]), num),
        ));
    }
    let mut acc = outs[0];
    for &o in &outs[1..] {
        let add = node(row(Stage::Add), vec![acc, o], ty([Rows, Hidden]), None);
        acc = push(&mut nodes, add);
    }
    let end = NodeId(nodes.len() as u32);
    let dims = vec![
        Dim::fixed(Rows, 2),
        Dim::fixed(Hidden, 4),
        Dim::fixed(Ffn, 4),
    ];
    let port = Port {
        role: Role::Logits,
        ty: ty([Rows, Hidden]),
    };
    let mut g = graph(dims, nodes, vec![port], acc);
    g.weights = weights;
    let inputs = g.reads(start, end);
    g.regions
        .push(Region::new(kind, [start, end], inputs, vec![acc]));
    g
}

/// The MoE graph at `rows` by `hidden`.
fn sized(rows: u64, hidden: u64) -> Graph {
    let mut g = moe_graph(Composite::Moe, 2);
    g.dims[0] = Dim::fixed(Rows, rows);
    g.dims[1] = Dim::fixed(Hidden, hidden);
    g
}

fn sharded(g: &Graph, ranks: usize, wire: DType) -> Graph {
    shard(g, &Parts::even(ranks)).unwrap().graph.wired(wire)
}

/// Coalesces `g`, checks the sum count, and verifies the result.
fn coalesced(g: &Graph, ranks: usize, sums: usize) -> Graph {
    let out = coalesce_moe_sums(g, ranks);
    assert_eq!(sum_count(&out), sums);
    verify(&out).unwrap();
    out
}

fn sample_f32(shape: &[usize], seed: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.5)
        .collect();
    Tensor::f32(shape.to_vec(), data)
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.floats().unwrap().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn moe_numerics() {
    let g = moe_graph(Composite::Moe, 2);
    let weights: Vec<Tensor> = (1..=4).map(|s| sample_f32(&[4, 4], s as f32)).collect();
    let inputs = vec![sample_f32(&[2, 4], 0.5)];
    let ref_out = run(&g, &weights, 0, &inputs).unwrap();
    for ranks in [2, 4] {
        let s = sharded(&g, ranks, DType::F32);
        assert_eq!(sum_count(&s), 2);
        let coal = coalesced(&s, ranks, 1);
        let uncoal_out = run_ranks(&s, &weights, 0, &inputs, ranks).unwrap();
        let coal_out = run_ranks(&coal, &weights, 0, &inputs, ranks).unwrap();
        assert_eq!(bits(&uncoal_out[0]), bits(&coal_out[0]));
        let (b, r) = (coal_out[0].floats().unwrap(), ref_out[0].floats().unwrap());
        assert_eq!(b.len(), r.len());
        for (i, (b, r)) in b.iter().zip(r).enumerate() {
            assert!((b - r).abs() < 1e-5, "ref drift at {i}");
        }
    }

    // Extra consumer of the first AllReduce after the MoE region.
    let mut multi = sharded(&g, 2, DType::F32);
    let ar0 = NodeId(first_sum(&multi));
    let prev = multi.entries[0].outputs[0].node;
    let extra = push(
        &mut multi.nodes,
        node(
            Op::Row(Row(vec![Stage::Add])),
            vec![prev, ar0],
            TensorType::new([Rows, Hidden], DType::F32),
            None,
        ),
    );
    multi.entries[0].outputs[0].node = extra;
    let multi_coal = coalesce_moe_sums(&multi, 2);
    assert_eq!(sum_count(&multi_coal), 1);
    let ma = run_ranks(&multi, &weights, 0, &inputs, 2).unwrap();
    let mb = run_ranks(&multi_coal, &weights, 0, &inputs, 2).unwrap();
    assert_eq!(bits(&ma[0]), bits(&mb[0]));
}

#[test]
fn moe_edge_cases() {
    // Non-MoE region is untouched.
    let attn = sharded(&moe_graph(Composite::Attention, 2), 2, DType::F32);
    assert_eq!(sum_count(&coalesce_moe_sums(&attn, 2)), 2);

    // One sum or three sums inside the region are untouched.
    let base = sharded(&moe_graph(Composite::Moe, 2), 2, DType::F32);
    let ar0 = first_sum(&base);
    let mut one = base.clone();
    one.regions[0].end = NodeId(ar0 + 1);
    assert_eq!(sum_count(&coalesce_moe_sums(&one, 2)), 2);
    let three = sharded(&moe_graph(Composite::Moe, 3), 2, DType::F32);
    assert_eq!(sum_count(&coalesce_moe_sums(&three, 2)), 3);

    // Mismatched wire numerics declines coalescing.
    let mut diff = base;
    diff.nodes[ar0 as usize].numerics = Some(Numerics::pinned(DType::Bf16));
    assert_eq!(sum_count(&coalesce_moe_sums(&diff, 2)), 2);

    // Dependent sums, mismatched dtypes, and mismatched leading shapes decline.
    let sh = vec![DimExpr::Dim(Rows), DimExpr::Dim(Hidden)];
    let (part, rep) = (Placement::Partial, Placement::Replicated);
    let pin = Some(Numerics::pinned(DType::F32));
    let nodes = vec![
        node(
            Op::Input { entry: 0, port: 0 },
            vec![],
            typed(sh.clone(), DType::F32, part),
            None,
        ),
        node(
            sum(),
            vec![NodeId(0)],
            typed(sh.clone(), DType::F32, rep),
            pin,
        ),
        node(
            Op::Row(Row(vec![Stage::Add])),
            vec![NodeId(0), NodeId(1)],
            typed(sh.clone(), DType::F32, part),
            None,
        ),
        node(
            sum(),
            vec![NodeId(2)],
            typed(sh.clone(), DType::F32, rep),
            pin,
        ),
    ];
    let port = Port {
        role: Role::Logits,
        ty: typed(sh.clone(), DType::F32, part),
    };
    let dims = vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 4)];
    let mut dep = graph(dims, nodes, vec![port], NodeId(3));
    let region = Region::new(
        Composite::Moe,
        [NodeId(1), NodeId(4)],
        vec![NodeId(0)],
        vec![NodeId(3)],
    );
    dep.regions.push(region);
    assert_eq!(sum_count(&coalesce_moe_sums(&dep, 2)), 2);
    let input = Op::Input { entry: 0, port: 1 };
    dep.nodes[2] = node(input, vec![], typed(sh.clone(), DType::Bf16, part), None);
    dep.nodes[3].ty = typed(sh, DType::Bf16, rep);
    assert_eq!(sum_count(&coalesce_moe_sums(&dep, 2)), 2);
    dep.dims.push(Dim::fixed(Context, 3));
    let other = vec![DimExpr::Dim(Context), DimExpr::Dim(Hidden)];
    dep.nodes[2].ty = typed(other.clone(), DType::F32, part);
    dep.nodes[3].ty = typed(other, DType::F32, rep);
    assert_eq!(sum_count(&coalesce_moe_sums(&dep, 2)), 2);
}

fn mixed_rank_graph() -> Graph {
    let sh_a = vec![DimExpr::Dim(Rows), DimExpr::Dim(Hidden)];
    let sh_b = vec![DimExpr::Dim(Rows), DimExpr::Const(2), DimExpr::Const(2)];
    let ty = |sh: &[DimExpr], p| typed(sh.to_vec(), DType::F32, p);
    let (part, rep) = (Placement::Partial, Placement::Replicated);
    let num = Some(Numerics::default());
    let nodes = vec![
        node(
            Op::Input { entry: 0, port: 0 },
            vec![],
            ty(&sh_a, part),
            None,
        ),
        node(
            Op::Input { entry: 0, port: 1 },
            vec![],
            ty(&sh_b, part),
            None,
        ),
        node(sum(), vec![NodeId(0)], ty(&sh_a, rep), num),
        node(sum(), vec![NodeId(1)], ty(&sh_b, rep), num),
        node(
            Op::View(View::Reshape(Shape(sh_a.clone()))),
            vec![NodeId(3)],
            ty(&sh_a, rep),
            None,
        ),
        node(
            Op::Row(Row(vec![Stage::Add])),
            vec![NodeId(2), NodeId(4)],
            ty(&sh_a, rep),
            None,
        ),
    ];
    let port = |sh| Port {
        role: Role::Logits,
        ty: ty(sh, part),
    };
    let dims = vec![Dim::fixed(Rows, 2), Dim::fixed(Hidden, 4)];
    let mut g = graph(dims, nodes, vec![port(&sh_a), port(&sh_b)], NodeId(5));
    let (span, inputs) = ([NodeId(2), NodeId(6)], vec![NodeId(0), NodeId(1)]);
    g.regions
        .push(Region::new(Composite::Moe, span, inputs, vec![NodeId(5)]));
    g
}

#[test]
fn moe_mixed_rank() {
    coalesced(&mixed_rank_graph().wired(DType::F32), 2, 1);

    // EP vs TP sharding and own_rows preservation.
    let base = moe_graph(Composite::Moe, 2);
    for mode in [MoeShard::Tp, MoeShard::Ep] {
        let s = shard_mode(&base, &Parts::even(2), &|_, _, _, _| true, mode)
            .unwrap()
            .graph
            .wired(DType::F32);
        assert_eq!(sum_count(&s), 2);
        coalesced(&s, 2, 1);
        let owned = own_rows(&s).expect("own_rows on uncoalesced graph");
        assert!(
            owned
                .nodes
                .iter()
                .any(|n| matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::ReduceScatter)))
        );
    }
}

#[test]
fn moe_fp8_wire() {
    let sh_unwired = shard(&sized(1, 512), &Parts::even(2)).unwrap().graph;
    verify(&sh_unwired).unwrap();
    // Unresolved wire must not coalesce.
    assert_eq!(sum_count(&coalesce_moe_sums(&sh_unwired, 2)), 2);
    coalesced(&sh_unwired.wired(DType::Fp8), 2, 2);

    // F32 partials on BF16 wire must not coalesce.
    let sh_f32_bf16 = sharded(&sized(64, 4096), 2, DType::Bf16);
    verify(&sh_f32_bf16).unwrap();
    coalesced(&sh_f32_bf16, 2, 2);

    // One rank is a no-op. Fixed F32 coalesces.
    let p2p = sized(1, 4096);
    for ranks in [2, 4] {
        let s = sharded(&p2p, ranks, DType::F32);
        verify(&s).unwrap();
        assert_eq!(sum_count(&coalesce_moe_sums(&s, 1)), 2);
        coalesced(&s, ranks, 1);
    }

    // BF16 wire is declined even on BF16-typed graphs.
    let mut bf16_g = mixed_rank_graph();
    for n in &mut bf16_g.nodes {
        n.ty.dtype = DType::Bf16;
    }
    for p in &mut bf16_g.entries[0].inputs {
        p.ty.dtype = DType::Bf16;
    }
    let bf16_wired = bf16_g.wired(DType::Bf16);
    verify(&bf16_wired).unwrap();
    coalesced(&bf16_wired, 2, 2);
}

#[test]
fn moe_region_bounds() {
    let mut base = mixed_rank_graph().wired(DType::F32);
    base.regions[0].end = NodeId(4);
    base.regions[0].outputs = vec![NodeId(2), NodeId(3)];

    // Exact-span region [ar_a..ar_b+1] with both sums as region outputs.
    verify(&base).unwrap();
    let narrow = coalesced(&base, 2, 1);
    assert_eq!(narrow.regions[0].start, NodeId(2));
    assert!(narrow.regions[0].end > narrow.regions[0].start);

    // Adjacent sibling regions ending at ar_a and starting at ar_b+1.
    let mut adj = base.clone();
    let outputs = vec![NodeId(0), NodeId(1)];
    adj.regions.push(Region::new(
        Composite::Mlp,
        [NodeId(0), NodeId(2)],
        vec![],
        outputs,
    ));
    let next_inputs = adj.reads(NodeId(4), NodeId(6));
    let next = Region::new(
        Composite::Mlp,
        [NodeId(4), NodeId(6)],
        next_inputs,
        vec![NodeId(5)],
    );
    adj.regions.push(next);
    verify(&adj).unwrap();
    let adj_out = coalesced(&adj, 2, 1);
    assert_eq!(adj_out.regions[1].start, NodeId(0));
    assert_eq!(adj_out.regions[1].end, NodeId(2));
    assert_eq!(adj_out.regions[2].start, adj_out.regions[0].end);

    // Nested child region containing only ar_a must be declined.
    let mut split_nest = mixed_rank_graph().wired(DType::F32);
    let span = [NodeId(2), NodeId(3)];
    split_nest.regions.push(Region::new(
        Composite::Mlp,
        span,
        vec![NodeId(0)],
        vec![NodeId(2)],
    ));
    verify(&split_nest).unwrap();
    coalesced(&split_nest, 2, 2);

    // Nested child region containing both ar_a and ar_b coalesces cleanly.
    let mut shared_nest = mixed_rank_graph().wired(DType::F32);
    let (span, inputs) = ([NodeId(2), NodeId(4)], vec![NodeId(0), NodeId(1)]);
    let nest = Region::new(Composite::Mlp, span, inputs, vec![NodeId(2), NodeId(3)]);
    shared_nest.regions.push(nest);
    verify(&shared_nest).unwrap();
    let shared_out = coalesced(&shared_nest, 2, 1);
    assert_eq!(shared_out.regions[1].start, NodeId(2));
    assert!(shared_out.regions[1].end < shared_out.regions[0].end);
}
