use crate::flatten_cuda;
use tessera_graph::{
    DType, Dim, DimName, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Select,
    TensorType,
};
use tessera_lower::{Device, Limits, Platform, Tree, Wants, lower};

fn topk_graph(rows: u64, width: u64, k: u64) -> Graph {
    let mut g = Graph::new(vec![
        Dim::bounded(DimName::Rows, rows),
        Dim::bounded(DimName::Context, width),
        Dim::fixed(DimName::TopK, k),
    ]);
    let x_ty = TensorType::new([DimName::Rows, DimName::Context], DType::F32);
    let out_ty = TensorType::new([DimName::Rows, DimName::TopK], DType::U32);
    let x = NodeId(0);
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port: 0 },
        args: vec![],
        ty: x_ty.clone(),
        numerics: None,
    });
    let top = NodeId(1);
    g.nodes.push(Node {
        op: Op::Select(Select::TopK {
            k: DimName::TopK.into(),
        }),
        args: vec![x],
        ty: out_ty,
        numerics: None,
    });
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: x_ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: top,
        }],
    });
    g
}

#[test]
fn topk_flattens_and_selects() {
    let src = flatten_cuda("topk.kernel", include_str!("topk.cu"));
    for entry in [
        "tessera_topk_hist(",
        "tessera_topk_filter(",
        "tessera_topk_finish(",
        "tessera_topk_row(",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX PRO 6000".into(),
        units: 188,
        bandwidth: 1800e9,
        ..Platform::host(Limits::assumed())
    };
    let dev = Device::default().on(cuda);
    for (rows, width) in [(1u64, 65_536u64), (8, 65_536), (8, 262_144)] {
        let g = topk_graph(rows, width, 2048);
        let plan = lower(
            &g,
            0,
            &[(DimName::Rows, rows), (DimName::Context, width)],
            &dev,
        )
        .unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(
            names,
            vec!["fast_top_k_hist", "fast_top_k_filter", "fast_top_k"]
        );
    }

    // Prefill rows with wide context select single-launch fast_top_k_row.
    for (rows, width) in [(256u64, 65_536u64), (256, 262_144), (2048, 16_384)] {
        let g = topk_graph(rows, width, 2048);
        let plan = lower(
            &g,
            0,
            &[(DimName::Rows, rows), (DimName::Context, width)],
            &dev,
        )
        .unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(names, vec!["fast_top_k_row"]);
    }

    // Single-split rows below row-kernel width threshold decline.
    let g_narrow = topk_graph(256, 8_192, 2048);
    let parts = dev.division();
    let tree = Tree::upto(
        &g_narrow,
        0,
        Wants::ALL,
        &[(DimName::Rows, 256), (DimName::Context, 8_192)],
        &[],
        &dev.pins,
        dev.kept,
        &parts,
        0,
    )
    .unwrap();
    assert!(crate::topk::check_topk(&tree, tree.outputs[0].0).is_none());
}
