use crate::resolve_engine;
use tessera_graph::DimName::{Context, Rows};
use tessera_graph::{
    DType, Dim, Entry, EntryKind, Graph, Op, Output, Port, Role, Row, Stage, TensorType,
};
use tessera_lower::form::BF16_FORM;
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::rule::ProposeFn;
use tessera_lower::{Cluster, Compute, Device, Draft, Pins, Platform, Rule, T, Term, Tree};
use tessera_testkit::graphs::push_node;

fn propose_bf16_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    if !matches!(n.term, Term::Stage(Stage::Softmax)) {
        return None;
    }
    let rows = tree.size(Rows).unwrap_or(0);
    // Prefill requires Compute::Bf16, matching planar mxfp4p kernels.
    if rows > 1 && tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    Some(vec![Draft::new(
        Map::plain(vec![MapStage::Scale(1.0)]),
        [n.args[0]],
        tree.elements(at),
    )])
}

fn bf16_gpu() -> Platform {
    Platform::preset("cuda", "sm_121").expect("sm_121 preset")
}

fn softmax_graph(with_kept: bool) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 256), Dim::bounded(Context, 256)]);
    let ty = TensorType::new(vec![Rows.into(), 16u64.into()], DType::F32);
    if with_kept {
        g.kept.push(TensorType::new(
            vec![Context.into(), 16u64.into()],
            DType::F32,
        ));
    }
    let x = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], ty.clone());
    let y = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Softmax])),
        vec![x],
        ty.clone(),
    );
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: vec![Port {
            role: Role::Tokens,
            ty,
        }],
        outputs: vec![Output {
            role: Role::Logits,
            node: y,
        }],
    });
    g
}

#[test]
fn resolve_engine_bf16_fallback() {
    let rule = Rule::made(
        "bf16_prefill",
        module_path!(),
        propose_bf16_prefill as ProposeFn,
    );
    let probe = [(Rows, 1), (Context, 256)];

    // Exact covers decode only, while Bf16 covers prefill too.
    let g = softmax_graph(false);
    let dev = Device::default()
        .on(bf16_gpu())
        .zoned(Cluster::one("gpu"))
        .adding(rule)
        .pinned(Pins::default().native_activations());
    let got = resolve_engine(&dev, &g, 0, &probe).expect("bf16 candidate should rescue prefill");
    assert_eq!(got.compute, Compute::Bf16);
    assert_eq!(got.pins.activations.name(), BF16_FORM.name());

    // Native KV defers until activations resolve to Bf16.
    let g_kv = softmax_graph(true);
    let dev_kv = dev
        .clone()
        .pinned(Pins::default().native_activations().native_kept());
    let got_kv = resolve_engine(&dev_kv, &g_kv, 0, &probe)
        .expect("deferred KV resolution should succeed after bf16 activations");
    assert_eq!(got_kv.compute, Compute::Bf16);
    assert_eq!(got_kv.pins.activations.name(), BF16_FORM.name());
    assert!(!got_kv.pins.needs_resolve());

    // When both candidates fail prefill, resolution still errors.
    let fail = Device::default()
        .on(bf16_gpu())
        .zoned(Cluster::one("gpu"))
        .pinned(Pins::default().native_activations());
    assert!(resolve_engine(&fail, &g, 0, &probe).is_err());
}
