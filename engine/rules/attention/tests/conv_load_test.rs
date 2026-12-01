//! Analytical load model and Spark selection checks for ragged conv.

use tessera_attention as _;
use tessera_kernels as _;

use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, TensorType};
use tessera_lower::{Device, Limits, PEEK, Platform, lower};
use tessera_run_device::testing::host;
use tessera_trace::{EntryKind, Model, Port, Role};

const RULE: &str = "conv_span";

fn dynamic_conv_graph(width: u64, max_rows: u64, taps: u64) -> Graph {
    let dims = vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, width),
    ];
    let m = Model::new(dims);
    let port = |role, shape: Vec<DimExpr>, dtype| Port {
        role,
        ty: TensorType::new(shape, dtype),
    };
    let rows: DimExpr = Rows.into();
    let w_shape = vec![rows.clone(), Hidden.into(), taps.into()];
    let [x, w, s, p, res] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, vec![rows.clone(), Hidden.into()], DType::F32),
            port(Role::Tokens, w_shape, DType::F32),
            port(Role::Slots, vec![rows.clone()], DType::U32),
            port(Role::Positions, vec![rows.clone()], DType::U32),
            port(Role::Tokens, vec![rows, Hidden.into()], DType::F32),
        ],
    );
    let state = TensorType::new(
        vec![Seqs.into(), (taps - 1).into(), Hidden.into()],
        DType::F32,
    );
    let y = x.conv_rows_dynamic(&w, 1, &m.kept(state), [&s, &p]);
    let out = res.add(&x.add(&y).scale(5f32.sqrt().recip()));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn spark_conv_selection() {
    let dev = Device::guess(&host()).on(Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::assumed(Limits::assumed())
    });
    let plan = lower(
        &dynamic_conv_graph(1024, 2048, 4),
        0,
        &[(Seqs, 4), (Rows, 2048)],
        &dev,
    )
    .unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names.contains(&"conv_span_cuda"), "got {names:?}");
}

#[test]
fn conv_commit_load_distinct() {
    let g = dynamic_conv_graph(1024, 2048, 4);
    let dev = Device::guess(&host()).favoring(RULE);
    let plan = lower(&g, 0, &[(Seqs, 4), (Rows, 2048), (PEEK, 1)], &dev).unwrap();
    let peek = &plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == RULE)
        .expect("conv_span peek step")
        .kernel;
    let commit = peek.commit().expect("conv_span commit twin");
    assert_ne!(peek.load_key(), commit.load_key());
    let peek_load = peek.load(0).expect("peek load");
    let commit_load = commit.load(0).expect("commit load");
    let state_bytes = (4 * 4 * 3 * 1024) as f64;
    let meta_bytes = (8 * 2048) as f64;
    assert_eq!(peek_load.threads, 2048 * 1024);
    assert_eq!(peek_load.reads.len(), 3);
    assert!(peek_load.written > state_bytes);
    assert!(peek_load.trip.float > 0.0);
    assert_eq!(commit_load.threads, 4 * 1024);
    assert_eq!(commit_load.reads, vec![state_bytes, meta_bytes]);
    assert_eq!(commit_load.written, state_bytes);
    assert_eq!(commit_load.trip.float, 0.0);
}
