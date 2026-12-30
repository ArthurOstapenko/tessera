//! GDP gate lowering tests.

use tessera_cuda_mhc as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, Dim, DimName, EntryKind, Graph, Role};
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, Settings, lower};
use tessera_testkit::graphs::floats;
use tessera_trace::{Linear, Model, Vector, Weights};

use DimName::{Hidden, Rows};
const GDP_HEADS: DimName = DimName::named("GdpHeads");
const HOUSEHOLDER: DimName = DimName::named("Householder");
const GATES: &str = "cuda_gdp_decay_beta";

#[derive(Weights)]
struct GdpGateW {
    #[shape(Hidden, GDP_HEADS)]
    w_decay: Linear,
    #[shape(Hidden, GDP_HEADS * HOUSEHOLDER)]
    w_beta: Linear,
    #[shape(GDP_HEADS)]
    a_log: Vector,
    #[shape(GDP_HEADS)]
    dt_bias: Vector,
}

fn gates(rows: u64, decay_lower: Option<f32>, row_bias: bool) -> Graph {
    let dims = vec![
        Dim::fixed(Rows, rows),
        Dim::fixed(Hidden, 3072),
        Dim::fixed(GDP_HEADS, 24),
        Dim::fixed(HOUSEHOLDER, 3),
    ];
    let m = Model::new(dims);
    let w: GdpGateW = tessera_trace::declare(&m);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let h = x.scale(1.0);
    let beta = h.matmul(&w.w_beta).act(Act::Sigmoid);
    let beta = beta.reshape([Rows, GDP_HEADS, HOUSEHOLDER]);
    let a_neg = Vector::of(w.a_log.stored().act(Act::Exp).scale(-1.0));
    let proj = h.matmul(&w.w_decay);
    let soft = if row_bias {
        let bias = w
            .dt_bias
            .stored()
            .reshape(vec![Rows.into(), 1u64.into()])
            .expand(1, GDP_HEADS);
        proj.add(&bias)
    } else {
        proj.add_vector(&w.dt_bias)
    }
    .act(Act::Softplus);
    let decay = soft.mul_vector(&a_neg);
    let decay = match decay_lower {
        Some(lb) => decay.shift(-lb).act(Act::Relu).shift(lb),
        None => decay,
    };
    let beta_out = beta.scale(1.0);
    m.finish([(Role::Logits, &decay), (Role::Logits, &beta_out)])
}

fn sm121_bf16_dev() -> Device {
    Device::guess(&Settings::default())
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .with_compute(Compute::Bf16)
        .pinned(Pins::all(BF16_FORM).activations(BF16_FORM))
}

#[test]
fn gdp_gates_lower() {
    use Compute::{Bf16, Exact};
    for (rows, compute, row_bias) in [
        (1, Bf16, false),
        (4, Bf16, false),
        (32, Bf16, false),
        (33, Bf16, false),
        (4, Exact, false),
        (24, Bf16, true),
    ] {
        let dev = sm121_bf16_dev().with_compute(compute);
        let want = rows <= 32 && compute == Bf16 && !row_bias;
        for lb in [None, Some(-5.0)] {
            let g = gates(rows, lb, row_bias);
            let p = lower(&g, 0, &[], &dev).unwrap();
            let names: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
            let count = names.iter().filter(|n| **n == GATES).count();
            assert_eq!(count, usize::from(want), "{names:?}");
            if want {
                assert!(names.len() <= 3 && !names.iter().any(|n| n.contains("lanes")));
            }
        }
    }
}
