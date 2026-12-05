//! A row and a message, blended by two gates.

use serde::Deserialize;
use tessera_graph::DimName::{self, Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_trace::{Act, EntryKind, Linear, Model, Norm, Port, Role, Tensor, Weights};

const SLOTS: DimName = DimName::named("Slots");
const GATE_RANK: DimName = DimName::named("GateRank");

/// Where the two gates come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateSource {
    /// No gates: `h - a + b`.
    Sub,
    /// Two gate inputs as they are.
    Raw,
    /// Two gate inputs through tanh.
    Tanh,
    /// Two matmuls of a rank-wide input, through tanh.
    Matmul,
}

/// One gate blend graph: `h - h * f + msg * g`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateBlend {
    pub width: u64,
    pub gates: GateSource,
    /// Width of the gate input. `matmul` gates only.
    pub rank: u64,
    /// Slots of the message input. Zero reads a plain row.
    pub slots: u64,
    /// The slot the message comes from.
    pub slot: u64,
    /// A weighted RMS norm follows.
    pub norm: bool,
    pub max_rows: u64,
}

fn port(shape: &[DimName]) -> Port {
    let shape: Vec<tessera_graph::DimExpr> = shape.iter().map(|&d| d.into()).collect();
    Port {
        role: Role::Tokens,
        ty: TensorType::new(shape, DType::F32),
    }
}

fn linear(m: &Model, name: &str) -> Linear {
    let mut path = vec![PathSeg::Field(name.into())];
    Linear::declare(m, &mut path, &[GATE_RANK.into(), Hidden.into()])
}

/// The graph `spec` names.
pub fn gate_blend(spec: &GateBlend) -> Graph {
    let matmul = spec.gates == GateSource::Matmul;
    assert_eq!(matmul, spec.rank > 0, "a rank needs matmul gates");
    assert!(matmul || spec.slots == 0, "slots need matmul gates");
    let mut dims = vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(Hidden, spec.width),
    ];
    if matmul {
        dims.push(Dim::fixed(GATE_RANK, spec.rank));
    }
    if spec.slots > 0 {
        dims.push(Dim::fixed(SLOTS, spec.slots));
    }
    let m = Model::new(dims);
    let row = port(&[Rows, Hidden]);
    let gated = match spec.gates {
        GateSource::Sub => {
            let [h, a, b] = m.entry(EntryKind::Step, [row.clone(), row.clone(), row]);
            h.add(&a.scale(-1.0)).add(&b)
        }
        GateSource::Raw | GateSource::Tanh => {
            let ports = [row.clone(), row.clone(), row.clone(), row];
            let [h, msg, f, g] = m.entry(EntryKind::Step, ports);
            let (f, g) = match spec.gates {
                GateSource::Tanh => (f.act(Act::Tanh), g.act(Act::Tanh)),
                _ => (f, g),
            };
            blend(&h, &msg, &f, &g)
        }
        GateSource::Matmul => {
            let msg_p = match spec.slots {
                0 => row.clone(),
                _ => port(&[Rows, SLOTS, Hidden]),
            };
            let [h, msgs, g] = m.entry(EntryKind::Step, [row, msg_p, port(&[Rows, GATE_RANK])]);
            let msg = match spec.slots {
                0 => msgs,
                _ => msgs.slice(1, spec.slot, 1u64).reshape([Rows, Hidden]),
            };
            let (w_f, w_g) = (linear(&m, "fg"), linear(&m, "mg"));
            let f = g.matmul(&w_f).act(Act::Tanh);
            let g = g.matmul(&w_g).act(Act::Tanh);
            blend(&h, &msg, &f, &g)
        }
    };
    let out = if spec.norm {
        let mut path = vec![PathSeg::Field("norm".into())];
        let w = Norm::declare(&m, &mut path, &[Hidden.into()]);
        gated.rms_norm(&w, 1e-6)
    } else {
        gated
    };
    m.finish([(Role::Logits, &out)])
}

fn blend(h: &Tensor, msg: &Tensor, f: &Tensor, g: &Tensor) -> Tensor {
    h.add(&h.mul(f).scale(-1.0)).add(&msg.mul(g))
}
