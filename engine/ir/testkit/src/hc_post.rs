//! Hyper-connection post: streams plus a row times inject weights.

use crate::graphs::push_node;
use serde::Deserialize;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, Port, Role, Row, Shape,
    Stage, TensorType, View,
};

/// One hyper-connection post graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HcPost {
    /// Streams per row.
    pub hc: u64,
    pub hidden: u64,
    /// Every input and node is bf16.
    pub bf16: bool,
    /// The add takes the product first.
    pub swap_add: bool,
    /// The product takes the inject weights first.
    pub swap_mul: bool,
    /// The row is `y + y2 * sigmoid(gate)`.
    pub gated: bool,
    /// A flat RMS norm with a gain input follows.
    pub norm: bool,
    /// The product is an extra output.
    pub export_mul: bool,
    /// The RMS rows are an extra output. Needs `norm`.
    pub export_rms: bool,
    pub max_rows: u64,
}

/// Graph state while the post builds.
struct Build {
    g: Graph,
    dt: DType,
    ports: Vec<Port>,
}

impl Build {
    fn input(&mut self, dims: Vec<DimExpr>) -> NodeId {
        let port = self.ports.len() as u32;
        let ty = TensorType::new(dims, self.dt);
        self.ports.push(Port {
            role: Role::Tokens,
            ty: ty.clone(),
        });
        push_node(&mut self.g, Op::Input { entry: 0, port }, vec![], ty)
    }

    fn push(&mut self, op: Op, args: Vec<NodeId>, dims: Vec<DimExpr>) -> NodeId {
        push_node(&mut self.g, op, args, TensorType::new(dims, self.dt))
    }

    fn stage(&mut self, stage: Stage, args: Vec<NodeId>, dims: &[DimExpr]) -> NodeId {
        self.push(Op::Row(Row(vec![stage])), args, dims.to_vec())
    }

    fn view(&mut self, view: View, arg: NodeId, dims: &[DimExpr]) -> NodeId {
        self.push(Op::View(view), vec![arg], dims.to_vec())
    }

    fn reshape(&mut self, arg: NodeId, dims: &[DimExpr]) -> NodeId {
        self.view(View::Reshape(Shape(dims.to_vec())), arg, dims)
    }
}

/// The graph `spec` names.
pub fn hc_post(spec: &HcPost) -> Graph {
    assert!(spec.norm || !spec.export_rms, "export_rms needs norm");
    let mut b = Build {
        g: Graph::new(vec![Dim::bounded(Rows, spec.max_rows)]),
        dt: if spec.bf16 { DType::Bf16 } else { DType::F32 },
        ports: Vec::new(),
    };
    let r = DimExpr::from(Rows);
    let (hc, hidden) = (DimExpr::from(spec.hc), DimExpr::from(spec.hidden));
    let one = DimExpr::from(1u64);
    let hd = vec![r.clone(), hc.clone(), hidden.clone()];
    let yd = vec![r.clone(), hidden.clone()];
    let hyper = b.input(hd.clone());
    let y0 = b.input(yd.clone());
    let inj = b.input(vec![r.clone(), hc.clone()]);
    let y = if spec.gated {
        let gd = vec![r.clone(), one.clone()];
        let y2 = b.input(yd.clone());
        let gate = b.input(gd.clone());
        let sig = b.stage(Stage::Act(Act::Sigmoid), vec![gate], &gd);
        let to = hidden.clone();
        let exp = b.view(View::Expand { axis: 1, to }, sig, &yd);
        let scaled = b.stage(Stage::Mul, vec![y2, exp], &yd);
        b.stage(Stage::Add, vec![y0, scaled], &yd)
    } else {
        y0
    };
    let y_r = b.reshape(y, &[r.clone(), one.clone(), hidden.clone()]);
    let y_ex = b.view(
        View::Expand {
            axis: 1,
            to: hc.clone(),
        },
        y_r,
        &hd,
    );
    let i_r = b.reshape(inj, &[r.clone(), hc.clone(), one]);
    let i_ex = b.view(
        View::Expand {
            axis: 2,
            to: hidden,
        },
        i_r,
        &hd,
    );
    let mul_args = if spec.swap_mul {
        vec![i_ex, y_ex]
    } else {
        vec![y_ex, i_ex]
    };
    let mul = b.stage(Stage::Mul, mul_args, &hd);
    let add_args = if spec.swap_add {
        vec![mul, hyper]
    } else {
        vec![hyper, mul]
    };
    let post = b.stage(Stage::Add, add_args, &hd);
    let mut outputs = Vec::new();
    if spec.norm {
        let width = DimExpr::from(spec.hc * spec.hidden);
        let flat = vec![r, width.clone()];
        let gain = b.input(vec![width]);
        let rms = b.stage(Stage::Rms { eps: 1e-6 }, vec![post], &hd);
        let r_flat = b.reshape(rms, &flat);
        let scaled = b.stage(Stage::Mul, vec![r_flat, gain], &flat);
        let hn = b.stage(Stage::Add, vec![r_flat, scaled], &flat);
        outputs.extend([hn, post]);
        if spec.export_rms {
            outputs.push(rms);
        }
    } else {
        outputs.push(post);
    }
    if spec.export_mul {
        outputs.push(mul);
    }
    let outputs = outputs
        .into_iter()
        .map(|node| Output {
            role: Role::Logits,
            node,
        })
        .collect();
    b.g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: b.ports,
        outputs,
    });
    b.g
}
