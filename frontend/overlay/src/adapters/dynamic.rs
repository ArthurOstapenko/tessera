//! LoRA branches with reusable graph shapes.

use crate::merge::SliceOp;
use crate::{Apply, Failure, Mode, OverlaySpec, Plan, plan};
use tessera_engine::{Graph, GraphOverlay, Model, Pins, Tensor, Weight, apply_overlays};

/// Factors and their positions in a model's graph.
pub struct Dynamic {
    base: usize,
    plan: Plan,
    scales: Vec<f32>,
    bytes: u64,
    bf16: bool,
}

impl Dynamic {
    pub fn new(
        graph: &Graph,
        pins: Pins,
        specs: &[OverlaySpec],
        resolve: impl Fn(&str) -> Vec<(usize, SliceOp)>,
    ) -> Result<Self, Failure> {
        if specs.is_empty() {
            return Err("dynamic LoRA needs an adapter".into());
        }
        let mut specs = specs.to_vec();
        for spec in &mut specs {
            spec.mode = Mode::Lora;
            spec.apply = Apply::Graph;
        }
        let mut plan = plan(graph, pins, &specs, resolve)?;
        let mut scales = Vec::new();
        let mut bytes = 0u64;
        for op in &mut plan.graph_ops {
            let GraphOverlay::LowRank {
                weight,
                rank,
                scale,
            } = op
            else {
                return Err("dynamic adapters must be low rank".into());
            };
            let shape = &plan.shapes[*weight as usize];
            let width = shape[0] as u64 + shape[1] as u64;
            bytes = bytes.saturating_add(width.saturating_mul(u64::from(*rank) * 4));
            scales.push(std::mem::replace(scale, 1.));
        }
        Ok(Self {
            base: graph.weights.len(),
            plan,
            scales,
            bytes,
            bf16: false,
        })
    }

    /// Round factors after folding scales into the up projections.
    pub fn bf16(mut self) -> Self {
        self.plan.pins = self
            .plan
            .pins
            .pin("*.overlay.*", tessera_engine::form::BF16_FORM);
        self.bf16 = true;
        self
    }

    pub fn bytes(&self) -> u64 {
        if self.bf16 {
            self.bytes / 2
        } else {
            self.bytes
        }
    }

    pub fn compatible(&self, other: &Self) -> bool {
        self.bf16 == other.bf16
            && self.base == other.base
            && self.plan.graph_ops == other.plan.graph_ops
    }

    pub fn graph(&self, base: &Graph) -> Result<(Graph, Pins), Failure> {
        let graph = apply_overlays(base, &self.plan.graph_ops)?;
        Ok((graph, self.plan.pins.clone()))
    }

    /// The caller discards the candidate on a failed upload.
    pub fn load(&self, model: &mut Model) -> Result<(), Failure> {
        self.each(|at, weight| Ok(model.load_one(at, &weight)?))
    }

    pub fn each(
        &self,
        mut take: impl FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        for (i, factor) in self.plan.extra.iter().enumerate() {
            let (shape, mut vals) = factor.load(&self.plan.files)?;
            if i % 2 == 1 {
                let scale = self.scales[i / 2];
                for v in &mut vals {
                    *v *= scale;
                }
            }
            if vals.iter().any(|&v| {
                !v.is_finite()
                    || (self.bf16 && !f32::from(tessera_engine::Bf16::from(v)).is_finite())
            }) {
                return Err("non-finite LoRA factor".into());
            }
            take(
                (self.base + i).try_into()?,
                Weight::Floats(Tensor::f32(shape, vals)),
            )?;
        }
        Ok(())
    }
}
