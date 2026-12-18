//! LoRA branches with reusable graph shapes.

use crate::merge::SliceOp;
use crate::{
    Apply, ExtraWeight, Failure, GraphOverlay, Mode, Modules, OverlaySpec, Plan, Source,
    apply_overlays, finite_factor, plan_stage,
};
use tessera_checkpoint::Offer;
use tessera_engine::form::BF16_FORM;
use tessera_engine::{Bf16, Graph, Model, Pins, Tensor, Weight};

/// Factors and their positions in a model's graph.
pub struct Dynamic {
    base: usize,
    plan: Plan,
    scales: Vec<f32>,
    bytes: u64,
    bf16: bool,
    prepared: Vec<Weight>,
}

impl Dynamic {
    pub fn new(
        graph: &Graph,
        pins: Pins,
        specs: &[OverlaySpec],
        resolve: impl Fn(&str) -> Vec<(usize, SliceOp)>,
    ) -> Result<Self, Failure> {
        Self::stage(graph, pins, (specs, None), |_| true, resolve)
    }

    /// The caller assigns each stem to exactly one stage.
    pub fn stage(
        graph: &Graph,
        pins: Pins,
        (specs, modules): (&[OverlaySpec], Option<&Modules>),
        select: impl Fn(&str) -> bool,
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
        let mut plan = plan_stage(graph, pins, (&specs, modules), select, resolve)?;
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
            prepared: Vec::new(),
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

    /// Materialize factors once when the cache has room.
    pub fn prepare(&mut self) -> Result<(), Failure> {
        if self.prepared.is_empty() {
            self.prepared = (0..self.plan.extra.len())
                .map(|i| self.factor(i))
                .collect::<Result<_, _>>()?;
        }
        Ok(())
    }

    pub fn prepared_bytes(&self) -> u64 {
        if self.prepared.is_empty() {
            0
        } else {
            self.bytes()
        }
    }

    /// Fails on NaN or Inf in any factor.
    pub fn verify(&self) -> Result<(), Failure> {
        for i in 0..self.plan.extra.len() {
            self.factor(i)?;
        }
        Ok(())
    }

    /// The caller discards the candidate on a failed upload.
    pub fn load(&self, model: &mut Model) -> Result<(), Failure> {
        for i in 0..self.plan.extra.len() {
            let at = (self.base + i).try_into()?;
            if let Some(w) = self.prepared.get(i) {
                model.load_one(at, w)?;
            } else {
                model.load_one(at, &self.factor(i)?)?;
            }
        }
        Ok(())
    }

    fn factor(&self, i: usize) -> Result<Weight, Failure> {
        let factor = &self.plan.extra[i];
        let scale = if i % 2 == 1 { self.scales[i / 2] } else { 1. };
        if self.bf16
            && scale == 1.
            && let Some(data) = self.raw(factor)?
        {
            return Ok(Weight::Packed(BF16_FORM, data));
        }
        let (shape, mut vals) = factor.load(&self.plan.files)?;
        if scale != 1. {
            for v in &mut vals {
                *v *= scale;
            }
        }
        if self.bf16 {
            let data = BF16_FORM.pack(&vals);
            finite(&data)?;
            return Ok(Weight::Packed(BF16_FORM, data));
        }
        finite_factor(vals.iter().copied())?;
        Ok(Weight::Floats(Tensor::f32(shape, vals)))
    }

    /// Keep BF16 bytes through QKV insertion when scaling is unity.
    fn raw(&self, factor: &ExtraWeight) -> Result<Option<Vec<u8>>, Failure> {
        let (file, name, op) = match factor {
            ExtraWeight::Direct { file, name, .. } => (file, name, SliceOp::Full),
            ExtraWeight::Sliced { file, name, op, .. } => (file, name, *op),
            _ => return Ok(None),
        };
        let Source::Safetensors(src) = &self.plan.files[*file].src else {
            return Ok(None);
        };
        let Some(span) = src.raw_span(name)? else {
            return Ok(None);
        };
        if span.dtype != "BF16" {
            return Ok(None);
        }
        let len = span.shape.iter().try_fold(2usize, |n, d| n.checked_mul(*d));
        if len != Some(span.bytes as usize) {
            return Err("invalid BF16 LoRA length".into());
        }
        let data = src.bytes(name)?;
        finite(&data)?;
        match op {
            SliceOp::Full => Ok(Some(data)),
            SliceOp::IntoThird(part) => {
                let mut out = vec![0; data.len() * 3];
                out[part * data.len()..][..data.len()].copy_from_slice(&data);
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }
}

fn finite(data: &[u8]) -> Result<(), Failure> {
    let values = data.as_chunks::<2>().0.iter();
    finite_factor(values.map(|b| f32::from(Bf16(u16::from_le_bytes(*b)))))
}
