use tessera_graph::{Bf16, DType};
use tessera_mem::Tensor;

/// A fixed stream of test values in `[-1, 1)`.
pub struct Noise(pub u64);

impl Noise {
    pub fn draw(&mut self) -> f32 {
        let step = self.0.wrapping_mul(6_364_136_223_846_793_005);
        self.0 = step.wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// An f32 tensor of `shape` with every value drawn.
    pub fn tensor(&mut self, shape: Vec<usize>) -> Tensor {
        let n = shape.iter().product();
        Tensor::f32(shape, (0..n).map(|_| self.draw()).collect())
    }

    /// A scaled f32 or bf16 tensor of `shape`.
    pub fn scaled(&mut self, shape: &[usize], bf16: bool, scale: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| self.draw() * scale).collect();
        if !bf16 {
            return Tensor::f32(shape.to_vec(), vals);
        }
        let bytes: Vec<u8> = vals
            .into_iter()
            .flat_map(|x| Bf16::from(x).0.to_le_bytes())
            .collect();
        Tensor::from_bytes(shape.to_vec(), DType::Bf16, &bytes)
    }

    /// A word with every bit drawn.
    pub fn word(&mut self) -> u32 {
        self.draw();
        (self.0 >> 32) as u32
    }
}
