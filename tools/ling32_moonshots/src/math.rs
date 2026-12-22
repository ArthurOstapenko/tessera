//! PRNG, outward IEEE-754 rounding, BF16, FWHT-64, and linear algebra.

use tessera_engine_hooks::sample::splitmix64;

/// Deterministic SplitMix64 generator for reproducible randomized verification.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Seeds a deterministic generator from `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64-bit pseudorandom word.
    pub fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.state)
    }

    /// Strict open-interval uniform in `(0, 1)` using exact 52-bit midpoints.
    pub fn uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 12;
        (bits as f64 + 0.5) * (1.0 / ((1u64 << 52) as f64))
    }

    /// Standard normal variate via Box-Muller.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

/// Sequential F32 dot product.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}
