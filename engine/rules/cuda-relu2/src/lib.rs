//! CUDA fused ReLU^2 rotated trellis MoE kernels: prefill and decode.

pub(crate) use tessera_lower::plan_target;

#[cfg(test)]
mod bounds_test;
mod relu2;
mod trellis_relu2;
