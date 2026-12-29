//! Shared prefill trellis MoE test helpers and rule-crate registrations.
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{Platform, Settings};
use tessera_rule_cases::testing::trellis::{MoeSpec, live_fp16_cuda};
pub fn spec_dims(experts: usize, top_k: usize, hidden: usize, ffn: usize, out: usize) -> MoeSpec {
    let mut s = MoeSpec::default();
    (s.experts, s.top_k, s.hidden, s.ffn, s.out_dim) = (experts, top_k, hidden, ffn, out);
    s
}
pub fn live_mx8_cuda() -> Option<(Settings, Platform)> {
    live_fp16_cuda().filter(|c| c.1.row.as_ref().is_some_and(|r| r.mxfp8_tile.is_some()))
}
pub fn perm_rows<T: Copy>(src: &[T], perm: &[usize], width: usize) -> Vec<T> {
    perm.iter()
        .flat_map(|&r| src[r * width..(r + 1) * width].iter().copied())
        .collect()
}
/// Skewed routing: expert 0 exceeds 64 rows, expert 4 empty.
pub fn skewed(rows: usize) -> (Vec<u32>, Vec<f32>) {
    let picks = (0..rows)
        .flat_map(|r| [0u32, (1 + (r % 3)) as u32, if r % 11 == 0 { 5 } else { 2 }])
        .collect();
    let wts = (0..rows * 3).map(|i| 0.2 + 0.1 * (i % 5) as f32).collect();
    (picks, wts)
}
