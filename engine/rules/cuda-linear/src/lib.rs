//! CUDA MXFP8 and linear lowering rules.

#[cfg(test)]
mod bounds_test;
mod mxfp8_decode;
mod mxfp8_k32;
mod mxfp8_narrow;
pub mod mxfp8_prefill;
mod q8_narrow;

pub use mxfp8_decode::{dec_mid_bf16, decode_launches};
pub(crate) use tessera_device::{
    MatmulSite, flag, form_bf16 as plain_bf16, match_matmul_with, module_text as kernel_text,
};
use tessera_graph::{Act, Op, Stage};
use tessera_lower::{Shape, T, Term, Tree};

tessera_kernel_registry::kernel_header!("cuda-linear", "mxfp8_k32_tc.cuh");
tessera_kernel_registry::kernel_header!("cuda-linear", "linear_util.cuh");

/// Included texts for `device_module!` files that use the shared helpers.
pub const LINEAR_UTIL: &[(&str, &str)] = &[("linear_util.cuh", include_str!("linear_util.cuh"))];
/// Included texts for the prefill matmul files.
pub(crate) const PREFILL_UTIL: &[(&str, &str)] = &[
    LINEAR_UTIL[0],
    tessera_device_linear::MX8_128_OPS,
    ("prefill_util.cuh", include_str!("prefill_util.cuh")),
];

/// Checks the CUDA grid dimensions and the flattened block count.
pub fn check_grid(grid: Shape) -> Option<()> {
    let Shape::Grid { across, down, .. } = grid else {
        return None;
    };
    i32::try_from(across).ok()?;
    u16::try_from(down).ok()?;
    u32::try_from(across.checked_mul(down)?).ok()?;
    Some(())
}

/// Matches `ReLU^2` or `ReLU(cap * tanh(x / cap))^2` over an unshared matmul.
pub fn match_clamped_relu2(tree: &Tree, at: T) -> Option<(T, bool, u32)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.args.len() != 2 || node.args[0] != node.args[1]
    {
        return None;
    }
    let relu = node.args[0];
    let rnode = tree.node(relu);
    if !tree.joins_square(relu) || rnode.term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    let relu_bf16 = plain_bf16(rnode.form)?;
    let &src = rnode.args.first()?;
    let (mat, clamp_bits) = match tessera_lower::sites::Coded::softcap(tree, src) {
        Some((x, cap)) => (x, cap.to_bits()),
        None => (src, 0),
    };
    if tree.root(mat) || tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    let mat_bf16 = plain_bf16(tree.node(mat).form)?;
    Some((mat, mat_bf16 || relu_bf16, clamp_bits))
}
