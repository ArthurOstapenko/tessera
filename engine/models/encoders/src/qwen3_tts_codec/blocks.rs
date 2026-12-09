//! Model-specific graph building blocks for Qwen3-TTS codec and speaker encoder.

use crate::audio_codec::{mat_w, vec_w};
use tessera_graph::{Act, DimExpr, Shape};
use tessera_trace::{Model, Tensor};

/// Exact ELU (`alpha = 1`) composed from clamps and `Act::Exp`.
pub(crate) fn elu(x: &Tensor) -> Tensor {
    let pos = x.max(0.0);
    let neg = x.min(0.0).act(Act::Exp).shift(-1.0);
    pos.add(&neg)
}

/// Reflect-padded dilated Conv1d over `[T, ci]` via tap indices.
pub(crate) fn reflect_conv(
    m: &Model,
    x: &Tensor,
    ids: &Tensor,
    prefix: &str,
    t_len: DimExpr,
    [co, ci, taps]: [u64; 3],
) -> Tensor {
    let w = mat_w(m, &format!("{prefix}.weight"), co, taps * ci);
    let b = vec_w(m, &format!("{prefix}.bias"), co);
    x.gather(ids)
        .reshape(Shape(vec![t_len, (taps * ci).into()]))
        .matmul_rows(&w)
        .add(&b)
}
