//! Model-specific graph building blocks for `modded_dac`.

use super::Config;
use crate::audio_codec::{mat_w, norm_w, snake_with};
use tessera_graph::{Act, DimExpr, Pairs, Shape};
use tessera_trace::{Model, Tensor};

/// Snake activation `x + sin(alpha * x)^2 / (alpha + 1e-9)`.
pub(crate) fn snake(m: &Model, x: &Tensor, prefix: &str, c: u64) -> Tensor {
    snake_with(m, x, prefix, "alpha", "inv_alpha", c)
}

/// Transformer QKV projection and interleaved RoPE on `[rows, latent]`.
pub(crate) fn qkv_proj(
    m: &Model,
    x: &Tensor,
    prefix: &str,
    cfg: &Config,
    rows: DimExpr,
    pos: &Tensor,
) -> [Tensor; 3] {
    let d = cfg.latent;
    let hd = cfg.head_dim();
    let norm = norm_w(m, &format!("{prefix}.attention_norm.weight"), d);
    let wqkv = mat_w(m, &format!("{prefix}.attention.wqkv.weight"), 3 * d, d);
    let qkv = x.rms_norm(&norm, cfg.rms_eps).matmul_rows(&wqkv);
    let head_shape = Shape(vec![rows, cfg.heads.into(), hd.into()]);
    let q = qkv.slice(1, 0u64, d).reshape(head_shape.clone()).rope(
        pos,
        cfg.rope_theta,
        Pairs::Adjacent,
    );
    let k =
        qkv.slice(1, d, d)
            .reshape(head_shape.clone())
            .rope(pos, cfg.rope_theta, Pairs::Adjacent);
    let v = qkv.slice(1, 2 * d, d).reshape(head_shape);
    [q, k, v]
}

/// Transformer output projection with folded LayerScale and residual add.
pub(crate) fn attn_out(
    m: &Model,
    x: &Tensor,
    o: &Tensor,
    prefix: &str,
    d: u64,
    rows: DimExpr,
) -> Tensor {
    let wo = mat_w(m, &format!("{prefix}.attention.wo.weight"), d, d);
    let proj = o.reshape(Shape(vec![rows, d.into()])).matmul_rows(&wo);
    x.add(&proj)
}

/// Transformer SwiGLU FFN with folded LayerScale and residual add.
pub(crate) fn ffn_block(m: &Model, x: &Tensor, prefix: &str, cfg: &Config) -> Tensor {
    let d = cfg.latent;
    let ffn = cfg.ffn;
    let norm = norm_w(m, &format!("{prefix}.ffn_norm.weight"), d);
    let w1 = mat_w(m, &format!("{prefix}.feed_forward.w1.weight"), ffn, d);
    let w3 = mat_w(m, &format!("{prefix}.feed_forward.w3.weight"), ffn, d);
    let w2 = mat_w(m, &format!("{prefix}.feed_forward.w2.weight"), d, ffn);
    let h = x.rms_norm(&norm, cfg.rms_eps);
    let gate = h.matmul_rows(&w1).act(Act::Silu).mul(&h.matmul_rows(&w3));
    x.add(&gate.matmul_rows(&w2))
}
