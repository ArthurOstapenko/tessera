//! Shared graph building blocks for `modded_dac`.

use super::{Config, weight_path};
use tessera_graph::{Act, DType, DimExpr, Shape, TensorType};
use tessera_trace::{Model, Norm, Tensor};

/// Declares a float weight tensor by dotted name.
pub(crate) fn weight(m: &Model, name: &str, shape: &[u64]) -> Tensor {
    let dims: Vec<DimExpr> = shape.iter().copied().map(DimExpr::Const).collect();
    m.weight(&weight_path(name), TensorType::new(Shape(dims), DType::F32))
}

/// Declares a 1-D vector weight of length `c`.
pub(crate) fn vec_w(m: &Model, name: &str, c: u64) -> Tensor {
    weight(m, name, &[c])
}

/// Declares a `[out, inp]` matrix weight.
pub(crate) fn mat_w(m: &Model, name: &str, out: u64, inp: u64) -> Tensor {
    weight(m, name, &[out, inp])
}

/// Declares a 1-D norm gain weight.
pub(crate) fn norm_w(m: &Model, name: &str, c: u64) -> Norm {
    Norm::of(vec_w(m, name, c))
}

/// Snake activation `x + sin(alpha * x)^2 / (alpha + 1e-9)`.
pub(crate) fn snake(m: &Model, x: &Tensor, prefix: &str, c: u64) -> Tensor {
    let alpha = vec_w(m, &format!("{prefix}.alpha"), c);
    let inv = vec_w(m, &format!("{prefix}.inv_alpha"), c);
    let s = x.mul(&alpha).sin();
    x.add(&s.mul(&s).mul(&inv))
}

/// Pointwise 1x1 conv `x @ W^T + bias`.
pub(crate) fn conv1(m: &Model, x: &Tensor, prefix: &str, co: u64, ci: u64) -> Tensor {
    let w = mat_w(m, &format!("{prefix}.weight"), co, ci);
    let b = vec_w(m, &format!("{prefix}.bias"), co);
    x.matmul_rows(&w).add(&b)
}

/// Dilated causal Conv1d over pre-padded `x_pad` along `time_axis`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_taps(
    m: &Model,
    x_pad: &Tensor,
    prefix: &str,
    t_len: DimExpr,
    co: u64,
    ci: u64,
    taps: u64,
    dilation: u64,
    time_axis: u32,
) -> Tensor {
    let mut acc: Option<Tensor> = None;
    for k in 0..taps {
        let w = mat_w(m, &format!("{prefix}.weight.tap.{k}"), co, ci);
        let prod = x_pad
            .slice(time_axis, k * dilation, t_len.clone())
            .matmul_rows(&w);
        acc = Some(match acc {
            None => prod,
            Some(prev) => prev.add(&prod),
        });
    }
    let b = vec_w(m, &format!("{prefix}.bias"), co);
    acc.expect("taps >= 1").add(&b)
}

/// ConvNeXt post-depthwise MLP, LayerScale gamma, and residual add.
pub(crate) fn convnext_tail(
    m: &Model,
    x: &Tensor,
    dw: &Tensor,
    prefix: &str,
    c: u64,
    eps: f32,
) -> Tensor {
    let dw_b = vec_w(m, &format!("{prefix}.dwconv.conv.bias"), c);
    let ln_w = norm_w(m, &format!("{prefix}.norm.weight"), c);
    let ln_b = vec_w(m, &format!("{prefix}.norm.bias"), c);
    let pw1_w = mat_w(m, &format!("{prefix}.pwconv1.weight"), 4 * c, c);
    let pw1_b = vec_w(m, &format!("{prefix}.pwconv1.bias"), 4 * c);
    let pw2_w = mat_w(m, &format!("{prefix}.pwconv2.weight"), c, 4 * c);
    let pw2_b = vec_w(m, &format!("{prefix}.pwconv2.bias"), c);
    let gamma = vec_w(m, &format!("{prefix}.gamma"), c);
    let h = dw.add(&dw_b).center().rms_norm(&ln_w, eps).add(&ln_b);
    let h = h.matmul_rows(&pw1_w).add(&pw1_b).act(Act::Gelu);
    let h = h.matmul_rows(&pw2_w).add(&pw2_b).mul(&gamma);
    x.add(&h)
}

/// Applies interleaved RoPE using `[rows, heads, half]` cos/sin tables.
fn apply_rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rows: DimExpr,
    heads: u64,
    hd: u64,
) -> Tensor {
    let half = hd / 2;
    let pairs = x.reshape(Shape(vec![
        rows.clone(),
        heads.into(),
        half.into(),
        2u64.into(),
    ]));
    let even =
        pairs
            .slice(3, 0u64, 1u64)
            .reshape(Shape(vec![rows.clone(), heads.into(), half.into()]));
    let odd =
        pairs
            .slice(3, 1u64, 1u64)
            .reshape(Shape(vec![rows.clone(), heads.into(), half.into()]));
    let re = even
        .mul(cos)
        .add(&odd.mul(sin).scale(-1.0))
        .reshape(Shape(vec![
            rows.clone(),
            heads.into(),
            half.into(),
            1u64.into(),
        ]));
    let im = even.mul(sin).add(&odd.mul(cos)).reshape(Shape(vec![
        rows.clone(),
        heads.into(),
        half.into(),
        1u64.into(),
    ]));
    re.concat(&im)
        .reshape(Shape(vec![rows, heads.into(), hd.into()]))
}

/// Transformer QKV projection and interleaved RoPE on `[rows, latent]`.
pub(crate) fn qkv_proj(
    m: &Model,
    x: &Tensor,
    prefix: &str,
    cfg: &Config,
    rows: DimExpr,
    [cos, sin]: [&Tensor; 2],
) -> [Tensor; 3] {
    let d = cfg.latent;
    let hd = cfg.head_dim();
    let norm = norm_w(m, &format!("{prefix}.attention_norm.weight"), d);
    let wqkv = mat_w(m, &format!("{prefix}.attention.wqkv.weight"), 3 * d, d);
    let qkv = x.rms_norm(&norm, cfg.rms_eps).matmul_rows(&wqkv);
    let head_shape = Shape(vec![rows.clone(), cfg.heads.into(), hd.into()]);
    let q = apply_rope(
        &qkv.slice(1, 0u64, d).reshape(head_shape.clone()),
        cos,
        sin,
        rows.clone(),
        cfg.heads,
        hd,
    );
    let k = apply_rope(
        &qkv.slice(1, d, d).reshape(head_shape.clone()),
        cos,
        sin,
        rows,
        cfg.heads,
        hd,
    );
    let v = qkv.slice(1, 2 * d, d).reshape(head_shape);
    [q, k, v]
}

/// Transformer output projection, LayerScale gamma, and residual add.
pub(crate) fn attn_out(
    m: &Model,
    x: &Tensor,
    o: &Tensor,
    prefix: &str,
    d: u64,
    rows: DimExpr,
) -> Tensor {
    let wo = mat_w(m, &format!("{prefix}.attention.wo.weight"), d, d);
    let gamma = vec_w(m, &format!("{prefix}.attention_layer_scale.gamma"), d);
    let proj = o.reshape(Shape(vec![rows, d.into()])).matmul_rows(&wo);
    x.add(&proj.mul(&gamma))
}

/// Transformer SwiGLU FFN with LayerScale gamma and residual add.
pub(crate) fn ffn_block(m: &Model, x: &Tensor, prefix: &str, cfg: &Config) -> Tensor {
    let d = cfg.latent;
    let ffn = cfg.ffn;
    let norm = norm_w(m, &format!("{prefix}.ffn_norm.weight"), d);
    let w1 = mat_w(m, &format!("{prefix}.feed_forward.w1.weight"), ffn, d);
    let w3 = mat_w(m, &format!("{prefix}.feed_forward.w3.weight"), ffn, d);
    let w2 = mat_w(m, &format!("{prefix}.feed_forward.w2.weight"), d, ffn);
    let gamma = vec_w(m, &format!("{prefix}.ffn_layer_scale.gamma"), d);
    let h = x.rms_norm(&norm, cfg.rms_eps);
    let gate = h.matmul_rows(&w1).act(Act::Silu).mul(&h.matmul_rows(&w3));
    x.add(&gate.matmul_rows(&w2).mul(&gamma))
}

/// Joins tensors along their last axis via a balanced tree.
pub(crate) fn concat_tree(mut parts: Vec<Tensor>) -> Tensor {
    assert!(!parts.is_empty(), "concat needs at least one tensor");
    while parts.len() > 1 {
        let mut next = Vec::with_capacity(parts.len().div_ceil(2));
        let mut iter = parts.into_iter();
        while let Some(a) = iter.next() {
            match iter.next() {
                Some(b) => next.push(a.concat(&b)),
                None => next.push(a),
            }
        }
        parts = next;
    }
    parts.pop().expect("non-empty")
}
