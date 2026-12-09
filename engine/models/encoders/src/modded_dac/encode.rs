//! Whole-clip reference-voice encoder graph for `modded_dac`.

use super::blocks::{
    attn_out, concat_tree, conv_near, conv1, convnext_tail, ffn_block, mat_w, norm_w, qkv_proj,
    snake, vec_w, weight,
};
use super::{Config, FRAMES};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, Mask, Port, Role, Shape, TensorType};
use tessera_trace::{Model, Tensor};

fn port(role: Role, shape: impl Into<Shape>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

fn mul_frames(factor: u64) -> DimExpr {
    if factor == 1 {
        FRAMES.into()
    } else {
        DimExpr::from(FRAMES) * factor
    }
}

/// Prepends `pad` zero frames to `[T, c]`.
fn zero_pad(zero: &Tensor, x: &Tensor, t_len: DimExpr, pad: u64, c: u64) -> Tensor {
    let left = zero.expand(0, pad * c);
    let flat = x.reshape(Shape(vec![t_len.clone() * c]));
    left.concat(&flat)
        .reshape(Shape(vec![t_len + pad, c.into()]))
}

/// Whole-sequence causal Conv1d over `[T, ci]`.
#[allow(clippy::too_many_arguments)]
fn whole_conv(
    m: &Model,
    zero: &Tensor,
    x: &Tensor,
    ids_full: &Tensor,
    full_len: bool,
    prefix: &str,
    t_len: DimExpr,
    co: u64,
    ci: u64,
    taps: u64,
    dilation: u64,
) -> Tensor {
    let pad = (taps - 1) * dilation;
    let x_pad = zero_pad(zero, x, t_len.clone(), pad, ci).reshape(Shape(vec![
        1u64.into(),
        t_len.clone() + pad,
        ci.into(),
    ]));
    let ids = if full_len {
        ids_full.clone()
    } else {
        ids_full.slice(0, 0u64, t_len.clone())
    };
    conv_near(
        m,
        &x_pad,
        &ids,
        prefix,
        1u64.into(),
        t_len.clone(),
        co,
        ci,
        taps,
    )
    .reshape(Shape(vec![t_len, co.into()]))
}

/// Strided causal Conv1d (`k = 2 * s`, `stride = s`, `pad = s`).
#[allow(clippy::too_many_arguments)]
fn strided_conv(
    m: &Model,
    zero: &Tensor,
    x: &Tensor,
    prefix: &str,
    t_in: DimExpr,
    t_out: DimExpr,
    ci: u64,
    co: u64,
    s: u64,
) -> Tensor {
    let x_pad = zero_pad(zero, x, t_in.clone(), s, ci);
    let w_lo = mat_w(m, &format!("{prefix}.weight.lo"), co, s * ci);
    let w_hi = mat_w(m, &format!("{prefix}.weight.hi"), co, s * ci);
    let b = vec_w(m, &format!("{prefix}.bias"), co);
    let lo = x_pad
        .slice(0, 0u64, t_in.clone())
        .reshape(Shape(vec![t_out.clone(), (s * ci).into()]));
    let hi = x_pad
        .slice(0, s, t_in)
        .reshape(Shape(vec![t_out, (s * ci).into()]));
    lo.matmul_rows(&w_lo).add(&hi.matmul_rows(&w_hi)).add(&b)
}

/// Whole-sequence causal sliding-window transformer over `[T, latent]`.
#[allow(clippy::too_many_arguments)]
fn whole_xf(
    m: &Model,
    mut x: Tensor,
    prefix: &str,
    layers: usize,
    window: u64,
    t_len: DimExpr,
    pos: &Tensor,
    cfg: &Config,
) -> Tensor {
    let d = cfg.latent;
    let hd = cfg.head_dim();
    let scale = 1.0 / (hd as f32).sqrt();
    let seq_shape = Shape(vec![
        1u64.into(),
        t_len.clone(),
        cfg.heads.into(),
        hd.into(),
    ]);
    for l in 0..layers {
        let lp = format!("{prefix}.layers.{l}");
        let [q, k, v] = qkv_proj(m, &x, &lp, cfg, t_len.clone(), pos);
        let o = m.attend(
            Mask::Back(window - 1),
            scale,
            [
                &q.reshape(seq_shape.clone()),
                &k.reshape(seq_shape.clone()),
                &v.reshape(seq_shape.clone()),
            ],
            None,
        );
        x = attn_out(m, &x, &o, &lp, d, t_len.clone());
        x = ffn_block(m, &x, &lp, cfg);
    }
    let norm = norm_w(m, &format!("{prefix}.norm.weight"), d);
    x.rms_norm(&norm, cfg.rms_eps)
}

/// Traces the whole-clip `modded_dac` encoder graph (`pcm -> latent`).
pub fn encode_program(cfg: &Config, max_frames: usize) -> Graph {
    assert!(max_frames > 0, "invalid encoder max_frames");
    let hop = cfg.frame_samples() as u64;
    let d = cfg.latent;
    let m = Model::new(vec![Dim::bounded(FRAMES, max_frames as u64)]);
    let [pcm, zero, enc_pos, ids_d0, ids_d1, ids_d2, ids_k3] = m.entry(
        EntryKind::Forward,
        [
            port(
                Role::Ple,
                Shape(vec![FRAMES.into(), hop.into()]),
                DType::F32,
            ),
            port(Role::Ple, Shape(vec![1u64.into()]), DType::F32),
            port(Role::Positions, Shape(vec![mul_frames(4)]), DType::U32),
            port(
                Role::Keys,
                Shape(vec![mul_frames(hop), 7u64.into()]),
                DType::U32,
            ),
            port(
                Role::Keys,
                Shape(vec![mul_frames(hop), 7u64.into()]),
                DType::U32,
            ),
            port(
                Role::Keys,
                Shape(vec![mul_frames(hop), 7u64.into()]),
                DType::U32,
            ),
            port(
                Role::Keys,
                Shape(vec![mul_frames(4), 3u64.into()]),
                DType::U32,
            ),
        ],
    );
    let ids_dil = [&ids_d0, &ids_d1, &ids_d2];
    let pre_pos = enc_pos.slice(0, 0u64, FRAMES);

    // 1. encoder.block.0: CausalConv1d(1 -> c0, k=7, pad=6).
    let mut mult = hop;
    let flat = pcm.reshape(Shape(vec![mul_frames(mult)]));
    let padded = zero.expand(0, 6u64).concat(&flat);
    let cols: Vec<Tensor> = (0..7u64)
        .map(|k| {
            padded
                .slice(0, k, mul_frames(mult))
                .reshape(Shape(vec![mul_frames(mult), 1u64.into()]))
        })
        .collect();
    let in_w = mat_w(&m, "encoder.block.0.conv.weight", cfg.enc_channels[0], 7);
    let in_b = vec_w(&m, "encoder.block.0.conv.bias", cfg.enc_channels[0]);
    let mut x = concat_tree(cols).matmul_rows(&in_w).add(&in_b);

    // 2. encoder.block.{1..4} with dilated ResUnits and strided convs.
    for b in 0..4 {
        let ic = cfg.enc_channels[b];
        let oc = cfg.enc_channels[b + 1];
        let st = cfg.enc_strides[b];
        let blk = format!("encoder.block.{}.block", b + 1);
        for (r, &dil) in cfg.dilations.iter().enumerate() {
            let ru = format!("{blk}.{r}.block");
            let h = snake(&m, &x, &format!("{ru}.0"), ic);
            let h = whole_conv(
                &m,
                &zero,
                &h,
                ids_dil[r],
                mult == hop,
                &format!("{ru}.1.conv"),
                mul_frames(mult),
                ic,
                ic,
                7,
                dil,
            );
            let h = snake(&m, &h, &format!("{ru}.2"), ic);
            let h = conv1(&m, &h, &format!("{ru}.3.conv"), ic, ic);
            x = x.add(&h);
        }
        let h = snake(&m, &x, &format!("{blk}.3"), ic);
        let next_mult = mult / st;
        x = strided_conv(
            &m,
            &zero,
            &h,
            &format!("{blk}.4.conv"),
            mul_frames(mult),
            mul_frames(next_mult),
            ic,
            oc,
            st,
        );
        mult = next_mult;
        if b == 3 {
            x = whole_xf(
                &m,
                x,
                "encoder.block.4.block.5",
                cfg.enc_layers,
                cfg.enc_window,
                mul_frames(mult),
                &enc_pos,
                cfg,
            );
        }
    }

    // 3. encoder.block.5..6: Snake + CausalConv1d(k=3, pad=2).
    let h = snake(&m, &x, "encoder.block.5", d);
    x = whole_conv(
        &m,
        &zero,
        &h,
        &ids_k3,
        true,
        "encoder.block.6.conv",
        mul_frames(mult),
        d,
        d,
        3,
        1,
    );

    // 4. quantizer.downsample.{0,1}: stride-2 conv + ConvNeXt.
    for u in 0..2 {
        let w = mat_w(
            &m,
            &format!("quantizer.downsample.{u}.0.conv.weight"),
            d,
            2 * d,
        );
        let b = vec_w(&m, &format!("quantizer.downsample.{u}.0.conv.bias"), d);
        mult /= 2;
        x = x
            .reshape(Shape(vec![mul_frames(mult), (2 * d).into()]))
            .matmul_rows(&w)
            .add(&b);
        let cn = format!("quantizer.downsample.{u}.1");
        let dw_w = weight(&m, &format!("{cn}.dwconv.conv.weight"), &[d, 7]);
        let dw = x
            .reshape(Shape(vec![1u64.into(), mul_frames(mult), d.into()]))
            .conv_dynamic(&dw_w, 1)
            .reshape(Shape(vec![mul_frames(mult), d.into()]));
        x = convnext_tail(&m, &x, &dw, &cn, d, cfg.ln_eps);
    }

    // 5. quantizer.pre_module: 8-layer window-128 causal transformer.
    let latent = whole_xf(
        &m,
        x,
        "quantizer.pre_module",
        cfg.pre_layers,
        cfg.post_window,
        mul_frames(mult),
        &pre_pos,
        cfg,
    );
    m.finish([(Role::Logits, &latent)])
}
