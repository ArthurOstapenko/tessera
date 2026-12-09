//! Whole-clip Mimi 24 kHz encoder graph for Qwen3-TTS 12Hz tokenizer.

use super::CodecConfig;
use super::blocks::elu;
use crate::audio_codec::{
    FRAMES, conv1, key_port, mat_w, mul_dim, norm_w, port, stem_conv7, strided_conv, vec_w,
    whole_conv,
};
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, Graph, Mask, Pairs, Role, Shape};
use tessera_trace::{Model, Tensor};

/// Mimi 8-layer causal encoder transformer over `[2 * Frames, enc_hidden]`.
fn enc_transformer(
    m: &Model,
    mut x: Tensor,
    pos: &Tensor,
    t_len: DimExpr,
    cfg: &CodecConfig,
) -> Tensor {
    let d = cfg.enc_hidden;
    let hd = cfg.enc_head_dim;
    let q_dim = cfg.enc_heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let head_shape = Shape(vec![t_len.clone(), cfg.enc_heads.into(), hd.into()]);
    let seq_shape = Shape(vec![
        1u64.into(),
        t_len.clone(),
        cfg.enc_heads.into(),
        hd.into(),
    ]);

    for l in 0..cfg.enc_layers {
        let lp = format!("encoder.encoder_transformer.layers.{l}");
        let ln1_w = norm_w(m, &format!("{lp}.input_layernorm.weight"), d);
        let ln1_b = vec_w(m, &format!("{lp}.input_layernorm.bias"), d);
        let h1 = x.center().rms_norm(&ln1_w, cfg.enc_ln_eps).add(&ln1_b);
        let qkv_w = mat_w(m, &format!("{lp}.self_attn.qkv_proj.weight"), 3 * q_dim, d);
        let qkv = h1.matmul_rows(&qkv_w);
        let q = qkv
            .slice(1, 0u64, q_dim)
            .reshape(head_shape.clone())
            .rope(pos, cfg.enc_rope_theta, Pairs::Halves)
            .reshape(seq_shape.clone());
        let k = qkv
            .slice(1, q_dim, q_dim)
            .reshape(head_shape.clone())
            .rope(pos, cfg.enc_rope_theta, Pairs::Halves)
            .reshape(seq_shape.clone());
        let v = qkv.slice(1, 2 * q_dim, q_dim).reshape(seq_shape.clone());
        let o = m.attend(Mask::Causal, scale, [&q, &k, &v], None);
        let wo = mat_w(m, &format!("{lp}.self_attn.o_proj.weight"), d, q_dim);
        x = x.add(
            &o.reshape(Shape(vec![t_len.clone(), q_dim.into()]))
                .matmul_rows(&wo),
        );

        let ln2_w = norm_w(m, &format!("{lp}.post_attention_layernorm.weight"), d);
        let ln2_b = vec_w(m, &format!("{lp}.post_attention_layernorm.bias"), d);
        let h2 = x.center().rms_norm(&ln2_w, cfg.enc_ln_eps).add(&ln2_b);
        let fc1 = mat_w(m, &format!("{lp}.mlp.fc1.weight"), cfg.enc_ffn, d);
        let fc2 = mat_w(m, &format!("{lp}.mlp.fc2.weight"), d, cfg.enc_ffn);
        let mlp = h2.matmul_rows(&fc1).act(Act::Gelu).matmul_rows(&fc2);
        x = x.add(&mlp);
    }
    x
}

/// Traces the whole-clip Mimi 24 kHz encoder graph.
pub fn encode_program(cfg: &CodecConfig, max_frames: usize) -> Graph {
    assert!(max_frames > 0, "invalid encoder max_frames");
    let hop = cfg.frame_samples() as u64;
    let ch = cfg.enc_channels();
    let m = Model::new(vec![Dim::bounded(FRAMES, max_frames as u64)]);
    let [pcm, zero, pos, ids_k3, ids_dn] = m.entry(
        EntryKind::Forward,
        [
            port(
                Role::Ple,
                Shape(vec![FRAMES.into(), hop.into()]),
                DType::F32,
            ),
            port(Role::Ple, Shape(vec![1u64.into()]), DType::F32),
            port(Role::Positions, Shape(vec![mul_dim(FRAMES, 2)]), DType::U32),
            key_port(mul_dim(FRAMES, hop), 3),
            key_port(FRAMES.into(), 4),
        ],
    );

    // 1. Initial causal conv (`1 -> c0`, `k = 7`).
    let mut mult = hop;
    let mut x = stem_conv7(
        &m,
        &pcm,
        &zero,
        "encoder.encoder.layers.0.conv",
        mul_dim(FRAMES, mult),
        ch[0],
    );

    // 2. Four SEANet stages: ResNet block and strided downsample.
    for stage in 0..4 {
        let ic = ch[stage];
        let oc = ch[stage + 1];
        let mid = ic / cfg.enc_compress;
        let st = cfg.enc_strides[stage];
        let res_idx = stage * 3 + 1;
        let dn_idx = stage * 3 + 3;

        let h = elu(&x);
        let h = whole_conv(
            &m,
            &zero,
            &h,
            &ids_k3,
            mult == hop,
            &format!("encoder.encoder.layers.{res_idx}.block.1.conv"),
            mul_dim(FRAMES, mult),
            mid,
            ic,
            3,
            1,
        );
        let h = elu(&h);
        let h = conv1(
            &m,
            &h,
            &format!("encoder.encoder.layers.{res_idx}.block.3.conv"),
            ic,
            mid,
        );
        x = x.add(&h);

        let h = elu(&x);
        let next_mult = mult / st;
        x = strided_conv(
            &m,
            &zero,
            &h,
            &format!("encoder.encoder.layers.{dn_idx}.conv"),
            mul_dim(FRAMES, mult),
            mul_dim(FRAMES, next_mult),
            ic,
            oc,
            st,
        );
        mult = next_mult;
    }

    // 3. Final SEANet ELU and causal conv (`k = 3`).
    let h = elu(&x);
    let x = whole_conv(
        &m,
        &zero,
        &h,
        &ids_k3,
        false,
        "encoder.encoder.layers.14.conv",
        mul_dim(FRAMES, mult),
        cfg.enc_hidden,
        ch[4],
        3,
        1,
    );

    // 4. Eight-layer causal Mimi encoder transformer at 25 Hz.
    let x = enc_transformer(&m, x, &pos, mul_dim(FRAMES, mult), cfg);

    // 5. Replicate-padded stride-2 downsample (`25 Hz -> 12.5 Hz`).
    let d = cfg.enc_hidden;
    let w_dn = mat_w(&m, "encoder.downsample.conv.weight", d, 4 * d);
    let latent = x
        .gather(&ids_dn)
        .reshape(Shape(vec![FRAMES.into(), (4 * d).into()]))
        .matmul_rows(&w_dn);
    m.finish([(Role::Logits, &latent)])
}
