//! ECAPA-TDNN speaker encoder graph for Qwen3-TTS Base voice cloning.

use super::SpeakerConfig;
use super::blocks::reflect_conv;
use crate::audio_codec::{FRAMES, concat_tree, conv1, port};
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, Graph, Role, Shape};
use tessera_trace::{Model, Tensor};

/// Positive square root with `1e-12` variance floor.
fn safe_std(var: &Tensor) -> Tensor {
    var.max(1e-12).scale(1e6).act(Act::SignedSqrt).scale(1e-3)
}

/// One SE-Res2Net block with reflect-padded dilated sub-bands and SE gate.
fn se_res2net(
    m: &Model,
    x: &Tensor,
    ids: &Tensor,
    prefix: &str,
    in_c: u64,
    out_c: u64,
    cfg: &SpeakerConfig,
) -> Tensor {
    let t_len: DimExpr = FRAMES.into();
    let h = conv1(m, x, &format!("{prefix}.tdnn1.conv"), out_c, in_c).act(Act::Relu);

    let scale = cfg.res2net_scale;
    let sub = out_c / scale;
    let mut parts: Vec<Tensor> = Vec::with_capacity(scale as usize);
    for s in 0..scale {
        let chunk = h.slice(1, s * sub, sub);
        let out_part = if s == 0 {
            chunk
        } else {
            let inp = if s == 1 {
                chunk
            } else {
                chunk.add(&parts[(s - 1) as usize])
            };
            let bp = format!("{prefix}.res2net_block.blocks.{}.conv", s - 1);
            reflect_conv(m, &inp, ids, &bp, t_len.clone(), [sub, sub, 3]).act(Act::Relu)
        };
        parts.push(out_part);
    }
    let h = concat_tree(parts);
    let h = conv1(m, &h, &format!("{prefix}.tdnn2.conv"), out_c, out_c).act(Act::Relu);

    let g = h.mean(0).reshape(Shape(vec![1u64.into(), out_c.into()]));
    let g = conv1(
        m,
        &g,
        &format!("{prefix}.se_block.conv1"),
        cfg.se_channels,
        out_c,
    )
    .act(Act::Relu);
    let g = conv1(
        m,
        &g,
        &format!("{prefix}.se_block.conv2"),
        out_c,
        cfg.se_channels,
    )
    .act(Act::Sigmoid)
    .expand(0, t_len);
    x.add(&h.mul(&g))
}

/// Attentive statistics pooling over `[Frames, c]` producing `[1, 2 * c]`.
fn attentive_pool(m: &Model, x: &Tensor, c: u64, attn_c: u64) -> Tensor {
    let t_len: DimExpr = FRAMES.into();
    let mu = x
        .mean(0)
        .reshape(Shape(vec![1u64.into(), c.into()]))
        .expand(0, t_len.clone());
    let diff = x.add(&mu.scale(-1.0));
    let sd = safe_std(&diff.mul(&diff).mean(0))
        .reshape(Shape(vec![1u64.into(), c.into()]))
        .expand(0, t_len.clone());
    let ctx = concat_tree(vec![x.clone(), mu, sd]);
    let score = conv1(m, &ctx, "speaker_encoder.asp.tdnn.conv", attn_c, 3 * c)
        .act(Act::Relu)
        .act(Act::Tanh);
    let logits = conv1(m, &score, "speaker_encoder.asp.conv", c, attn_c);

    // Softmax over time axis, then weighted mean and std.
    let w = logits.permute(&[1, 0]).softmax();
    let x_t = x.permute(&[1, 0]);
    let w_mean = x_t.mix(1, &w);
    let mean_exp = w_mean
        .reshape(Shape(vec![c.into(), 1u64.into()]))
        .expand(1, t_len);
    let diff_w = x_t.add(&mean_exp.scale(-1.0));
    let w_std = safe_std(&diff_w.mul(&diff_w).mix(1, &w));
    w_mean
        .concat(&w_std)
        .reshape(Shape(vec![1u64.into(), (2 * c).into()]))
}

/// Traces the ECAPA-TDNN speaker encoder graph.
pub fn speaker_program(cfg: &SpeakerConfig, max_frames: usize) -> Graph {
    assert!(max_frames > 0, "invalid speaker encoder max_frames");
    let m = Model::new(vec![Dim::bounded(FRAMES, max_frames as u64)]);
    let [mels, ids_k5, ids_d2, ids_d3, ids_d4] = m.entry(
        EntryKind::Forward,
        [
            port(
                Role::Ple,
                Shape(vec![FRAMES.into(), cfg.mel_dim.into()]),
                DType::F32,
            ),
            port(
                Role::Keys,
                Shape(vec![FRAMES.into(), cfg.kernels[0].into()]),
                DType::U32,
            ),
            port(
                Role::Keys,
                Shape(vec![FRAMES.into(), 3u64.into()]),
                DType::U32,
            ),
            port(
                Role::Keys,
                Shape(vec![FRAMES.into(), 3u64.into()]),
                DType::U32,
            ),
            port(
                Role::Keys,
                Shape(vec![FRAMES.into(), 3u64.into()]),
                DType::U32,
            ),
        ],
    );

    let b0 = reflect_conv(
        &m,
        &mels,
        &ids_k5,
        "speaker_encoder.blocks.0.conv",
        FRAMES.into(),
        [cfg.channels[0], cfg.mel_dim, cfg.kernels[0]],
    )
    .act(Act::Relu);

    let dil_ids = [&ids_d2, &ids_d3, &ids_d4];
    let mut cur = b0;
    let mut outs = Vec::with_capacity(3);
    for (idx, ids) in dil_ids.into_iter().enumerate() {
        let block = idx + 1;
        cur = se_res2net(
            &m,
            &cur,
            ids,
            &format!("speaker_encoder.blocks.{block}"),
            cfg.channels[block - 1],
            cfg.channels[block],
            cfg,
        );
        outs.push(cur.clone());
    }

    let mfa_c = cfg.channels[4];
    let cat = concat_tree(outs);
    let mfa = conv1(&m, &cat, "speaker_encoder.mfa.conv", mfa_c, mfa_c).act(Act::Relu);
    let pooled = attentive_pool(&m, &mfa, mfa_c, cfg.attention_channels);
    let emb = conv1(&m, &pooled, "speaker_encoder.fc", cfg.enc_dim, 2 * mfa_c)
        .reshape(Shape(vec![cfg.enc_dim.into()]));
    m.finish([(Role::Logits, &emb)])
}
