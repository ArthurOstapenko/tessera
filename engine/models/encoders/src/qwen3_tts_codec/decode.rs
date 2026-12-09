//! Stateful streaming decoder graph for Qwen3-TTS 12Hz tokenizer.

use super::CodecConfig;
use crate::audio_codec::{
    BATCH, BigVganSpec, DecoderEntrySpec, STRIDE, StatePack, TailCursor, batch_rows, bigvgan_tail,
    causal_conv, convnext_upsample, decoder_entry, mat_w, norm_w, vec_w, weight,
};
use tessera_graph::{Act, DType, DimName, Graph, Mask, Pairs, Role, Shape, TensorType};
use tessera_trace::{Model, Tensor};

/// Sliding-window 8-layer pre-transformer over `[Batch * Stride, latent]`.
fn pre_transformer(
    m: &Model,
    x_in: &Tensor,
    slots: &Tensor,
    pos: &Tensor,
    cfg: &CodecConfig,
) -> Tensor {
    let h_dim = cfg.pre_hidden;
    let q_dim = cfg.pre_heads * cfg.pre_head_dim;
    let rows = batch_rows(1);
    let in_w = mat_w(
        m,
        "decoder.pre_transformer.input_proj.weight",
        h_dim,
        cfg.latent,
    );
    let in_b = vec_w(m, "decoder.pre_transformer.input_proj.bias", h_dim);
    let mut x = x_in
        .reshape(Shape(vec![rows.clone(), cfg.latent.into()]))
        .matmul_rows(&in_w)
        .add(&in_b);

    let scale = 1.0 / (cfg.pre_head_dim as f32).sqrt();
    let head_shape = Shape(vec![
        rows.clone(),
        cfg.pre_heads.into(),
        cfg.pre_head_dim.into(),
    ]);
    let kv_ty = TensorType::new(
        Shape(vec![
            DimName::Seqs.into(),
            DimName::Context.into(),
            cfg.pre_heads.into(),
            cfg.pre_head_dim.into(),
        ]),
        DType::F32,
    );
    for l in 0..cfg.pre_layers {
        let lp = format!("decoder.pre_transformer.layers.{l}");
        let ln1 = norm_w(m, &format!("{lp}.input_layernorm.weight"), h_dim);
        let qkv_w = mat_w(
            m,
            &format!("{lp}.self_attn.qkv_proj.weight"),
            3 * q_dim,
            h_dim,
        );
        let qkv = x.rms_norm(&ln1, cfg.rms_eps).matmul_rows(&qkv_w);
        let q = qkv.slice(1, 0u64, q_dim).reshape(head_shape.clone()).rope(
            pos,
            cfg.rope_theta,
            Pairs::Halves,
        );
        let k = qkv.slice(1, q_dim, q_dim).reshape(head_shape.clone()).rope(
            pos,
            cfg.rope_theta,
            Pairs::Halves,
        );
        let v = qkv.slice(1, 2 * q_dim, q_dim).reshape(head_shape.clone());
        let k_kept = m.kept(kv_ty.clone());
        let v_kept = m.kept(kv_ty.clone());
        let k_all = k.append(&k_kept, [slots, pos]);
        let v_all = v.append(&v_kept, [slots, pos]);
        let o = m.attend_rows(
            Mask::Back(cfg.pre_window - 1),
            scale,
            [&q, &k_all, &v_all],
            [slots, pos],
            None,
        );
        let wo = mat_w(m, &format!("{lp}.self_attn.o_proj.weight"), h_dim, q_dim);
        x = x.add(
            &o.reshape(Shape(vec![rows.clone(), q_dim.into()]))
                .matmul_rows(&wo),
        );

        let ln2 = norm_w(m, &format!("{lp}.post_attention_layernorm.weight"), h_dim);
        let wg = mat_w(m, &format!("{lp}.mlp.gate_proj.weight"), cfg.pre_ffn, h_dim);
        let wu = mat_w(m, &format!("{lp}.mlp.up_proj.weight"), cfg.pre_ffn, h_dim);
        let wd = mat_w(m, &format!("{lp}.mlp.down_proj.weight"), h_dim, cfg.pre_ffn);
        let h2 = x.rms_norm(&ln2, cfg.rms_eps);
        let gate = h2.matmul_rows(&wg).act(Act::Silu).mul(&h2.matmul_rows(&wu));
        x = x.add(&gate.matmul_rows(&wd));
    }

    let fnorm = norm_w(m, "decoder.pre_transformer.norm.weight", h_dim);
    let out_w = mat_w(
        m,
        "decoder.pre_transformer.output_proj.weight",
        cfg.latent,
        h_dim,
    );
    let out_b = vec_w(m, "decoder.pre_transformer.output_proj.bias", cfg.latent);
    x.rms_norm(&fnorm, cfg.rms_eps)
        .matmul_rows(&out_w)
        .add(&out_b)
        .reshape(Shape(vec![BATCH.into(), STRIDE.into(), cfg.latent.into()]))
}

/// Traces the batched streaming 12Hz `Qwen3TTSTokenizerV2` decoder graph.
pub fn decode_program(cfg: &CodecConfig, max_slots: usize, max_stride: usize) -> Graph {
    let hop = cfg.frame_samples() as u64;
    let state_len = cfg.state_floats() as u64;
    let dec_ch = cfg.dec_channels();
    let up0 = cfg.up_ratios[0];
    let up1 = cfg.up_ratios[0] * cfg.up_ratios[1];
    let max_up_in = hop / cfg.dec_rates[3];
    let tail_per_b = cfg.tail_ids_per_batch() as u64;
    let (m, inp) = decoder_entry(&DecoderEntrySpec {
        max_slots,
        max_stride,
        context_bound: cfg.context_bound,
        codebooks: cfg.codebooks,
        up0,
        up1,
        state_len,
        hop,
        max_up_in,
        tail_per_b,
        with_k3: true,
    });
    let ids_dil = [&inp.ids_dil[0], &inp.ids_dil[1], &inp.ids_dil[2]];
    let ids_k3 = inp.ids_k3.as_ref().expect("k3 port");
    let mut pack = StatePack::new(&inp.state);
    let mut tails = TailCursor::new(&inp.tail_ids);

    // 1. Pre-projected 16-codebook sum `[Batch, Stride, codebook_dim]`.
    let proj = weight(
        &m,
        "decoder.quantizer.projected_codes",
        &[cfg.total_codes(), cfg.codebook_dim],
    );
    let x = proj.gather(&inp.codes).mean(2).scale(cfg.codebooks as f32);

    // 2. Causal pre-conv (`codebook_dim -> latent`, `k = 3`).
    let x = causal_conv(
        &m,
        &x,
        ids_k3,
        true,
        None,
        &mut pack,
        "decoder.pre_conv.conv",
        STRIDE.into(),
        cfg.latent,
        cfg.codebook_dim,
        3,
        1,
    );

    // 3. Window-72 pre-transformer with kept KV ring cache.
    let x = pre_transformer(&m, &x, &inp.slots, &inp.pos, cfg);

    // 4. Two ConvNeXt upsample stages (`up_ratios = [2, 2]`).
    let (x, mult) = convnext_upsample(
        &m,
        x,
        "decoder.upsample",
        cfg.up_ratios,
        [(&inp.slots_u0, &inp.pos_u0), (&inp.slots_u1, &inp.pos_u1)],
        cfg.latent,
        cfg.ln_eps,
    );

    // 5-7. BigVGAN input conv, four upsample blocks, and clamp.
    let pcm = bigvgan_tail(
        &m,
        x,
        ids_dil,
        &inp.ids_k2,
        &mut tails,
        &mut pack,
        &BigVganSpec {
            root: "decoder.decoder",
            scale_suf: "exp_alpha",
            inv_suf: "inv_exp_beta",
            ru_block: false,
            in_ch: cfg.latent,
            channels: dec_ch,
            strides: cfg.dec_rates,
            dilations: cfg.dilations,
            mult_in: mult,
            hop,
            max_up_in,
            tail_per_b,
        },
    )
    .max(-1.0)
    .min(1.0);
    let next_state = pack.finish(state_len);

    m.finish([(Role::Logits, &pcm), (Role::Taps, &next_state)])
}
