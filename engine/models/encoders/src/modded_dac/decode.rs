//! Stateful streaming decoder graph for `modded_dac`.

use super::Config;
use super::blocks::{attn_out, ffn_block, qkv_proj};
use crate::audio_codec::{
    BATCH, BigVganSpec, DecoderEntrySpec, STRIDE, StatePack, TailCursor, batch_rows, bigvgan_tail,
    convnext_upsample, decoder_entry, norm_w, weight,
};
use tessera_graph::{Act, DType, DimName, Graph, Mask, Role, Shape, TensorType};

/// Traces the batched streaming `modded_dac` decoder graph.
pub fn decode_program(cfg: &Config, max_slots: usize, max_stride: usize) -> Graph {
    let d = cfg.latent;
    let hd = cfg.head_dim();
    let hop = cfg.frame_samples() as u64;
    let state_len = cfg.state_floats() as u64;
    let max_up_in = hop / cfg.dec_strides[3];
    let tail_per_b = cfg.tail_ids_per_batch() as u64;
    let (m, inp) = decoder_entry(&DecoderEntrySpec {
        max_slots,
        max_stride,
        context_bound: cfg.context_bound,
        codebooks: cfg.codebooks,
        up0: 2,
        up1: 4,
        state_len,
        hop,
        max_up_in,
        tail_per_b,
        with_k3: false,
    });
    let ids_dil = [&inp.ids_dil[0], &inp.ids_dil[1], &inp.ids_dil[2]];
    let mut tails = TailCursor::new(&inp.tail_ids);

    // 1. Table-sum latent from pre-offset codebook indices.
    let proj = weight(&m, "quantizer.projected_codes", &[cfg.total_codes(), d]);
    let x = proj
        .gather(&inp.codes)
        .mean(2)
        .scale(cfg.codebooks as f32)
        .reshape(Shape(vec![batch_rows(1), d.into()]));

    // 2. Streaming post_module transformer with sliding-window ring KV.
    let scale = 1.0 / (hd as f32).sqrt();
    let mut x = x;
    for l in 0..cfg.post_layers {
        let prefix = format!("quantizer.post_module.layers.{l}");
        let [q, k, v] = qkv_proj(&m, &x, &prefix, cfg, batch_rows(1), &inp.pos);
        let kv_ty = TensorType::new(
            Shape(vec![
                DimName::Seqs.into(),
                DimName::Context.into(),
                cfg.heads.into(),
                hd.into(),
            ]),
            DType::F32,
        );
        let k_kept = m.kept(kv_ty.clone());
        let v_kept = m.kept(kv_ty);
        let k_all = k.append(&k_kept, [&inp.slots, &inp.pos]);
        let v_all = v.append(&v_kept, [&inp.slots, &inp.pos]);
        let o = m.attend_rows(
            Mask::Back(cfg.post_window - 1),
            scale,
            [&q, &k_all, &v_all],
            [&inp.slots, &inp.pos],
            None,
        );
        x = attn_out(&m, &x, &o, &prefix, d, batch_rows(1));
        x = ffn_block(&m, &x, &prefix, cfg);
    }
    let post_norm = norm_w(&m, "quantizer.post_module.norm.weight", d);
    let x = x.rms_norm(&post_norm, cfg.rms_eps).reshape(Shape(vec![
        BATCH.into(),
        STRIDE.into(),
        d.into(),
    ]));

    // 3. Two 2x upsample stages with stateful ConvNeXt blocks.
    let (x, mult) = convnext_upsample(
        &m,
        x,
        "quantizer.upsample",
        [2, 2],
        [(&inp.slots_u0, &inp.pos_u0), (&inp.slots_u1, &inp.pos_u1)],
        d,
        cfg.ln_eps,
    );

    let mut pack = StatePack::new(&inp.state);

    // 4-6. BigVGAN input conv, four upsample blocks, and final Tanh.
    let pcm = bigvgan_tail(
        &m,
        x,
        ids_dil,
        &inp.ids_k2,
        &mut tails,
        &mut pack,
        &BigVganSpec {
            root: "decoder.model",
            scale_suf: "alpha",
            inv_suf: "inv_alpha",
            ru_block: true,
            in_ch: d,
            channels: cfg.dec_channels,
            strides: cfg.dec_strides,
            dilations: cfg.dilations,
            mult_in: mult,
            hop,
            max_up_in,
            tail_per_b,
        },
    )
    .act(Act::Tanh);
    let next_state = pack.finish(state_len);

    m.finish([(Role::Logits, &pcm), (Role::Taps, &next_state)])
}
