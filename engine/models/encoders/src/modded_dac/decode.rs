//! Stateful streaming decoder graph for `modded_dac`.

use super::blocks::{
    attn_out, concat_tree, conv_near, conv1, convnext_tail, ffn_block, mat_w, norm_w, qkv_proj,
    snake, vec_w, weight,
};
use super::{BATCH, Config, STRIDE};
use tessera_graph::{
    Act, DType, Dim, DimExpr, DimName, EntryKind, Graph, Mask, Port, Role, Shape, TensorType,
};
use tessera_trace::{Model, Tensor};

/// Tracks packed streaming state slices and newly saved tails.
struct StatePack<'a> {
    state: &'a Tensor,
    offset: u64,
    saved: Vec<Tensor>,
}

impl<'a> StatePack<'a> {
    fn new(state: &'a Tensor) -> Self {
        Self {
            state,
            offset: 0,
            saved: Vec::new(),
        }
    }

    fn take(&mut self, len: u64) -> Tensor {
        let out = self.state.slice(1, self.offset, len);
        self.offset += len;
        out
    }

    fn push(&mut self, tail: Tensor) {
        self.saved.push(tail);
    }

    fn finish(self, expected: u64) -> Tensor {
        assert_eq!(self.offset, expected, "decoder state layout mismatch");
        concat_tree(self.saved)
    }
}

fn port(role: Role, shape: impl Into<Shape>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

fn mul_stride(factor: u64) -> DimExpr {
    if factor == 1 {
        STRIDE.into()
    } else {
        DimExpr::from(STRIDE) * factor
    }
}

fn batch_rows(factor: u64) -> DimExpr {
    DimExpr::from(BATCH) * mul_stride(factor)
}

/// Stateful causal Conv1d over `[Batch, T, ci]`.
#[allow(clippy::too_many_arguments)]
fn causal_conv(
    m: &Model,
    x: &Tensor,
    ids_full: &Tensor,
    full_len: bool,
    tail_idx: Option<&Tensor>,
    pack: &mut StatePack<'_>,
    prefix: &str,
    t_len: DimExpr,
    co: u64,
    ci: u64,
    taps: u64,
    dilation: u64,
) -> Tensor {
    let pad = (taps - 1) * dilation;
    let ctx = pack.take(pad * ci);
    let x_flat = x.reshape(Shape(vec![BATCH.into(), t_len.clone() * ci]));
    let x_pad =
        ctx.concat(&x_flat)
            .reshape(Shape(vec![BATCH.into(), t_len.clone() + pad, ci.into()]));
    let next = match tail_idx {
        Some(idx) => x
            .reshape(Shape(vec![DimExpr::from(BATCH) * t_len.clone(), ci.into()]))
            .gather(idx)
            .reshape(Shape(vec![BATCH.into(), (pad * ci).into()])),
        None => x_pad
            .slice(1, t_len.clone(), pad)
            .reshape(Shape(vec![BATCH.into(), (pad * ci).into()])),
    };
    pack.push(next);
    let ids = if full_len {
        ids_full.clone()
    } else {
        ids_full.slice(0, 0u64, t_len.clone())
    };
    conv_near(m, &x_pad, &ids, prefix, BATCH.into(), t_len, co, ci, taps)
}

/// Stateful CausalTransConv1d (`k = 2 * s`) via 2-tap `conv_near`.
#[allow(clippy::too_many_arguments)]
fn trans_conv(
    m: &Model,
    x: &Tensor,
    ids_k2: &Tensor,
    full_len: bool,
    tail_idx: Option<&Tensor>,
    pack: &mut StatePack<'_>,
    prefix: &str,
    t_len: DimExpr,
    ci: u64,
    co: u64,
    s: u64,
) -> Tensor {
    causal_conv(
        m,
        x,
        ids_k2,
        full_len,
        tail_idx,
        pack,
        prefix,
        t_len.clone(),
        s * co,
        ci,
        2,
        1,
    )
    .reshape(Shape(vec![BATCH.into(), t_len * s, co.into()]))
}

/// Traces the batched streaming `modded_dac` decoder graph.
pub fn decode_program(cfg: &Config, max_slots: usize, max_stride: usize) -> Graph {
    assert!(max_slots > 0 && max_stride > 0, "invalid decoder bounds");
    let d = cfg.latent;
    let hd = cfg.head_dim();
    let hop = cfg.frame_samples() as u64;
    let state_len = cfg.state_floats() as u64;
    let m = Model::new(vec![
        Dim::fixed(DimName::Seqs, max_slots as u64),
        Dim::fixed(DimName::Rows, (max_slots * max_stride) as u64),
        Dim::bounded(DimName::Context, cfg.context_bound),
        Dim::bounded(BATCH, max_slots as u64),
        Dim::bounded(STRIDE, max_stride as u64),
    ]);
    let max_up_in = hop / cfg.dec_strides[3];
    let tail_per_b = cfg.tail_ids_per_batch() as u64;
    let [
        codes,
        slots,
        pos,
        slots_u0,
        pos_u0,
        slots_u1,
        pos_u1,
        state,
        ids_d0,
        ids_d1,
        ids_d2,
        ids_k2,
        tail_ids,
    ] = m.entry(
        EntryKind::Forward,
        [
            port(
                Role::Tokens,
                Shape(vec![BATCH.into(), STRIDE.into(), cfg.codebooks.into()]),
                DType::U32,
            ),
            port(Role::Slots, Shape(vec![batch_rows(1)]), DType::U32),
            port(Role::Positions, Shape(vec![batch_rows(1)]), DType::U32),
            port(Role::Slots, Shape(vec![batch_rows(2)]), DType::U32),
            port(Role::Positions, Shape(vec![batch_rows(2)]), DType::U32),
            port(Role::Slots, Shape(vec![batch_rows(4)]), DType::U32),
            port(Role::Positions, Shape(vec![batch_rows(4)]), DType::U32),
            port(
                Role::Ple,
                Shape(vec![BATCH.into(), state_len.into()]),
                DType::F32,
            ),
            port(
                Role::Keys,
                Shape(vec![mul_stride(hop), 7u64.into()]),
                DType::U32,
            ),
            port(
                Role::Keys,
                Shape(vec![mul_stride(hop), 7u64.into()]),
                DType::U32,
            ),
            port(
                Role::Keys,
                Shape(vec![mul_stride(hop), 7u64.into()]),
                DType::U32,
            ),
            port(
                Role::Keys,
                Shape(vec![mul_stride(max_up_in), 2u64.into()]),
                DType::U32,
            ),
            port(
                Role::Keys,
                Shape(vec![DimExpr::from(BATCH) * tail_per_b]),
                DType::U32,
            ),
        ],
    );
    let ids_dil = [&ids_d0, &ids_d1, &ids_d2];
    let mut tail_off = 0u64;
    let mut next_tail = |mult: u64, pad: u64| -> Option<Tensor> {
        if mult < pad {
            return None;
        }
        let start = if tail_off == 0 {
            DimExpr::Const(0)
        } else {
            DimExpr::from(BATCH) * tail_off
        };
        let len = if pad == 1 {
            BATCH.into()
        } else {
            DimExpr::from(BATCH) * pad
        };
        tail_off += pad;
        Some(tail_ids.slice(0, start, len))
    };

    // 1. Table-sum latent from pre-offset codebook indices.
    let proj = weight(&m, "quantizer.projected_codes", &[cfg.total_codes(), d]);
    let x = proj
        .gather(&codes)
        .mean(2)
        .scale(cfg.codebooks as f32)
        .reshape(Shape(vec![batch_rows(1), d.into()]));

    // 2. Streaming post_module transformer with sliding-window ring KV.
    let scale = 1.0 / (hd as f32).sqrt();
    let mut x = x;
    for l in 0..cfg.post_layers {
        let prefix = format!("quantizer.post_module.layers.{l}");
        let [q, k, v] = qkv_proj(&m, &x, &prefix, cfg, batch_rows(1), &pos);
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
        let k_all = k.append(&k_kept, [&slots, &pos]);
        let v_all = v.append(&v_kept, [&slots, &pos]);
        let o = m.attend_rows(
            Mask::Back(cfg.post_window - 1),
            scale,
            [&q, &k_all, &v_all],
            [&slots, &pos],
            None,
        );
        x = attn_out(&m, &x, &o, &prefix, d, batch_rows(1));
        x = ffn_block(&m, &x, &prefix, cfg);
    }
    let post_norm = norm_w(&m, "quantizer.post_module.norm.weight", d);
    let mut x = x.rms_norm(&post_norm, cfg.rms_eps).reshape(Shape(vec![
        BATCH.into(),
        STRIDE.into(),
        d.into(),
    ]));

    // 3. Two 2x upsample stages with stateful ConvNeXt blocks.
    let mut mult = 1u64;
    let up_ids = [(&slots_u0, &pos_u0), (&slots_u1, &pos_u1)];
    for (u, (u_slots, u_pos)) in up_ids.into_iter().enumerate() {
        let w = mat_w(
            &m,
            &format!("quantizer.upsample.{u}.0.conv.weight"),
            2 * d,
            d,
        );
        let b = vec_w(&m, &format!("quantizer.upsample.{u}.0.conv.bias"), d);
        mult *= 2;
        x = x
            .matmul_rows(&w)
            .reshape(Shape(vec![BATCH.into(), mul_stride(mult), d.into()]))
            .add(&b);
        let cn_prefix = format!("quantizer.upsample.{u}.1");
        let dw_w = weight(&m, &format!("{cn_prefix}.dwconv.conv.weight"), &[d, 7]);
        let dw_state = m.kept(TensorType::new(
            Shape(vec![DimName::Seqs.into(), 6u64.into(), d.into()]),
            DType::F32,
        ));
        let dw = x
            .reshape(Shape(vec![batch_rows(mult), d.into()]))
            .conv_rows_dynamic(&dw_w, 1, &dw_state, [u_slots, u_pos])
            .reshape(Shape(vec![BATCH.into(), mul_stride(mult), d.into()]));
        x = convnext_tail(&m, &x, &dw, &cn_prefix, d, cfg.ln_eps);
    }

    let mut pack = StatePack::new(&state);

    // 4. Decoder input conv1d (k=7).
    let t0 = next_tail(mult, 6);
    x = causal_conv(
        &m,
        &x,
        ids_dil[0],
        mult == hop,
        t0.as_ref(),
        &mut pack,
        "decoder.model.0.conv",
        mul_stride(mult),
        cfg.dec_channels[0],
        d,
        7,
        1,
    );

    // 5. Four transposed-conv + dilated residual decoder blocks.
    for b in 0..4 {
        let ic = cfg.dec_channels[b];
        let oc = cfg.dec_channels[b + 1];
        let st = cfg.dec_strides[b];
        let blk = format!("decoder.model.{}.block", b + 1);
        let s0 = snake(&m, &x, &format!("{blk}.0"), ic);
        let tt = next_tail(mult, 1);
        x = trans_conv(
            &m,
            &s0,
            &ids_k2,
            mult == max_up_in,
            tt.as_ref(),
            &mut pack,
            &format!("{blk}.1.conv"),
            mul_stride(mult),
            ic,
            oc,
            st,
        );
        mult *= st;
        for (r, &dil) in cfg.dilations.iter().enumerate() {
            let ru = format!("{blk}.{}.block", r + 2);
            let h = snake(&m, &x, &format!("{ru}.0"), oc);
            let tc = next_tail(mult, 6 * dil);
            let h = causal_conv(
                &m,
                &h,
                ids_dil[r],
                mult == hop,
                tc.as_ref(),
                &mut pack,
                &format!("{ru}.1.conv"),
                mul_stride(mult),
                oc,
                oc,
                7,
                dil,
            );
            let h = snake(&m, &h, &format!("{ru}.2"), oc);
            let h = conv1(&m, &h, &format!("{ru}.3.conv"), oc, oc);
            x = x.add(&h);
        }
    }

    // 6. Final Snake, 96 -> 1 causal conv, and Tanh.
    let last_c = cfg.dec_channels[4];
    let h = snake(&m, &x, "decoder.model.5", last_c);
    let tf = next_tail(mult, 6);
    assert_eq!(tail_off, tail_per_b, "tail gather table mismatch");
    let pcm = causal_conv(
        &m,
        &h,
        ids_dil[0],
        mult == hop,
        tf.as_ref(),
        &mut pack,
        "decoder.model.6.conv",
        mul_stride(mult),
        1,
        last_c,
        7,
        1,
    )
    .reshape(Shape(vec![BATCH.into(), mul_stride(mult)]))
    .act(Act::Tanh);
    let next_state = pack.finish(state_len);

    m.finish([(Role::Logits, &pcm), (Role::Taps, &next_state)])
}
