//! Stateful streaming decoder graph for `modded_dac`.

use super::blocks::{
    attn_out, concat_tree, conv_taps, conv1, convnext_tail, ffn_block, mat_w, norm_w, qkv_proj,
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
    let next = x_pad
        .slice(1, t_len.clone(), pad)
        .reshape(Shape(vec![BATCH.into(), (pad * ci).into()]));
    pack.push(next);
    conv_taps(m, &x_pad, prefix, t_len, co, ci, taps, dilation, 1)
}

/// Stateful CausalTransConv1d (`k = 2 * s`, `stride = s`) with carry tail.
#[allow(clippy::too_many_arguments)]
fn trans_conv(
    m: &Model,
    x: &Tensor,
    pack: &mut StatePack<'_>,
    prefix: &str,
    t_len: DimExpr,
    ci: u64,
    co: u64,
    s: u64,
) -> Tensor {
    let w = mat_w(m, &format!("{prefix}.weight"), 2 * s * co, ci);
    let b = vec_w(m, &format!("{prefix}.bias"), co);
    let carry_in = pack.take(s * co);
    let g = x.matmul_rows(&w).reshape(Shape(vec![
        BATCH.into(),
        t_len.clone(),
        2u64.into(),
        (s * co).into(),
    ]));
    let cur =
        g.slice(2, 0u64, 1u64)
            .reshape(Shape(vec![BATCH.into(), t_len.clone() * s, co.into()]));
    let tail = g
        .slice(2, 1u64, 1u64)
        .reshape(Shape(vec![BATCH.into(), t_len.clone() * (s * co)]));
    let both = carry_in.concat(&tail).reshape(Shape(vec![
        BATCH.into(),
        t_len.clone() + 1u64,
        (s * co).into(),
    ]));
    let prev = both.slice(1, 0u64, t_len.clone()).reshape(Shape(vec![
        BATCH.into(),
        t_len.clone() * s,
        co.into(),
    ]));
    let carry_out = both
        .slice(1, t_len, 1u64)
        .reshape(Shape(vec![BATCH.into(), (s * co).into()]));
    pack.push(carry_out);
    cur.add(&prev).add(&b)
}

/// Traces the batched streaming `modded_dac` decoder graph.
pub fn decode_program(cfg: &Config, max_slots: usize, max_stride: usize) -> Graph {
    assert!(max_slots > 0 && max_stride > 0, "invalid decoder bounds");
    let d = cfg.latent;
    let hd = cfg.head_dim();
    let state_len = cfg.state_floats() as u64;
    let m = Model::new(vec![
        Dim::fixed(DimName::Seqs, max_slots as u64),
        Dim::fixed(DimName::Rows, (max_slots * max_stride) as u64),
        Dim::bounded(DimName::Context, cfg.context_bound),
        Dim::bounded(BATCH, max_slots as u64),
        Dim::bounded(STRIDE, max_stride as u64),
    ]);
    let [
        codes,
        slots,
        pos,
        slots_u0,
        pos_u0,
        slots_u1,
        pos_u1,
        state,
        rope_cos,
        rope_sin,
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
                Role::Ple,
                Shape(vec![batch_rows(1), 1u64.into(), (hd / 2).into()]),
                DType::F32,
            ),
            port(
                Role::Ple,
                Shape(vec![batch_rows(1), 1u64.into(), (hd / 2).into()]),
                DType::F32,
            ),
        ],
    );

    // 1. Table-sum latent from pre-offset codebook indices.
    let proj = weight(&m, "quantizer.projected_codes", &[cfg.total_codes(), d]);
    let x = proj
        .gather(&codes)
        .mean(2)
        .scale(cfg.codebooks as f32)
        .reshape(Shape(vec![batch_rows(1), d.into()]));

    // 2. Streaming post_module transformer with sliding-window ring KV.
    let scale = 1.0 / (hd as f32).sqrt();
    let cos_h = rope_cos.expand(1, cfg.heads);
    let sin_h = rope_sin.expand(1, cfg.heads);
    let mut x = x;
    for l in 0..cfg.post_layers {
        let prefix = format!("quantizer.post_module.layers.{l}");
        let [q, k, v] = qkv_proj(&m, &x, &prefix, cfg, batch_rows(1), [&cos_h, &sin_h]);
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
    x = causal_conv(
        &m,
        &x,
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
        x = trans_conv(
            &m,
            &s0,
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
            let h = causal_conv(
                &m,
                &h,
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
    let pcm = causal_conv(
        &m,
        &h,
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
