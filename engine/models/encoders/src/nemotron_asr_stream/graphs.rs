//! Portable FastConformer subsampling, encoder, LSTM decoder, and joint graphs.

use super::{Config, EncoderConfig};
use tessera_models_core::shared::{Dense, affine, layer_norm, port};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, DType, DimExpr, DimName, EntryKind, Graph, Linear, Model, Norm, Role, Taps, Tensor,
    Vector, Weights, declare,
};

/// Encoder frames in one launch.
pub const FRAMES: DimName = DimName::named("Frames");
/// Cached KV frames per layer (`1` offline, `sliding_window - 1` streaming).
pub const CACHE_LEN: DimName = DimName::named("CacheLen");
/// Relative positional encoding rows (`FRAMES + CACHE_LEN + FRAMES - 1`).
pub const POS_LEN: DimName = DimName::named("PosLen");
/// Input mel pixels with leading zero sentinel.
pub const P0_IN: DimName = DimName::named("P0In");
/// Stage-0 Conv2d output pixels (`T1 * F1`).
pub const N1: DimName = DimName::named("N1");
/// Stage-1 Conv2d output pixels (`T2 * F2`).
pub const N2: DimName = DimName::named("N2");
/// Left-padding rows prepended before stage 1 (`1` or `1 + F1`).
pub const PAD1: DimName = DimName::named("Pad1");
/// Left-padding rows prepended before stage 2 (`1` or `1 + F2`).
pub const PAD2: DimName = DimName::named("Pad2");

pub(crate) const SUB_CH: DimName = DimName::named("SubCh");
pub(crate) const DW2D_W: DimName = DimName::named("Dw2dW");
pub(crate) const F1: DimName = DimName::named("F1");
pub(crate) const F2: DimName = DimName::named("F2");
pub(crate) const F3: DimName = DimName::named("F3");
pub(crate) const SUB_OUT: DimName = DimName::named("SubOut");
pub(crate) const CONV_PW1: DimName = DimName::named("ConvPw1");
pub(crate) const CONV_K: DimName = DimName::named("ConvK");
pub(crate) const CONV_PAD: DimName = DimName::named("ConvPad");
pub(crate) const PROMPTS: DimName = DimName::named("Prompts");
pub(crate) const PROMPT_IN: DimName = DimName::named("PromptIn");
pub(crate) const PROMPT_MID: DimName = DimName::named("PromptMid");
pub(crate) const DEC_HID: DimName = DimName::named("DecHid");
pub(crate) const DEC_GATES: DimName = DimName::named("DecGates");
pub(crate) const DEC_LAYERS: DimName = DimName::named("DecLayers");
pub(crate) const RNNT_VOCAB: DimName = DimName::named("RnntVocab");

/// Concatenates `[r1, w]` and `[r2, w]` along axis 0.
fn cat_rows(a: &Tensor, b: &Tensor, r1: DimExpr, r2: DimExpr, width: DimExpr) -> Tensor {
    let flat_a = a.reshape(vec![1u64.into(), r1.clone() * width.clone()]);
    let flat_b = b.reshape(vec![1u64.into(), r2.clone() * width.clone()]);
    flat_a.concat(&flat_b).reshape(vec![r1 + r2, width])
}

/// Stacks equal-shaped tensors along axis 0 via binary tree.
fn stack_axis0(items: Vec<Tensor>, elems: DimExpr, shape: Vec<DimExpr>) -> Tensor {
    let mut cur: Vec<(Tensor, u64)> = items
        .into_iter()
        .map(|t| (t.reshape(vec![1u64.into(), elems.clone()]), 1u64))
        .collect();
    while cur.len() > 1 {
        let mut next = Vec::with_capacity(cur.len().div_ceil(2));
        let mut it = cur.into_iter();
        while let Some((a, na)) = it.next() {
            if let Some((b, nb)) = it.next() {
                next.push((a.concat(&b), na + nb));
            } else {
                next.push((a, na));
            }
        }
        cur = next;
    }
    cur.pop().expect("non-empty stack").0.reshape(shape)
}

#[derive(Weights)]
struct Subsampling {
    #[shape(9, SUB_CH)]
    conv_in: Linear,
    #[shape(SUB_CH)]
    conv_in_bias: Vector,
    #[shape(DW2D_W)]
    dw1: Vector,
    #[shape(SUB_CH)]
    dw1_bias: Vector,
    #[shape(SUB_CH, SUB_CH)]
    pw1: Linear,
    #[shape(SUB_CH)]
    pw1_bias: Vector,
    #[shape(DW2D_W)]
    dw2: Vector,
    #[shape(SUB_CH)]
    dw2_bias: Vector,
    #[shape(SUB_CH, SUB_CH)]
    pw2: Linear,
    #[shape(SUB_CH)]
    pw2_bias: Vector,
    #[shape(SUB_OUT, Hidden)]
    linear: Linear,
    #[shape(Hidden)]
    linear_bias: Vector,
}

fn dw_pw_stage(
    src: &Tensor,
    ids: &Tensor,
    mask: &Tensor,
    rows: DimExpr,
    (dw_w, dw_b): (&Vector, &Vector),
    (pw_w, pw_b): (&Linear, &Vector),
) -> Tensor {
    let gathered = src
        .gather(ids)
        .reshape(vec![rows.clone(), DW2D_W.into()])
        .mul_vector(dw_w)
        .reshape(vec![rows, 9u64.into(), SUB_CH.into()])
        .mean(1)
        .scale(9.0)
        .add_vector(dw_b);
    affine(&gathered, pw_w, pw_b)
        .mul(&mask.expand(1, SUB_CH))
        .act(Act::Relu)
}

/// Forward graph for the 3-stage causal depthwise-separable Conv2d subsampler.
pub fn subsampling_program(c: &EncoderConfig) -> Graph {
    let m = Model::new(c.sub_dims());
    let w: Subsampling = declare(&m);
    let [c1, c9]: [DimExpr; 2] = [1u64.into(), 9u64.into()];
    let n3: DimExpr = DimExpr::from(FRAMES) * DimExpr::from(F3);
    let [
        x0,
        ids0,
        mask1,
        pad1,
        ids1,
        mask2,
        pad2,
        ids2,
        mask3,
        c1_ids,
        c2_ids,
    ] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, vec![P0_IN.into(), c1.clone()], DType::F32),
            port(Role::Positions, vec![N1.into(), c9.clone()], DType::U32),
            port(Role::Allowed, vec![N1.into(), c1.clone()], DType::F32),
            port(Role::Visual, vec![PAD1.into(), SUB_CH.into()], DType::F32),
            port(Role::Positions, vec![N2.into(), c9.clone()], DType::U32),
            port(Role::Allowed, vec![N2.into(), c1.clone()], DType::F32),
            port(Role::Visual, vec![PAD2.into(), SUB_CH.into()], DType::F32),
            port(
                Role::Positions,
                vec![FRAMES.into(), F3.into(), c9],
                DType::U32,
            ),
            port(
                Role::Allowed,
                vec![FRAMES.into(), F3.into(), c1],
                DType::F32,
            ),
            port(Role::Positions, [F1], DType::U32),
            port(Role::Positions, [F2], DType::U32),
        ],
    );

    let g0 = x0.gather(&ids0).reshape(vec![N1.into(), 9u64.into()]);
    let h1 = affine(&g0, &w.conv_in, &w.conv_in_bias)
        .mul(&mask1.expand(1, SUB_CH))
        .act(Act::Relu);
    let next_c1 = h1.gather(&c1_ids);

    let s1 = cat_rows(&pad1, &h1, PAD1.into(), N1.into(), SUB_CH.into());
    let h2 = dw_pw_stage(
        &s1,
        &ids1,
        &mask2,
        N2.into(),
        (&w.dw1, &w.dw1_bias),
        (&w.pw1, &w.pw1_bias),
    );
    let next_c2 = h2.gather(&c2_ids);

    let s2 = cat_rows(&pad2, &h2, PAD2.into(), N2.into(), SUB_CH.into());
    let ids2_flat = ids2.reshape(vec![n3.clone(), 9u64.into()]);
    let mask3_flat = mask3.reshape(vec![n3.clone(), 1u64.into()]);
    let h3 = dw_pw_stage(
        &s2,
        &ids2_flat,
        &mask3_flat,
        n3,
        (&w.dw2, &w.dw2_bias),
        (&w.pw2, &w.pw2_bias),
    );

    let flat = h3
        .reshape([FRAMES, F3, SUB_CH])
        .permute(&[0, 2, 1])
        .reshape([FRAMES, SUB_OUT]);
    let enc_in = affine(&flat, &w.linear, &w.linear_bias);
    m.finish([
        (Role::Logits, &enc_in),
        (Role::Visual, &next_c1),
        (Role::Visual, &next_c2),
    ])
}

#[derive(Weights)]
struct ConformerBlock<D: Dense = Linear> {
    #[shape(Hidden)]
    norm_ff1: Norm,
    #[shape(Hidden)]
    norm_ff1_bias: Vector,
    #[shape(Hidden, Ffn)]
    ff1_l1: D,
    #[shape(Ffn, Hidden)]
    ff1_l2: D,
    #[shape(Hidden)]
    norm_attn: Norm,
    #[shape(Hidden)]
    norm_attn_bias: Vector,
    #[shape(Hidden, Hidden)]
    q_proj: D,
    #[shape(Hidden, Hidden)]
    k_proj: D,
    #[shape(Hidden, Hidden)]
    v_proj: D,
    #[shape(Hidden, Hidden)]
    o_proj: D,
    #[shape(Hidden, Hidden)]
    rel_k_proj: D,
    #[shape(Hidden)]
    bias_u: Vector,
    #[shape(Hidden)]
    bias_v: Vector,
    #[shape(Hidden)]
    norm_conv: Norm,
    #[shape(Hidden)]
    norm_conv_bias: Vector,
    #[shape(Hidden, CONV_PW1)]
    pw1: D,
    #[shape(Hidden, CONV_K)]
    dw_conv: Taps,
    #[shape(Hidden)]
    conv_norm: Norm,
    #[shape(Hidden)]
    conv_norm_bias: Vector,
    #[shape(Hidden, Hidden)]
    pw2: D,
    #[shape(Hidden)]
    norm_ff2: Norm,
    #[shape(Hidden)]
    norm_ff2_bias: Vector,
    #[shape(Hidden, Ffn)]
    ff2_l1: D,
    #[shape(Ffn, Hidden)]
    ff2_l2: D,
    #[shape(Hidden)]
    norm_out: Norm,
    #[shape(Hidden)]
    norm_out_bias: Vector,
}

#[derive(Weights)]
struct EncoderStack<D: Dense = Linear> {
    #[shape(Layers)]
    layers: Vec<ConformerBlock<D>>,
    #[shape(PROMPT_IN, PROMPT_MID)]
    prompt_l1: Linear,
    #[shape(PROMPT_MID)]
    prompt_l1_bias: Vector,
    #[shape(PROMPT_MID, Hidden)]
    prompt_l2: Linear,
    #[shape(Hidden)]
    prompt_l2_bias: Vector,
    #[shape(Hidden, DEC_HID)]
    enc_proj: Linear,
    #[shape(DEC_HID)]
    enc_proj_bias: Vector,
}

fn ffn_half<D: Dense>(x: &Tensor, ln: &Norm, ln_b: &Vector, l1: &D, l2: &D, eps: f32) -> Tensor {
    let h = layer_norm(x, ln, ln_b, eps);
    let out = l2.apply(&l1.apply(&h).act(Act::Silu));
    x.add(&out.scale(0.5))
}

/// Unified offline and cache-aware FastConformer encoder graph.
pub fn encoder_program<D: Dense>(c: &Config) -> Graph {
    let m = Model::new(c.encoder_dims());
    let w: EncoderStack<D> = declare(&m);
    let enc = &c.encoder;
    let k_len: DimExpr = DimExpr::from(CACHE_LEN) + DimExpr::from(FRAMES);
    let conv_tot: DimExpr = DimExpr::from(CONV_PAD) + DimExpr::from(FRAMES);
    let [
        embeds,
        pos_emb,
        rel_ids,
        attn_mask,
        conv_mask,
        prompt_oh,
        k_cache,
        v_cache,
        conv_cache,
    ] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, [FRAMES, Hidden], DType::F32),
            port(Role::Visual, [POS_LEN, Hidden], DType::F32),
            port(
                Role::Positions,
                vec![Heads.into(), FRAMES.into(), k_len.clone()],
                DType::U32,
            ),
            port(
                Role::Allowed,
                vec![1u64.into(), FRAMES.into(), k_len],
                DType::F32,
            ),
            port(Role::Allowed, vec![FRAMES.into(), 1u64.into()], DType::F32),
            port(Role::Visual, vec![1u64.into(), PROMPTS.into()], DType::F32),
            port(
                Role::Visual,
                [Layers, Heads, HeadDim, CACHE_LEN],
                DType::F32,
            ),
            port(
                Role::Visual,
                [Layers, Heads, HeadDim, CACHE_LEN],
                DType::F32,
            ),
            port(Role::Visual, [Layers, CONV_PAD, Hidden], DType::F32),
        ],
    );

    let mut x = if enc.scale_input {
        embeds.scale((enc.hidden as f32).sqrt())
    } else {
        embeds
    };
    let scale = (enc.head_dim() as f32).sqrt().recip();
    let mask_h = attn_mask.expand(0, Heads);
    let conv_m = conv_mask.expand(1, Hidden);
    let mut k_nexts = Vec::with_capacity(w.layers.len());
    let mut v_nexts = Vec::with_capacity(w.layers.len());
    let mut c_nexts = Vec::with_capacity(w.layers.len());

    for (idx, b) in w.layers.iter().enumerate() {
        let li = idx as u64;
        x = ffn_half(
            &x,
            &b.norm_ff1,
            &b.norm_ff1_bias,
            &b.ff1_l1,
            &b.ff1_l2,
            enc.eps,
        );

        // Relative-position sliding-window self-attention.
        let ha = layer_norm(&x, &b.norm_attn, &b.norm_attn_bias, enc.eps);
        let q_raw = b.q_proj.apply(&ha);
        let q_u = q_raw
            .add_vector(&b.bias_u)
            .reshape([FRAMES, Heads, HeadDim])
            .permute(&[1, 0, 2]);
        let q_v = q_raw
            .add_vector(&b.bias_v)
            .reshape([FRAMES, Heads, HeadDim])
            .permute(&[1, 0, 2]);
        let k_new_t = b
            .k_proj
            .apply(&ha)
            .reshape([FRAMES, Heads, HeadDim])
            .permute(&[1, 2, 0]);
        let v_new_t = b
            .v_proj
            .apply(&ha)
            .reshape([FRAMES, Heads, HeadDim])
            .permute(&[1, 2, 0]);
        let k_old = k_cache
            .slice(0, li, 1u64)
            .reshape([Heads, HeadDim, CACHE_LEN]);
        let v_old = v_cache
            .slice(0, li, 1u64)
            .reshape([Heads, HeadDim, CACHE_LEN]);
        let k_full_t = k_old.concat(&k_new_t);
        let v_full_t = v_old.concat(&v_new_t);
        k_nexts.push(k_full_t.slice(2, FRAMES, CACHE_LEN));
        v_nexts.push(v_full_t.slice(2, FRAMES, CACHE_LEN));

        let k_full = k_full_t.permute(&[0, 2, 1]);
        let rel_k = b
            .rel_k_proj
            .apply(&pos_emb)
            .reshape([POS_LEN, Heads, HeadDim])
            .permute(&[1, 0, 2]);
        let ac = q_u.matmul_rows(&k_full);
        let bd = q_v.matmul_rows(&rel_k).take(&rel_ids);
        let scores = ac.add(&bd).scale(scale).add(&mask_h);
        let attn = scores
            .softmax()
            .matmul_rows(&v_full_t)
            .permute(&[1, 0, 2])
            .reshape([FRAMES, Hidden]);
        x = x.add(&b.o_proj.apply(&attn));

        // Causal depthwise Conformer convolution module.
        let hc = layer_norm(&x, &b.norm_conv, &b.norm_conv_bias, enc.eps);
        let pw1 = b.pw1.apply(&hc);
        let glu = pw1
            .slice(1, 0u64, Hidden)
            .mul(&pw1.slice(1, Hidden, Hidden).act(Act::Sigmoid))
            .mul(&conv_m);
        let c_old = conv_cache.slice(0, li, 1u64).reshape([CONV_PAD, Hidden]);
        let c_full = cat_rows(&c_old, &glu, CONV_PAD.into(), FRAMES.into(), Hidden.into());
        c_nexts.push(c_full.slice(0, FRAMES, CONV_PAD));
        let dw = c_full
            .reshape(vec![1u64.into(), conv_tot.clone(), Hidden.into()])
            .conv(&b.dw_conv)
            .reshape(vec![conv_tot.clone(), Hidden.into()])
            .slice(0, CONV_PAD, FRAMES);
        let dw = layer_norm(&dw, &b.conv_norm, &b.conv_norm_bias, enc.eps).act(Act::Silu);
        x = x.add(&b.pw2.apply(&dw));

        x = ffn_half(
            &x,
            &b.norm_ff2,
            &b.norm_ff2_bias,
            &b.ff2_l1,
            &b.ff2_l2,
            enc.eps,
        );
        x = layer_norm(&x, &b.norm_out, &b.norm_out_bias, enc.eps);
    }

    // Language-ID prompt conditioning and encoder projection.
    let oh = prompt_oh.expand(0, FRAMES);
    let fused = affine(&x.concat(&oh), &w.prompt_l1, &w.prompt_l1_bias).act(Act::Relu);
    let fused = affine(&fused, &w.prompt_l2, &w.prompt_l2_bias);
    let proj = affine(&fused, &w.enc_proj, &w.enc_proj_bias);

    let kv_elems = DimExpr::from(Heads) * DimExpr::from(HeadDim) * DimExpr::from(CACHE_LEN);
    let kv_shape = vec![
        Layers.into(),
        Heads.into(),
        HeadDim.into(),
        CACHE_LEN.into(),
    ];
    let k_out = stack_axis0(k_nexts, kv_elems.clone(), kv_shape.clone());
    let v_out = stack_axis0(v_nexts, kv_elems, kv_shape);
    let c_elems = DimExpr::from(CONV_PAD) * DimExpr::from(Hidden);
    let c_out = stack_axis0(
        c_nexts,
        c_elems,
        vec![Layers.into(), CONV_PAD.into(), Hidden.into()],
    );
    m.finish([
        (Role::Logits, &x),
        (Role::Logits, &proj),
        (Role::Visual, &k_out),
        (Role::Visual, &v_out),
        (Role::Visual, &c_out),
    ])
}

#[derive(Weights)]
struct LstmLayer {
    #[shape(DEC_HID, DEC_GATES)]
    ih: Linear,
    #[shape(DEC_HID, DEC_GATES)]
    hh: Linear,
    #[shape(DEC_GATES)]
    bias: Vector,
}

#[derive(Weights)]
struct RnntDecoder {
    #[shape(DEC_LAYERS)]
    layers: Vec<LstmLayer>,
    #[shape(DEC_HID, DEC_HID)]
    proj: Linear,
    #[shape(DEC_HID)]
    proj_bias: Vector,
}

/// Single-step multi-layer LSTM RNN-T predictor graph.
pub fn decoder_program(c: &Config) -> Graph {
    let m = Model::new(c.decoder_dims());
    let w: RnntDecoder = declare(&m);
    let [x_emb, h_in, c_in] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, vec![1u64.into(), DEC_HID.into()], DType::F32),
            port(Role::Visual, [DEC_LAYERS, DEC_HID], DType::F32),
            port(Role::Visual, [DEC_LAYERS, DEC_HID], DType::F32),
        ],
    );
    let d2 = DimExpr::Const(2) * DimExpr::from(DEC_HID);
    let d3 = DimExpr::Const(3) * DimExpr::from(DEC_HID);
    let mut x = x_emb;
    let mut h_nexts = Vec::with_capacity(w.layers.len());
    let mut c_nexts = Vec::with_capacity(w.layers.len());
    for (idx, l) in w.layers.iter().enumerate() {
        let li = idx as u64;
        let hp = h_in.slice(0, li, 1u64);
        let cp = c_in.slice(0, li, 1u64);
        let gates = x.matmul(&l.ih).add(&hp.matmul(&l.hh)).add_vector(&l.bias);
        let ig = gates.slice(1, 0u64, DEC_HID).act(Act::Sigmoid);
        let fg = gates.slice(1, DEC_HID, DEC_HID).act(Act::Sigmoid);
        let gg = gates.slice(1, d2.clone(), DEC_HID).act(Act::Tanh);
        let og = gates.slice(1, d3.clone(), DEC_HID).act(Act::Sigmoid);
        let cn = fg.mul(&cp).add(&ig.mul(&gg));
        let hn = og.mul(&cn.act(Act::Tanh));
        h_nexts.push(hn.clone());
        c_nexts.push(cn);
        x = hn;
    }
    let out = affine(&x, &w.proj, &w.proj_bias);
    let s_shape = vec![DEC_LAYERS.into(), DEC_HID.into()];
    let h_out = stack_axis0(h_nexts, DEC_HID.into(), s_shape.clone());
    let c_out = stack_axis0(c_nexts, DEC_HID.into(), s_shape);
    m.finish([
        (Role::Logits, &out),
        (Role::Visual, &h_out),
        (Role::Visual, &c_out),
    ])
}

#[derive(Weights)]
struct RnntJoint {
    #[shape(DEC_HID, RNNT_VOCAB)]
    head: Linear,
    #[shape(RNNT_VOCAB)]
    head_bias: Vector,
}

/// Single-step RNN-T joint network returning the greedy argmax token id.
pub fn joint_program(c: &Config) -> Graph {
    let m = Model::new(c.joint_dims());
    let w: RnntJoint = declare(&m);
    let [enc, dec] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, vec![1u64.into(), DEC_HID.into()], DType::F32),
            port(Role::Visual, vec![1u64.into(), DEC_HID.into()], DType::F32),
        ],
    );
    let h = enc.add(&dec).act(Act::Relu);
    let logits = affine(&h, &w.head, &w.head_bias);
    let tok = logits.top_k(1u64).reshape(vec![1u64.into()]);
    m.finish([(Role::Tokens, &tok)])
}
