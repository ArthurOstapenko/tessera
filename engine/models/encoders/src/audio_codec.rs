//! Shared streaming audio codec graph blocks and host index helpers.

use tessera_graph::{
    Act, DType, Dim, DimExpr, DimName, EntryKind, PathSeg, Port, Role, Shape, TensorType,
};
use tessera_trace::{Model, Norm, Tensor};

/// Active utterances decoded in one launch.
pub const BATCH: DimName = DimName::named("Batch");
/// Consecutive frames decoded per utterance.
pub const STRIDE: DimName = DimName::named("Stride");
/// Encoded frames in one whole-clip launch.
pub const FRAMES: DimName = DimName::named("Frames");

/// Splits a dotted tensor name into `PathSeg` steps.
pub(crate) fn weight_path(name: &str) -> Vec<PathSeg> {
    name.split('.')
        .map(|seg| match seg.parse::<u32>() {
            Ok(idx) => PathSeg::Index(idx),
            Err(_) => PathSeg::Field(seg.into()),
        })
        .collect()
}

/// Builds an entry port descriptor.
pub(crate) fn port(role: Role, shape: impl Into<Shape>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

/// Builds a `Role::Keys` 2-D `U32` index port.
pub(crate) fn key_port(rows: DimExpr, cols: u64) -> Port {
    port(Role::Keys, Shape(vec![rows, cols.into()]), DType::U32)
}

/// Scales a symbolic dimension by a constant factor.
pub(crate) fn mul_dim(dim: DimName, factor: u64) -> DimExpr {
    if factor == 1 {
        dim.into()
    } else {
        DimExpr::from(dim) * factor
    }
}

/// Flat `[Batch * Stride * factor]` row count expression.
pub(crate) fn batch_rows(factor: u64) -> DimExpr {
    DimExpr::from(BATCH) * mul_dim(STRIDE, factor)
}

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

/// Snake activation `x + sin(scale * x)^2 * inv` with custom parameter suffixes.
pub(crate) fn snake_with(
    m: &Model,
    x: &Tensor,
    prefix: &str,
    scale_suf: &str,
    inv_suf: &str,
    c: u64,
) -> Tensor {
    let sc = vec_w(m, &format!("{prefix}.{scale_suf}"), c);
    let inv = vec_w(m, &format!("{prefix}.{inv_suf}"), c);
    let s = x.mul(&sc).sin();
    x.add(&s.mul(&s).mul(&inv))
}

/// Pointwise 1x1 conv `x @ W^T + bias`.
pub(crate) fn conv1(m: &Model, x: &Tensor, prefix: &str, co: u64, ci: u64) -> Tensor {
    let w = mat_w(m, &format!("{prefix}.weight"), co, ci);
    let b = vec_w(m, &format!("{prefix}.bias"), co);
    x.matmul_rows(&w).add(&b)
}

/// Dilated causal Conv1d over `[batch, in_len, ci]` via gathered neighbours.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_near(
    m: &Model,
    x_pad: &Tensor,
    ids: &Tensor,
    prefix: &str,
    batch: DimExpr,
    t_len: DimExpr,
    co: u64,
    ci: u64,
    taps: u64,
) -> Tensor {
    let w = mat_w(m, &format!("{prefix}.weight"), co, taps * ci);
    let b = vec_w(m, &format!("{prefix}.bias"), co);
    let near = x_pad.permute(&[1, 0, 2]).gather(ids).permute(&[2, 0, 1, 3]);
    near.reshape(Shape(vec![batch, t_len, (taps * ci).into()]))
        .matmul_rows(&w)
        .add(&b)
}

/// ConvNeXt post-depthwise MLP with folded LayerScale and residual add.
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
    let h = dw.add(&dw_b).center().rms_norm(&ln_w, eps).add(&ln_b);
    let h = h.matmul_rows(&pw1_w).add(&pw1_b).act(Act::Gelu);
    x.add(&h.matmul_rows(&pw2_w).add(&pw2_b))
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

/// Tracks packed streaming state slices and newly saved tails.
pub(crate) struct StatePack<'a> {
    state: &'a Tensor,
    offset: u64,
    saved: Vec<Tensor>,
}

impl<'a> StatePack<'a> {
    pub(crate) fn new(state: &'a Tensor) -> Self {
        Self {
            state,
            offset: 0,
            saved: Vec::new(),
        }
    }

    pub(crate) fn take(&mut self, len: u64) -> Tensor {
        let out = self.state.slice(1, self.offset, len);
        self.offset += len;
        out
    }

    pub(crate) fn push(&mut self, tail: Tensor) {
        self.saved.push(tail);
    }

    pub(crate) fn finish(self, expected: u64) -> Tensor {
        assert_eq!(self.offset, expected, "decoder state layout mismatch");
        concat_tree(self.saved)
    }
}

/// Cursor slicing packed per-batch tail gather indices for decoder convs.
pub(crate) struct TailCursor<'a> {
    tail_ids: &'a Tensor,
    offset: u64,
}

impl<'a> TailCursor<'a> {
    pub(crate) fn new(tail_ids: &'a Tensor) -> Self {
        Self {
            tail_ids,
            offset: 0,
        }
    }

    pub(crate) fn next(&mut self, mult: u64, pad: u64) -> Option<Tensor> {
        if mult < pad {
            return None;
        }
        let start = if self.offset == 0 {
            DimExpr::Const(0)
        } else {
            DimExpr::from(BATCH) * self.offset
        };
        let len = if pad == 1 {
            BATCH.into()
        } else {
            DimExpr::from(BATCH) * pad
        };
        self.offset += pad;
        Some(self.tail_ids.slice(0, start, len))
    }

    pub(crate) fn assert_done(&self, expected: u64) {
        assert_eq!(self.offset, expected, "tail gather table mismatch");
    }
}

/// Initial mono-PCM causal Conv1d (`1 -> co`, `k = 7`, `pad = 6`).
pub(crate) fn stem_conv7(
    m: &Model,
    pcm: &Tensor,
    zero: &Tensor,
    prefix: &str,
    t_len: DimExpr,
    co: u64,
) -> Tensor {
    let flat = pcm.reshape(Shape(vec![t_len.clone()]));
    let padded = zero.expand(0, 6u64).concat(&flat);
    let cols: Vec<Tensor> = (0..7u64)
        .map(|k| {
            padded
                .slice(0, k, t_len.clone())
                .reshape(Shape(vec![t_len.clone(), 1u64.into()]))
        })
        .collect();
    let w = mat_w(m, &format!("{prefix}.weight"), co, 7);
    let b = vec_w(m, &format!("{prefix}.bias"), co);
    concat_tree(cols).matmul_rows(&w).add(&b)
}

/// Stateful causal Conv1d over `[Batch, T, ci]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_conv(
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
pub(crate) fn trans_conv(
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

/// Prepends `pad` zero frames to `[T, c]`.
pub(crate) fn zero_pad(zero: &Tensor, x: &Tensor, t_len: DimExpr, pad: u64, c: u64) -> Tensor {
    let left = zero.expand(0, pad * c);
    let flat = x.reshape(Shape(vec![t_len.clone() * c]));
    left.concat(&flat)
        .reshape(Shape(vec![t_len + pad, c.into()]))
}

/// Whole-sequence causal Conv1d over `[T, ci]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn whole_conv(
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
pub(crate) fn strided_conv(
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

/// Builds flat `(slots, positions)` arrays at upsample factor `scale`.
pub fn slot_axes(
    slots: &[usize],
    pos: &[u32],
    stride: usize,
    scale: usize,
) -> (Vec<u32>, Vec<u32>) {
    let steps = stride * scale;
    let mut s_out = Vec::with_capacity(slots.len() * steps);
    let mut p_out = Vec::with_capacity(slots.len() * steps);
    for &slot in slots {
        let base = pos[slot] * scale as u32;
        for t in 0..steps {
            s_out.push(slot as u32);
            p_out.push(base + t as u32);
        }
    }
    (s_out, p_out)
}

/// Builds `[len, taps]` causal Conv1d neighbour indices.
pub fn causal_conv_ids(len: usize, taps: usize, dilation: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(len * taps);
    for p in 0..len {
        for k in 0..taps {
            out.push((p + k * dilation) as u32);
        }
    }
    out
}

/// Builds `[batch * sum(pad)]` flat gather indices for decoder conv tails.
pub(crate) fn tail_ids_for(specs: &[(u64, u64)], batch: usize, stride: usize) -> Vec<u32> {
    let per_b: usize = specs.iter().map(|&(_, p)| p as usize).sum();
    let mut out = Vec::with_capacity(batch * per_b);
    for &(mult, pad) in specs {
        let len = stride * mult as usize;
        let p = pad as usize;
        for b in 0..batch {
            let base = b * len + (len - p);
            for j in 0..p {
                out.push((base + j) as u32);
            }
        }
    }
    out
}

/// Computes `(mult, pad)` tail specs for 4-stage BigVGAN/DAC decoders.
pub(crate) fn decoder_tail_specs(
    start_mult: u64,
    dec_strides: &[u64; 4],
    dilations: &[u64; 3],
) -> Vec<(u64, u64)> {
    let mut specs = Vec::new();
    let mut mult = start_mult;
    if mult >= 6 {
        specs.push((mult, 6));
    }
    for &st in dec_strides {
        if mult >= 1 {
            specs.push((mult, 1));
        }
        mult *= st;
        for &dil in dilations {
            let pad = 6 * dil;
            if mult >= pad {
                specs.push((mult, pad));
            }
        }
    }
    if mult >= 6 {
        specs.push((mult, 6));
    }
    specs
}

/// Spec for a streaming codec decoder model and entry ports.
pub(crate) struct DecoderEntrySpec {
    pub max_slots: usize,
    pub max_stride: usize,
    pub context_bound: u64,
    pub codebooks: u64,
    pub up0: u64,
    pub up1: u64,
    pub state_len: u64,
    pub hop: u64,
    pub max_up_in: u64,
    pub tail_per_b: u64,
    pub with_k3: bool,
}

/// Entry tensors returned by [`decoder_entry`].
pub(crate) struct DecoderInputs {
    pub codes: Tensor,
    pub slots: Tensor,
    pub pos: Tensor,
    pub slots_u0: Tensor,
    pub pos_u0: Tensor,
    pub slots_u1: Tensor,
    pub pos_u1: Tensor,
    pub state: Tensor,
    pub ids_k3: Option<Tensor>,
    pub ids_dil: [Tensor; 3],
    pub ids_k2: Tensor,
    pub tail_ids: Tensor,
}

/// Builds the streaming decoder `Model` and its standard entry ports.
pub(crate) fn decoder_entry(spec: &DecoderEntrySpec) -> (Model, DecoderInputs) {
    assert!(
        spec.max_slots > 0 && spec.max_stride > 0,
        "invalid decoder bounds"
    );
    let m = Model::new(vec![
        Dim::fixed(DimName::Seqs, spec.max_slots as u64),
        Dim::fixed(DimName::Rows, (spec.max_slots * spec.max_stride) as u64),
        Dim::bounded(DimName::Context, spec.context_bound),
        Dim::bounded(BATCH, spec.max_slots as u64),
        Dim::bounded(STRIDE, spec.max_stride as u64),
    ]);
    let p_codes = port(
        Role::Tokens,
        Shape(vec![BATCH.into(), STRIDE.into(), spec.codebooks.into()]),
        DType::U32,
    );
    let p_s0 = port(Role::Slots, Shape(vec![batch_rows(1)]), DType::U32);
    let p_p0 = port(Role::Positions, Shape(vec![batch_rows(1)]), DType::U32);
    let p_s1 = port(Role::Slots, Shape(vec![batch_rows(spec.up0)]), DType::U32);
    let p_p1 = port(
        Role::Positions,
        Shape(vec![batch_rows(spec.up0)]),
        DType::U32,
    );
    let p_s2 = port(Role::Slots, Shape(vec![batch_rows(spec.up1)]), DType::U32);
    let p_p2 = port(
        Role::Positions,
        Shape(vec![batch_rows(spec.up1)]),
        DType::U32,
    );
    let p_st = port(
        Role::Ple,
        Shape(vec![BATCH.into(), spec.state_len.into()]),
        DType::F32,
    );
    let p_d0 = key_port(mul_dim(STRIDE, spec.hop), 7);
    let p_d1 = key_port(mul_dim(STRIDE, spec.hop), 7);
    let p_d2 = key_port(mul_dim(STRIDE, spec.hop), 7);
    let p_k2 = key_port(mul_dim(STRIDE, spec.max_up_in), 2);
    let p_tail = port(
        Role::Keys,
        Shape(vec![DimExpr::from(BATCH) * spec.tail_per_b]),
        DType::U32,
    );
    let inputs = if spec.with_k3 {
        let [
            codes,
            slots,
            pos,
            slots_u0,
            pos_u0,
            slots_u1,
            pos_u1,
            state,
            ids_k3,
            d0,
            d1,
            d2,
            ids_k2,
            tail_ids,
        ] = m.entry(
            EntryKind::Forward,
            [
                p_codes,
                p_s0,
                p_p0,
                p_s1,
                p_p1,
                p_s2,
                p_p2,
                p_st,
                key_port(STRIDE.into(), 3),
                p_d0,
                p_d1,
                p_d2,
                p_k2,
                p_tail,
            ],
        );
        DecoderInputs {
            codes,
            slots,
            pos,
            slots_u0,
            pos_u0,
            slots_u1,
            pos_u1,
            state,
            ids_k3: Some(ids_k3),
            ids_dil: [d0, d1, d2],
            ids_k2,
            tail_ids,
        }
    } else {
        let [
            codes,
            slots,
            pos,
            slots_u0,
            pos_u0,
            slots_u1,
            pos_u1,
            state,
            d0,
            d1,
            d2,
            ids_k2,
            tail_ids,
        ] = m.entry(
            EntryKind::Forward,
            [
                p_codes, p_s0, p_p0, p_s1, p_p1, p_s2, p_p2, p_st, p_d0, p_d1, p_d2, p_k2, p_tail,
            ],
        );
        DecoderInputs {
            codes,
            slots,
            pos,
            slots_u0,
            pos_u0,
            slots_u1,
            pos_u1,
            state,
            ids_k3: None,
            ids_dil: [d0, d1, d2],
            ids_k2,
            tail_ids,
        }
    };
    (m, inputs)
}

/// Runs two stateful ConvNeXt upsample stages over `[Batch, Stride, dim]`.
pub(crate) fn convnext_upsample(
    m: &Model,
    mut x: Tensor,
    root: &str,
    ratios: [u64; 2],
    up_axes: [(&Tensor, &Tensor); 2],
    dim: u64,
    ln_eps: f32,
) -> (Tensor, u64) {
    let mut mult = 1u64;
    for (u, (u_slots, u_pos)) in up_axes.into_iter().enumerate() {
        let factor = ratios[u];
        let w = mat_w(m, &format!("{root}.{u}.0.conv.weight"), factor * dim, dim);
        let b = vec_w(m, &format!("{root}.{u}.0.conv.bias"), dim);
        mult *= factor;
        x = x
            .matmul_rows(&w)
            .reshape(Shape(vec![BATCH.into(), mul_dim(STRIDE, mult), dim.into()]))
            .add(&b);
        let cn = format!("{root}.{u}.1");
        let dw_w = weight(m, &format!("{cn}.dwconv.conv.weight"), &[dim, 7]);
        let dw_state = m.kept(TensorType::new(
            Shape(vec![DimName::Seqs.into(), 6u64.into(), dim.into()]),
            DType::F32,
        ));
        let dw = x
            .reshape(Shape(vec![batch_rows(mult), dim.into()]))
            .conv_rows_dynamic(&dw_w, 1, &dw_state, [u_slots, u_pos])
            .reshape(Shape(vec![BATCH.into(), mul_dim(STRIDE, mult), dim.into()]));
        x = convnext_tail(m, &x, &dw, &cn, dim, ln_eps);
    }
    (x, mult)
}

/// Configuration for a 4-stage streaming BigVGAN waveform decoder tail.
pub(crate) struct BigVganSpec<'a> {
    pub root: &'a str,
    pub scale_suf: &'a str,
    pub inv_suf: &'a str,
    pub ru_block: bool,
    pub in_ch: u64,
    pub channels: [u64; 5],
    pub strides: [u64; 4],
    pub dilations: [u64; 3],
    pub mult_in: u64,
    pub hop: u64,
    pub max_up_in: u64,
    pub tail_per_b: u64,
}

/// Traces the 4-stage streaming BigVGAN waveform decoder tail.
pub(crate) fn bigvgan_tail(
    m: &Model,
    x: Tensor,
    ids_dil: [&Tensor; 3],
    ids_k2: &Tensor,
    tails: &mut TailCursor<'_>,
    pack: &mut StatePack<'_>,
    spec: &BigVganSpec<'_>,
) -> Tensor {
    let mut mult = spec.mult_in;
    let act =
        |t: &Tensor, name: &str, c: u64| snake_with(m, t, name, spec.scale_suf, spec.inv_suf, c);
    let t0 = tails.next(mult, 6);
    let mut x = causal_conv(
        m,
        &x,
        ids_dil[0],
        mult == spec.hop,
        t0.as_ref(),
        pack,
        &format!("{}.0.conv", spec.root),
        mul_dim(STRIDE, mult),
        spec.channels[0],
        spec.in_ch,
        7,
        1,
    );
    for b in 0..4 {
        let ic = spec.channels[b];
        let oc = spec.channels[b + 1];
        let st = spec.strides[b];
        let blk = format!("{}.{}.block", spec.root, b + 1);
        let s0 = act(&x, &format!("{blk}.0"), ic);
        let tt = tails.next(mult, 1);
        x = trans_conv(
            m,
            &s0,
            ids_k2,
            mult == spec.max_up_in,
            tt.as_ref(),
            pack,
            &format!("{blk}.1.conv"),
            mul_dim(STRIDE, mult),
            ic,
            oc,
            st,
        );
        mult *= st;
        for (r, &dil) in spec.dilations.iter().enumerate() {
            let (a1, c1, a2, c2) = if spec.ru_block {
                let ru = format!("{blk}.{}.block", r + 2);
                (
                    format!("{ru}.0"),
                    format!("{ru}.1.conv"),
                    format!("{ru}.2"),
                    format!("{ru}.3.conv"),
                )
            } else {
                let ru = format!("{blk}.{}", r + 2);
                (
                    format!("{ru}.act1"),
                    format!("{ru}.conv1.conv"),
                    format!("{ru}.act2"),
                    format!("{ru}.conv2.conv"),
                )
            };
            let h = act(&x, &a1, oc);
            let tc = tails.next(mult, 6 * dil);
            let h = causal_conv(
                m,
                &h,
                ids_dil[r],
                mult == spec.hop,
                tc.as_ref(),
                pack,
                &c1,
                mul_dim(STRIDE, mult),
                oc,
                oc,
                7,
                dil,
            );
            let h = act(&h, &a2, oc);
            let h = conv1(m, &h, &c2, oc, oc);
            x = x.add(&h);
        }
    }
    let last_c = spec.channels[4];
    let h = act(&x, &format!("{}.5", spec.root), last_c);
    let tf = tails.next(mult, 6);
    tails.assert_done(spec.tail_per_b);
    causal_conv(
        m,
        &h,
        ids_dil[0],
        mult == spec.hop,
        tf.as_ref(),
        pack,
        &format!("{}.6.conv", spec.root),
        mul_dim(STRIDE, mult),
        1,
        last_c,
        7,
        1,
    )
    .reshape(Shape(vec![BATCH.into(), mul_dim(STRIDE, mult)]))
}

/// Verifies matching encoder/decoder hop sizes and returns samples per frame.
pub(crate) fn checked_hop(up_mul: u64, dec: &[u64; 4], dn_mul: u64, enc: &[u64; 4]) -> usize {
    let up = up_mul * dec.iter().product::<u64>();
    let dn = dn_mul * enc.iter().product::<u64>();
    assert_eq!(up, dn, "encoder and decoder hop sizes differ");
    up as usize
}

/// Counts per-batch entries in a packed decoder tail-gather table.
pub(crate) fn tail_ids_len(specs: &[(u64, u64)]) -> usize {
    specs.iter().map(|&(_, p)| p as usize).sum()
}

/// Packed conv-tail and carry floats for a 4-stage BigVGAN tail.
pub(crate) fn bigvgan_state_floats(in_ch: u64, channels: &[u64; 5], dilations: &[u64; 3]) -> usize {
    let mut total = 6 * in_ch;
    for b in 0..4 {
        let ic = channels[b];
        let oc = channels[b + 1];
        total += ic;
        for &d in dilations {
            total += 6 * d * oc;
        }
    }
    (total + 6 * channels[4]) as usize
}

/// Converts unit-range float PCM to rounded signed 16-bit PCM.
pub fn f32_to_s16(pcm: &[f32]) -> Vec<i16> {
    pcm.iter()
        .map(|&y| {
            let v = if y.is_finite() {
                y.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            (v * 32767.0).round_ties_even() as i16
        })
        .collect()
}
