//! Pixtral vision encoder with 2D RoPE, patch merger, and adapter.

use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::rope_scale::rope_by_table;
use tessera_models_core::shared::{Dense, part};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, EntryKind, Graph, Linear, Model, Norm, Pairs,
    PathSeg, Port, Role, TensorType, Vector, Weights,
};

/// Merged visual tokens per vision launch.
pub const MERGED: DimName = DimName::named("Merged");

const PATCH_DIM: DimName = DimName::named("PatchDim");
const MERGE_AREA: DimName = DimName::named("MergeArea");
const MERGE_DIM: DimName = DimName::named("MergeDim");
const ROPE_HALF: DimName = DimName::named("RopeHalf");
const OUT_HIDDEN: DimName = DimName::named("OutHidden");

/// Pixtral vision encoder and patch-merger adapter configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub depth: u64,
    pub hidden: u64,
    pub intermediate: u64,
    pub heads: u64,
    pub out_hidden: u64,
    pub patch_size: u64,
    pub in_channels: u64,
    pub merge_size: u64,
    pub max_image_size: u64,
    pub max_merged: u64,
    pub rope_theta: f32,
    pub eps: f32,
    pub pre_projector_norm: bool,
    pub adapter_bias: bool,
    pub gelu_tanh: bool,
    pub image_token: u32,
    pub image_break_token: u32,
    pub image_end_token: u32,
}

impl VisionConfig {
    /// Parses `vision_encoder` from a Mistral 5 `params.json`.
    pub fn read(k: &mut Keys, max_merged: u64) -> Option<Self> {
        let top = At::top();
        let depth: u64 = k.read_or(&top, "vision_encoder.num_hidden_layers", 0);
        if depth == 0 {
            return None;
        }
        let base = Self::mistral5_nano(max_merged);
        let proj_id: String =
            k.read_or(&top, "vision_encoder.mm_projector_id", "patch_merge".into());
        let merge_size = if proj_id == "patch_merge" {
            k.read_or(&top, "vision_encoder.spatial_merge_size", base.merge_size)
        } else {
            1
        };
        let img_sz: u64 = k.read_or(&top, "vision_encoder.image_size", base.max_image_size);
        let fallback_out = k.read_or(&top, "hidden_size", base.out_hidden);
        let text_out = k.read_or(&top, "text_config.hidden_size", fallback_out);
        let mut cfg = Self {
            depth,
            hidden: k.read_or(&top, "vision_encoder.hidden_size", base.hidden),
            intermediate: k.read_or(&top, "vision_encoder.intermediate_size", base.intermediate),
            heads: k.read_or(&top, "vision_encoder.num_attention_heads", base.heads),
            out_hidden: k.read_or(&top, "dim", text_out),
            patch_size: k.read_or(&top, "vision_encoder.patch_size", base.patch_size),
            in_channels: k.read_or(&top, "vision_encoder.num_channels", base.in_channels),
            merge_size,
            max_image_size: k.read_or(&top, "vision_encoder.max_image_size", img_sz),
            max_merged,
            rope_theta: k.read_or(&top, "vision_encoder.rope_theta", base.rope_theta),
            eps: k.read_or(&top, "norm_eps", base.eps),
            pre_projector_norm: k.read_or(
                &top,
                "vision_encoder.add_pre_mm_projector_layer_norm",
                base.pre_projector_norm,
            ),
            adapter_bias: k.read_or(&top, "vision_encoder.adapter_bias", base.adapter_bias),
            gelu_tanh: k.read_or(
                &top,
                "vision_encoder.projector_gelu_tanh_approximate",
                base.gelu_tanh,
            ),
            image_token: k.read_or(&top, "vision_encoder.image_token_id", base.image_token),
            image_break_token: k.read_or(
                &top,
                "vision_encoder.image_break_token_id",
                base.image_break_token,
            ),
            image_end_token: k.read_or(
                &top,
                "vision_encoder.image_end_token_id",
                base.image_end_token,
            ),
        };
        if cfg.max_merged == 0 {
            cfg.max_merged = cfg.default_max_merged();
        }
        Some(cfg)
    }

    /// Released Mistral 5 Nano Pixtral vision tower sizes.
    pub fn mistral5_nano(max_merged: u64) -> Self {
        let mut cfg = Self {
            depth: 30,
            hidden: 2048,
            intermediate: 6144,
            heads: 16,
            out_hidden: 3072,
            patch_size: 14,
            in_channels: 3,
            merge_size: 2,
            max_image_size: 1540,
            rope_theta: 10_000.0,
            eps: 1e-5,
            pre_projector_norm: true,
            adapter_bias: false,
            gelu_tanh: true,
            image_token: 10,
            image_break_token: 12,
            image_end_token: 13,
            max_merged,
        };
        if cfg.max_merged == 0 {
            cfg.max_merged = cfg.default_max_merged();
        }
        cfg
    }

    /// Small test configuration for interpreter and lowering checks.
    pub fn small() -> Self {
        Self {
            depth: 2,
            hidden: 32,
            intermediate: 48,
            heads: 4,
            out_hidden: 40,
            patch_size: 4,
            in_channels: 3,
            merge_size: 2,
            max_image_size: 64,
            rope_theta: 10_000.0,
            eps: 1e-5,
            pre_projector_norm: true,
            adapter_bias: false,
            gelu_tanh: true,
            image_token: 10,
            image_break_token: 12,
            image_end_token: 13,
            max_merged: 16,
        }
    }

    /// Packed patch vector width (`in_channels * patch_size^2`).
    pub fn patch_dim(&self) -> u64 {
        self.in_channels * self.patch_size * self.patch_size
    }

    /// Channels per vision attention head.
    pub fn head_dim(&self) -> u64 {
        self.hidden / self.heads
    }

    /// Default merged token cap for a square `max_image_size` image.
    pub fn default_max_merged(&self) -> u64 {
        let side = (self.max_image_size / (self.patch_size * self.merge_size).max(1)).max(1);
        side * side
    }

    fn dims(&self) -> Vec<Dim> {
        let (area, hd) = (self.merge_size * self.merge_size, self.head_dim());
        assert!(self.hidden.is_multiple_of(self.heads) && hd.is_multiple_of(4));
        vec![
            Dim::bounded(MERGED, self.max_merged),
            Dim::fixed(PATCH_DIM, self.patch_dim()),
            Dim::fixed(MERGE_AREA, area),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(Ffn, self.intermediate),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, hd),
            Dim::fixed(ROPE_HALF, hd / 2),
            Dim::fixed(Layers, self.depth),
            Dim::fixed(MERGE_DIM, area * self.hidden),
            Dim::fixed(OUT_HIDDEN, self.out_hidden),
        ]
    }
}

struct VitLayer<D: Dense> {
    attn_norm: Norm,
    wq: D,
    wk: D,
    wv: D,
    wo: D,
    ffn_norm: Norm,
    w1: D,
    w2: D,
    w3: D,
}

impl<D: Dense> VitLayer<D> {
    fn declare(m: &Model, p: &mut Vec<PathSeg>) -> Self {
        let (h, f): (DimExpr, DimExpr) = (Hidden.into(), Ffn.into());
        Self {
            attn_norm: part(m, p, "attn_norm", std::slice::from_ref(&h)),
            wq: part(m, p, "wq", &[h.clone(), h.clone()]),
            wk: part(m, p, "wk", &[h.clone(), h.clone()]),
            wv: part(m, p, "wv", &[h.clone(), h.clone()]),
            wo: part(m, p, "wo", &[h.clone(), h.clone()]),
            ffn_norm: part(m, p, "ffn_norm", std::slice::from_ref(&h)),
            w1: part(m, p, "w1", &[h.clone(), f.clone()]),
            w2: part(m, p, "w2", &[f.clone(), h.clone()]),
            w3: part(m, p, "w3", &[h, f]),
        }
    }
}

struct VitWeights<D: Dense> {
    patch_conv: Linear,
    ln_pre: Norm,
    layers: Vec<VitLayer<D>>,
    pre_projector_norm: Option<Norm>,
    patch_merger: Option<D>,
    adapter_in: D,
    adapter_in_bias: Option<Vector>,
    adapter_out: D,
    adapter_out_bias: Option<Vector>,
}

fn opt_part<T: Weights>(
    m: &Model,
    p: &mut Vec<PathSeg>,
    on: bool,
    name: &str,
    sh: &[DimExpr],
) -> Option<T> {
    on.then(|| part(m, p, name, sh))
}

impl<D: Dense> VitWeights<D> {
    fn declare(m: &Model, c: &VisionConfig) -> Self {
        let mut root = Vec::new();
        let (h, out): (DimExpr, DimExpr) = (Hidden.into(), OUT_HIDDEN.into());
        let patch_conv = part(m, &mut root, "patch_conv", &[PATCH_DIM.into(), h.clone()]);
        let ln_pre = part(m, &mut root, "ln_pre", std::slice::from_ref(&h));
        let mut layers = Vec::with_capacity(c.depth as usize);
        for l in 0..c.depth as usize {
            let mut p = vec![PathSeg::Field("layers".into()), PathSeg::Index(l as u32)];
            layers.push(VitLayer::declare(m, &mut p));
        }
        let pre_projector_norm = opt_part(
            m,
            &mut root,
            c.pre_projector_norm,
            "pre_projector_norm",
            std::slice::from_ref(&h),
        );
        let patch_merger = opt_part(
            m,
            &mut root,
            c.merge_size > 1,
            "patch_merger",
            &[MERGE_DIM.into(), h.clone()],
        );
        let adapter_in = part(m, &mut root, "adapter_in", &[h, out.clone()]);
        let adapter_in_bias = opt_part(
            m,
            &mut root,
            c.adapter_bias,
            "adapter_in_bias",
            std::slice::from_ref(&out),
        );
        let adapter_out = part(m, &mut root, "adapter_out", &[out.clone(), out.clone()]);
        let adapter_out_bias = opt_part(m, &mut root, c.adapter_bias, "adapter_out_bias", &[out]);
        Self {
            patch_conv,
            ln_pre,
            layers,
            pre_projector_norm,
            patch_merger,
            adapter_in,
            adapter_in_bias,
            adapter_out,
            adapter_out_bias,
        }
    }
}

/// Builds the Pixtral vision tower graph outputting `[Merged, OutHidden]`.
pub fn vision_program<D: Dense>(c: &VisionConfig) -> Graph {
    let m = Model::new(c.dims());
    let w = VitWeights::<D>::declare(&m, c);
    let [patches, rope_cos, rope_sin, bounds] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([MERGED, MERGE_AREA, PATCH_DIM], DType::F32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([MERGED, MERGE_AREA, ROPE_HALF], DType::F32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([MERGED, MERGE_AREA, ROPE_HALF], DType::F32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new(
                    vec![MERGED.into(), MERGE_AREA.into(), 2u64.into()],
                    DType::U32,
                ),
            },
        ],
    );

    let p: DimExpr = DimExpr::Dim(MERGED) * DimExpr::Dim(MERGE_AREA);
    let head_shape = [p.clone(), Heads.into(), HeadDim.into()];
    let cos = rope_cos.reshape(vec![p.clone(), ROPE_HALF.into()]);
    let sin = rope_sin.reshape(vec![p.clone(), ROPE_HALF.into()]);
    let bnds = bounds.reshape(vec![p.clone(), 2u64.into()]);
    let scale = (c.head_dim() as f32).powf(-0.5);

    let mut x = patches
        .reshape(vec![p.clone(), PATCH_DIM.into()])
        .matmul(&w.patch_conv)
        .rms_norm(&w.ln_pre, c.eps);

    for layer in &w.layers {
        let [attn] = m.composite(Composite::Attention, || {
            let h = x.rms_norm(&layer.attn_norm, c.eps);
            let q = rope_by_table(
                &layer.wq.apply(&h).reshape(head_shape.to_vec()),
                [&cos, &sin],
                std::slice::from_ref(&p),
                (ROPE_HALF.into(), Pairs::Adjacent),
            )
            .reshape(head_shape.to_vec());
            let k = rope_by_table(
                &layer.wk.apply(&h).reshape(head_shape.to_vec()),
                [&cos, &sin],
                std::slice::from_ref(&p),
                (ROPE_HALF.into(), Pairs::Adjacent),
            )
            .reshape(head_shape.to_vec());
            let v = layer.wv.apply(&h).reshape(head_shape.to_vec());
            let o = m
                .attend_packed(false, scale, [&q, &k, &v], &bnds)
                .reshape(vec![p.clone(), Hidden.into()]);
            [layer.wo.apply(&o)]
        });
        x = x.add(&attn);

        let [mlp] = m.composite(Composite::Mlp, || {
            let h = x.rms_norm(&layer.ffn_norm, c.eps);
            let inner = layer.w1.apply(&h).act(Act::Silu).mul(&layer.w3.apply(&h));
            [layer.w2.apply(&inner)]
        });
        x = x.add(&mlp);
    }

    if let Some(norm) = &w.pre_projector_norm {
        x = x.rms_norm(norm, c.eps);
    }
    if let Some(merger) = &w.patch_merger {
        // Channel-first 2x2 unfold: `[Merged, MergeArea, Hidden] -> [Merged, Hidden * MergeArea]`.
        let unfolded = x
            .reshape(vec![MERGED.into(), MERGE_AREA.into(), Hidden.into()])
            .permute(&[0, 2, 1])
            .reshape(vec![MERGED.into(), MERGE_DIM.into()]);
        x = merger.apply(&unfolded);
    } else {
        x = x.reshape(vec![MERGED.into(), Hidden.into()]);
    }

    let mut hidden = w.adapter_in.apply(&x);
    if let Some(b) = &w.adapter_in_bias {
        hidden = hidden.add_vector(b);
    }
    let act = if c.gelu_tanh {
        Act::GeluTanh
    } else {
        Act::Gelu
    };
    let mut out = w.adapter_out.apply(&hidden.act(act));
    if let Some(b) = &w.adapter_out_bias {
        out = out.add_vector(b);
    }
    m.finish([(Role::Logits, &out)])
}
