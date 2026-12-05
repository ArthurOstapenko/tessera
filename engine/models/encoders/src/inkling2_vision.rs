//! Inkling-2 ViT tower with CLS, RoPE, and merger.

use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{Dense, EncoderLayer, affine, layer_norm, part, port};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Linear, Model, Norm,
    Pairs, PathSeg, Role, Tensor, Vector, Weights, each,
};

/// Merged spatial-block visual tokens output per vision launch.
pub const MERGED: DimName = DimName::named("Merged");

/// Total sequence tokens (`CLS + patches`) processed per vision launch.
pub const TOKENS: DimName = DimName::named("Tokens");

const PATCH_DIM: DimName = DimName::named("PatchDim");
const MERGE_AREA: DimName = DimName::named("MergeArea");
const POS_COUNT: DimName = DimName::named("PosCount");
const MERGE_DIM: DimName = DimName::named("MergeDim");
const PROJ_HIDDEN: DimName = DimName::named("ProjHidden");
const OUT_HIDDEN: DimName = DimName::named("OutHidden");

/// Inkling-2 ViT and bilinear-interpolated merger configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub depth: u64,
    pub hidden: u64,
    pub intermediate: u64,
    pub heads: u64,
    pub patch_size: u64,
    pub in_channels: u64,
    pub merge_size: u64,
    pub pos_grid: u64,
    pub proj_hidden: u64,
    pub projector_bias: bool,
    pub out_hidden: u64,
    pub eps: f32,
    pub rope_theta: f32,
    pub max_merged: u64,
    /// The prompt token each image patch replaces.
    pub image_token: u32,
}

impl VisionConfig {
    /// Parses `vision_config` from an Inkling-2 `config.json`.
    pub fn read(k: &mut Keys, max_merged: u64) -> Option<Self> {
        let top = At::top();
        let depth: u64 = k.read_or(&top, "vision_config.num_hidden_layers", 0);
        if depth == 0 {
            return None;
        }
        let hidden: u64 = k.read_or(&top, "vision_config.hidden_size", 1024);
        let ratio: f32 = k.read_or(&top, "vision_config.mlp_ratio", 4.0);
        let default_ffn = ((hidden as f64) * f64::from(ratio)).round() as u64;
        let intermediate: u64 = k.read_or(&top, "vision_config.intermediate_size", default_ffn);
        let heads: u64 = k.read_or(&top, "vision_config.num_attention_heads", 16);
        let fallback_patch: u64 = k.read_or(&top, "vision_config.patch_size", 20);
        let patch_size: u64 = k.read_or(&top, "vision_config.native_patch_size", fallback_patch);
        let in_channels: u64 = k.read_or(&top, "vision_config.num_channels", 3);
        let fallback_merge: u64 = k.read_or(&top, "vision_config.spatial_merge_size", 2);
        let merge_size: u64 = k.read_or(&top, "vision_config.adapter_merge_size", fallback_merge);
        let pos_grid: u64 = k.read_or(&top, "vision_config.posemb_grid_size", 32);
        let proj_hidden: u64 = k.read_or(&top, "vision_config.projection_hidden_dim", 4096);
        let projector_bias: bool = k.read_or(&top, "vision_config.projector_bias", false);
        let fallback_text: u64 = k.read_or(&top, "text_config.hidden_size", 2304);
        let out_hidden: u64 = k.read_or(&top, "vision_config.text_hidden_size", fallback_text);
        let eps: f32 = k.read_or(&top, "vision_config.layer_norm_eps", 1e-5);
        let rope_theta: f32 = k.read_or(&top, "vision_config.rope_parameters.rope_theta", 10_000.0);
        Some(Self {
            depth,
            hidden,
            intermediate,
            heads,
            patch_size,
            in_channels,
            merge_size,
            pos_grid,
            proj_hidden,
            projector_bias,
            out_hidden,
            eps,
            rope_theta,
            max_merged,
            image_token: k.read_or(&top, "image_token_id", 200_054),
        })
    }

    /// Small test configuration for interpreter and Metal lowering checks.
    pub fn small() -> Self {
        Self {
            depth: 2,
            hidden: 64,
            intermediate: 128,
            heads: 4,
            patch_size: 4,
            in_channels: 3,
            merge_size: 2,
            pos_grid: 4,
            proj_hidden: 128,
            projector_bias: false,
            out_hidden: 96,
            eps: 1e-5,
            rope_theta: 10_000.0,
            max_merged: 16,
            image_token: 200_054,
        }
    }

    pub fn patch_dim(&self) -> u64 {
        self.in_channels * self.patch_size * self.patch_size
    }

    pub fn head_dim(&self) -> u64 {
        self.hidden / self.heads
    }

    pub fn merge_area(&self) -> u64 {
        self.merge_size * self.merge_size
    }

    /// Worst-case packed token length across all images.
    pub fn max_tokens(&self) -> u64 {
        self.max_merged * (self.merge_area() + 1)
    }

    fn dims(&self) -> Vec<Dim> {
        let area = self.merge_area();
        assert!(self.hidden.is_multiple_of(self.heads));
        assert!(self.head_dim().is_multiple_of(4));
        vec![
            Dim::bounded(MERGED, self.max_merged),
            Dim::bounded(TOKENS, self.max_tokens()),
            Dim::fixed(PATCH_DIM, self.patch_dim()),
            Dim::fixed(MERGE_AREA, area),
            Dim::fixed(POS_COUNT, self.pos_grid * self.pos_grid),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(Ffn, self.intermediate),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, self.head_dim()),
            Dim::fixed(Layers, self.depth),
            Dim::fixed(MERGE_DIM, area * self.hidden),
            Dim::fixed(PROJ_HIDDEN, self.proj_hidden),
            Dim::fixed(OUT_HIDDEN, self.out_hidden),
        ]
    }
}

struct VitLayer<D: Dense> {
    core: EncoderLayer<D>,
    ls1: Vector,
    ls2: Vector,
}

impl<D: Dense> Weights for VitLayer<D> {
    fn declare(m: &Model, path: &mut Vec<PathSeg>, shape: &[DimExpr]) -> Self {
        Self {
            core: EncoderLayer::<D>::declare(m, path, shape),
            ls1: part(m, path, "ls1", &[Hidden.into()]),
            ls2: part(m, path, "ls2", &[Hidden.into()]),
        }
    }
}

struct VitWeights<D: Dense> {
    class_embed: Vector,
    cls_pos: Vector,
    patch_proj: Linear,
    pos_embed: Embed,
    ln_pre: Norm,
    ln_pre_bias: Vector,
    layers: Vec<VitLayer<D>>,
    proj_in: D,
    proj_in_bias: Option<Vector>,
    proj_out: D,
    proj_out_bias: Option<Vector>,
}

impl<D: Dense> VitWeights<D> {
    fn declare(m: &Model, projector_bias: bool) -> Self {
        let mut p = Vec::new();
        Self {
            class_embed: part(m, &mut p, "class_embed", &[Hidden.into()]),
            cls_pos: part(m, &mut p, "cls_pos", &[Hidden.into()]),
            patch_proj: part(m, &mut p, "patch_proj", &[PATCH_DIM.into(), Hidden.into()]),
            pos_embed: part(m, &mut p, "pos_embed", &[POS_COUNT.into(), Hidden.into()]),
            ln_pre: part(m, &mut p, "ln_pre", &[Hidden.into()]),
            ln_pre_bias: part(m, &mut p, "ln_pre_bias", &[Hidden.into()]),
            layers: each(m, "layers", Layers, |_| Vec::new()),
            proj_in: part(
                m,
                &mut p,
                "proj_in",
                &[MERGE_DIM.into(), PROJ_HIDDEN.into()],
            ),
            proj_in_bias: projector_bias
                .then(|| part(m, &mut p, "proj_in_bias", &[PROJ_HIDDEN.into()])),
            proj_out: part(
                m,
                &mut p,
                "proj_out",
                &[PROJ_HIDDEN.into(), OUT_HIDDEN.into()],
            ),
            proj_out_bias: projector_bias
                .then(|| part(m, &mut p, "proj_out_bias", &[OUT_HIDDEN.into()])),
        }
    }
}

fn opt_bias(x: Tensor, b: Option<&Vector>) -> Tensor {
    match b {
        Some(v) => x.add_vector(v),
        None => x,
    }
}

/// Builds the Inkling-2 vision tower graph outputting `[Merged, OutHidden]`.
pub fn vision_program<D: Dense>(c: &VisionConfig) -> Graph {
    let m = Model::new(c.dims());
    let w = VitWeights::<D>::declare(&m, c.projector_bias);
    let tok_port = |role, tail: DimExpr, dt| port(role, vec![TOKENS.into(), tail], dt);
    let patch_idx_port = port(Role::Positions, [MERGED, MERGE_AREA], DType::U32);
    let [
        patches,
        pos_ids,
        pos_w,
        is_cls,
        rot_coords,
        bounds,
        patch_index,
    ] = m.entry(
        EntryKind::Forward,
        [
            tok_port(Role::Tokens, PATCH_DIM.into(), DType::F32),
            tok_port(Role::Positions, 4u64.into(), DType::U32),
            tok_port(Role::Tokens, 4u64.into(), DType::F32),
            tok_port(Role::Tokens, 1u64.into(), DType::F32),
            tok_port(Role::Positions, 3u64.into(), DType::U32),
            tok_port(Role::Positions, 2u64.into(), DType::U32),
            patch_idx_port,
        ],
    );

    let patch_emb = patches.matmul(&w.patch_proj);
    let pos_emb = m.embed(&pos_ids, &w.pos_embed).mix(1, &pos_w);
    let cls_vec = patch_emb
        .scale(0.0)
        .add_vector(&w.class_embed)
        .add_vector(&w.cls_pos);
    let cls_term = cls_vec.mul(&is_cls.expand(1, Hidden));
    let mut x = layer_norm(
        &patch_emb.add(&pos_emb).add(&cls_term),
        &w.ln_pre,
        &w.ln_pre_bias,
        c.eps,
    );

    let rf = (c.head_dim() / 4) as u32;
    let sections = [rf, rf, 0];
    let scale = (c.head_dim() as f32).powf(-0.5);
    let h_shape = vec![TOKENS.into(), Heads.into(), HeadDim.into()];
    let f_shape = vec![TOKENS.into(), Hidden.into()];

    for layer in &w.layers {
        let blk = &layer.core;
        let [attn] = m.composite(Composite::Attention, || {
            let h = layer_norm(&x, &blk.ln1, &blk.ln1_bias, c.eps);
            let q = affine(&h, &blk.q, &blk.q_bias)
                .reshape(h_shape.clone())
                .mrope_pairs(&rot_coords, c.rope_theta, sections, false, Pairs::Adjacent);
            let k = affine(&h, &blk.k, &blk.k_bias)
                .reshape(h_shape.clone())
                .mrope_pairs(&rot_coords, c.rope_theta, sections, false, Pairs::Adjacent);
            let v = affine(&h, &blk.v, &blk.v_bias).reshape(h_shape.clone());
            let o = m
                .attend_packed(false, scale, [&q, &k, &v], &bounds)
                .reshape(f_shape.clone());
            [affine(&o, &blk.o, &blk.o_bias).mul_vector(&layer.ls1)]
        });
        x = x.add(&attn);
        let [mlp] = m.composite(Composite::Mlp, || {
            let h = layer_norm(&x, &blk.ln2, &blk.ln2_bias, c.eps);
            let inner = affine(&h, &blk.fc1, &blk.fc1_bias).act(Act::Gelu);
            [affine(&inner, &blk.fc2, &blk.fc2_bias).mul_vector(&layer.ls2)]
        });
        x = x.add(&mlp);
    }

    let p_count: DimExpr = DimExpr::Dim(MERGED) * DimExpr::Dim(MERGE_AREA);
    let patch_states = x
        .gather(&patch_index.reshape(vec![p_count]))
        .reshape(vec![MERGED.into(), MERGE_DIM.into()]);
    let hidden = opt_bias(w.proj_in.apply(&patch_states), w.proj_in_bias.as_ref()).act(Act::Gelu);
    let out = opt_bias(w.proj_out.apply(&hidden), w.proj_out_bias.as_ref());
    m.finish([(Role::Logits, &out)])
}
