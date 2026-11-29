//! Tencent Hy4-flash vision tower (`HYV4FlashVisionModel` + `vit.perceive`).

use crate::keys::{At, Keys};
use crate::shared::{Dense, part};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Linear, Model, Norm,
    Port, Role, Shape, Tensor, TensorType, Vector, Weights, each,
};

/// Merged 2x2 visual tokens per vision launch.
pub const MERGED: DimName = DimName::named("Merged");

const PATCH_DIM: DimName = DimName::named("PatchDim");
const MERGE_AREA: DimName = DimName::named("MergeArea");
const POS_GRID: DimName = DimName::named("PosGrid");
const MERGE_DIM: DimName = DimName::named("MergeDim");
const OUT_HIDDEN: DimName = DimName::named("OutHidden");

/// Hy4-flash ViT and patch-merger configuration.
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
    pub pos_embed_count: u64,
    pub eps: f32,
    pub max_merged: u64,
}

impl VisionConfig {
    /// Parses `vision_config` from a `hy_v4_flash` `config.json`.
    pub fn read(k: &mut Keys, max_merged: u64) -> Option<Self> {
        let top = At::top();
        let depth: u64 = k.read_or(&top, "vision_config.num_hidden_layers", 0);
        if depth == 0 {
            return None;
        }
        let hidden: u64 = k.read_or(&top, "vision_config.hidden_size", 1152);
        let intermediate: u64 = k.read_or(&top, "vision_config.intermediate_size", 4304);
        let heads: u64 = k.read_or(&top, "vision_config.num_attention_heads", 16);
        let fallback_out: u64 = k.read_or(&top, "vision_config.text_hidden_size", 3072);
        let out_hidden: u64 = k.read_or(&top, "vision_config.out_hidden_size", fallback_out);
        let patch_size: u64 = k.read_or(&top, "vision_config.patch_size", 16);
        let in_channels: u64 = k.read_or(&top, "vision_config.num_channels", 3);
        let merge_size: u64 = k.read_or(&top, "vision_config.spatial_merge_size", 2);
        let max_patches: u64 = k.read_or(&top, "vision_config.max_vit_seq_len", 16_384);
        let eps: f32 = k.read_or(&top, "vision_config.rms_norm_eps", 1e-5);
        Some(Self {
            depth,
            hidden,
            intermediate,
            heads,
            out_hidden,
            patch_size,
            in_channels,
            merge_size,
            pos_embed_count: max_patches + 1,
            eps,
            max_merged,
        })
    }

    /// Small test configuration for interpreter and lowering parity.
    pub fn small() -> Self {
        Self {
            depth: 2,
            hidden: 64,
            intermediate: 128,
            heads: 4,
            out_hidden: 64,
            patch_size: 4,
            in_channels: 3,
            merge_size: 2,
            pos_embed_count: 17,
            eps: 1e-5,
            max_merged: 16,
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

    /// Side length of the learned positional grid.
    pub fn pos_grid(&self) -> u64 {
        ((self.pos_embed_count - 1) as f64).sqrt().round() as u64
    }

    fn dims(&self) -> Vec<Dim> {
        let area = self.merge_area();
        assert!(
            self.hidden.is_multiple_of(self.heads),
            "heads divide hidden"
        );
        let fixed = [
            (PATCH_DIM, self.patch_dim()),
            (MERGE_AREA, area),
            (POS_GRID, self.pos_embed_count),
            (Hidden, self.hidden),
            (Ffn, self.intermediate),
            (Heads, self.heads),
            (HeadDim, self.head_dim()),
            (Layers, self.depth),
            (MERGE_DIM, area * self.hidden),
            (OUT_HIDDEN, self.out_hidden),
        ];
        std::iter::once(Dim::bounded(MERGED, self.max_merged))
            .chain(fixed.into_iter().map(|(n, v)| Dim::fixed(n, v)))
            .collect()
    }
}

#[derive(Weights)]
struct VitLayer<D: Dense> {
    #[shape(Hidden)]
    ln1: Norm,
    #[shape(Hidden)]
    ln1_bias: Vector,
    #[shape(Hidden, Hidden)]
    q: D,
    #[shape(Hidden)]
    q_bias: Vector,
    #[shape(Hidden, Hidden)]
    k: D,
    #[shape(Hidden)]
    k_bias: Vector,
    #[shape(Hidden, Hidden)]
    v: D,
    #[shape(Hidden)]
    v_bias: Vector,
    #[shape(Hidden, Hidden)]
    o: D,
    #[shape(Hidden)]
    o_bias: Vector,
    #[shape(Hidden)]
    ln2: Norm,
    #[shape(Hidden)]
    ln2_bias: Vector,
    #[shape(Hidden, Ffn)]
    fc1: D,
    #[shape(Ffn)]
    fc1_bias: Vector,
    #[shape(Ffn, Hidden)]
    fc2: D,
    #[shape(Hidden)]
    fc2_bias: Vector,
}

#[derive(Weights)]
struct Perceive<D: Dense> {
    #[shape(Hidden)]
    norm: Norm,
    #[shape(MERGE_DIM, MERGE_DIM)]
    fc1: D,
    #[shape(MERGE_DIM)]
    fc1_bias: Vector,
    #[shape(MERGE_DIM, OUT_HIDDEN)]
    fc2: D,
    #[shape(OUT_HIDDEN)]
    fc2_bias: Vector,
}

struct VitWeights<D: Dense> {
    patch_proj: Linear,
    patch_bias: Vector,
    pos_embed: Embed,
    layers: Vec<VitLayer<D>>,
    perceive: Perceive<D>,
}

impl<D: Dense> VitWeights<D> {
    fn declare(m: &Model) -> Self {
        let mut p = Vec::new();
        Self {
            patch_proj: part(m, &mut p, "patch_proj", &[PATCH_DIM.into(), Hidden.into()]),
            patch_bias: part(m, &mut p, "patch_bias", &[Hidden.into()]),
            pos_embed: part(m, &mut p, "pos_embed", &[POS_GRID.into(), Hidden.into()]),
            layers: each(m, "layers", Layers, |_| Vec::new()),
            perceive: part(m, &mut p, "perceive", &[]),
        }
    }
}

fn affine_ln(x: &Tensor, w: &Norm, b: &Vector, eps: f32) -> Tensor {
    x.center().rms_norm(w, eps).add_vector(b)
}

fn patch_tokens<D: Dense>(
    m: &Model,
    w: &VitWeights<D>,
    [patches, pos_ids, pos_w]: [&Tensor; 3],
    n_patches: &DimExpr,
) -> Tensor {
    let flat = |t: &Tensor, tail: DimExpr| t.reshape(vec![n_patches.clone(), tail]);
    let proj = flat(patches, PATCH_DIM.into())
        .matmul(&w.patch_proj)
        .add_vector(&w.patch_bias);
    let pos = m
        .embed(&flat(pos_ids, 4u64.into()), &w.pos_embed)
        .mix(1, &flat(pos_w, 4u64.into()));
    proj.add(&pos)
}

/// Builds the Hy4-flash vision tower graph (outputs `[Merged, OutHidden]`).
pub fn vision_program<D: Dense>(c: &VisionConfig) -> Graph {
    let m = Model::new(c.dims());
    let w = VitWeights::<D>::declare(&m);
    let grid_port = |role, tail: DimExpr, dt| Port {
        role,
        ty: TensorType::new(Shape(vec![MERGED.into(), MERGE_AREA.into(), tail]), dt),
    };
    let [patches, pos_ids, pos_w, bounds] = m.entry(
        EntryKind::Forward,
        [
            grid_port(Role::Tokens, PATCH_DIM.into(), DType::F32),
            grid_port(Role::Positions, 4u64.into(), DType::U32),
            grid_port(Role::Tokens, 4u64.into(), DType::F32),
            grid_port(Role::Positions, 2u64.into(), DType::U32),
        ],
    );
    let p: DimExpr = DimExpr::Dim(MERGED) * DimExpr::Dim(MERGE_AREA);
    let mut x = patch_tokens(&m, &w, [&patches, &pos_ids, &pos_w], &p);

    let bnds = bounds.reshape(vec![p.clone(), 2u64.into()]);
    let scale = (c.head_dim() as f32).powf(-0.5);
    let h_shape = vec![p.clone(), Heads.into(), HeadDim.into()];
    let f_shape = vec![p.clone(), Hidden.into()];

    let lin = |t: &Tensor, w: &D, b: &Vector| w.apply(t).add_vector(b);
    for blk in &w.layers {
        let [attn] = m.composite(Composite::Attention, || {
            let h = affine_ln(&x, &blk.ln1, &blk.ln1_bias, c.eps);
            let qkv = [&blk.q, &blk.k, &blk.v]
                .into_iter()
                .zip([&blk.q_bias, &blk.k_bias, &blk.v_bias])
                .map(|(w, b)| lin(&h, w, b).reshape(h_shape.clone()))
                .collect::<Vec<_>>();
            let o = m
                .attend_packed(false, scale, [&qkv[0], &qkv[1], &qkv[2]], &bnds)
                .reshape(f_shape.clone());
            [lin(&o, &blk.o, &blk.o_bias)]
        });
        x = x.add(&attn);
        let [mlp] = m.composite(Composite::Mlp, || {
            let h = affine_ln(&x, &blk.ln2, &blk.ln2_bias, c.eps);
            [lin(
                &lin(&h, &blk.fc1, &blk.fc1_bias).act(Act::Gelu),
                &blk.fc2,
                &blk.fc2_bias,
            )]
        });
        x = x.add(&mlp);
    }

    // RMSNorm then channel-first 2x2 spatial merge.
    let merged = x
        .rms_norm(&w.perceive.norm, c.eps)
        .reshape(vec![MERGED.into(), MERGE_AREA.into(), Hidden.into()])
        .permute(&[0, 2, 1])
        .reshape(vec![MERGED.into(), MERGE_DIM.into()]);
    let hidden = w
        .perceive
        .fc1
        .apply(&merged)
        .add_vector(&w.perceive.fc1_bias)
        .act(Act::Gelu);
    let out = w
        .perceive
        .fc2
        .apply(&hidden)
        .add_vector(&w.perceive.fc2_bias);
    m.finish([(Role::Logits, &out)])
}
