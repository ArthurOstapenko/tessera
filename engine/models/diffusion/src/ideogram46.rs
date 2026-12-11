//! Ideogram 4.6 dev single-stream Diffusion Transformer (DiT).

use tessera_models_core::keys::Keys;
use tessera_models_core::shared::{join_rows, port};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Linear, Model, Norm,
    Role, Vector, Weights,
};

/// Latent channels per 2x2 output image patch (`32 * 2 * 2`).
pub const IN_CHANNELS: u64 = 128;
/// Latent channels per 4x4 reference image patch (`32 * 4 * 4`).
pub const REF_CHANNELS: u64 = 512;
const LLM_FEATURES: u64 = 53_248;
const ADALN_DIM: u64 = 512;

pub const TEXT_ROWS: DimName = DimName::named("TextRows");
pub const REF_ROWS: DimName = DimName::named("RefRows");
const COND_ROWS: DimName = DimName::named("CondRows");
const IMG_ROWS: DimName = DimName::named("ImgRows");
pub const STEP_ROWS: DimName = DimName::named("StepRows");
const IN_CH: DimName = DimName::named("InCh");
const REF_CH: DimName = DimName::named("RefCh");
const LLM_DIM: DimName = DimName::named("LlmDim");
const ADALN: DimName = DimName::named("AdalnDim");
const QKV_DIM: DimName = DimName::named("QkvDim");
const MOD_DIM: DimName = DimName::named("ModDim");
const ALL_MOD: DimName = DimName::named("AllMod");

/// Default maximum timestep rows batched through [`adaln_program`].
pub const MAX_ADALN_STEPS: u64 = 64;

/// Configuration for the Ideogram 4.6 transformer backbone.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub ffn: u64,
    pub adaln_dim: u64,
    pub in_channels: u64,
    pub ref_in_channels: u64,
    pub llm_features_dim: u64,
    pub rope_theta: f32,
    pub mrope_section: [u32; 3],
    pub norm_eps: f32,
    pub max_cond: u64,
    pub max_img: u64,
}

impl Config {
    /// Parses `transformer/config.json` with launch bounds `[max_cond, max_img]`.
    pub fn read(k: &mut Keys, max_cond: u64, max_img: u64) -> Self {
        let heads: u64 = k.need(&["num_attention_heads"]);
        let head_dim: u64 = k.need(&["attention_head_dim"]);
        let hidden = heads * head_dim;
        let raw_sec: [u32; 3] = k.read_or(
            &tessera_models_core::keys::At::top(),
            "mrope_section",
            [24, 20, 20],
        );
        // Interleaved MRoPE ignores section[0], pad to `head_dim / 2`.
        let half = (head_dim / 2) as u32;
        let s0 = half.saturating_sub(raw_sec[1] + raw_sec[2]);
        let adaln_dim: u64 = k.read_or(
            &tessera_models_core::keys::At::top(),
            "adaln_dim",
            ADALN_DIM,
        );
        Self {
            hidden,
            layers: k.need(&["num_layers"]),
            heads,
            head_dim,
            ffn: k.need(&["intermediate_size"]),
            adaln_dim,
            in_channels: k.read_or(
                &tessera_models_core::keys::At::top(),
                "in_channels",
                IN_CHANNELS,
            ),
            ref_in_channels: k.read_or(
                &tessera_models_core::keys::At::top(),
                "ref_in_channels",
                REF_CHANNELS,
            ),
            llm_features_dim: k.read_or(
                &tessera_models_core::keys::At::top(),
                "llm_features_dim",
                LLM_FEATURES,
            ),
            rope_theta: k.read_or(
                &tessera_models_core::keys::At::top(),
                "rope_theta",
                5_000_000.0,
            ),
            mrope_section: [s0, raw_sec[1], raw_sec[2]],
            norm_eps: k.read_or(&tessera_models_core::keys::At::top(), "norm_eps", 1e-5),
            max_cond,
            max_img,
        }
    }

    /// Small test configuration for CPU and CUDA parity checks.
    pub fn small() -> Self {
        Self {
            hidden: 128,
            layers: 2,
            heads: 2,
            head_dim: 64,
            ffn: 256,
            adaln_dim: 64,
            in_channels: 32,
            ref_in_channels: 64,
            llm_features_dim: 128,
            rope_theta: 5_000_000.0,
            mrope_section: [12, 10, 10],
            norm_eps: 1e-5,
            max_cond: 32,
            max_img: 64,
        }
    }

    fn step_dims(&self) -> Vec<Dim> {
        vec![
            Dim::bounded(COND_ROWS, self.max_cond),
            Dim::bounded(IMG_ROWS, self.max_img),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(Layers, self.layers),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, self.head_dim),
            Dim::fixed(Ffn, self.ffn),
            Dim::fixed(IN_CH, self.in_channels),
            Dim::fixed(QKV_DIM, 3 * self.hidden),
            Dim::fixed(ALL_MOD, (self.layers * 4 + 1) * self.hidden),
        ]
    }
}

/// Ideogram 4.6 sinusoidal timestep embedding for `t` in `[0, 1]`.
pub fn sinusoidal(t: f32, dim: usize) -> Vec<f32> {
    let scaled = 1e4_f32 * t;
    let half = dim / 2;
    let step = (1e4_f64.ln() / (half - 1) as f64) as f32;
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-(i as f32) * step).exp();
        let (s, c) = (scaled * freq).sin_cos();
        out[i] = s;
        out[half + i] = c;
    }
    out
}

/// One-shot conditioning weights (text projection, reference projection, indicators).
#[derive(Weights)]
struct CondWeights {
    #[shape(LLM_DIM)]
    llm_cond_norm: Norm,
    #[shape(LLM_DIM, Hidden)]
    llm_cond_proj: Linear,
    #[shape(Hidden)]
    llm_cond_proj_bias: Vector,
    #[shape(REF_CH, Hidden)]
    ref_latent_proj: Linear,
    #[shape(Hidden)]
    ref_latent_proj_bias: Vector,
    #[shape(2, Hidden)]
    img_indicator: Embed,
    #[shape(2, Hidden)]
    ref_indicator: Embed,
}

/// One-shot conditioning graph run once per request before Euler stepping.
pub fn cond_program(c: &Config, max_text: u64, max_ref: u64) -> Graph {
    let dims = vec![
        Dim::bounded(TEXT_ROWS, max_text),
        Dim::bounded(REF_ROWS, max_ref.max(1)),
        Dim::fixed(Hidden, c.hidden),
        Dim::fixed(LLM_DIM, c.llm_features_dim),
        Dim::fixed(REF_CH, c.ref_in_channels),
    ];
    let m = Model::new(dims);
    let w: CondWeights = tessera_trace::declare(&m);
    let [llm, refs, ind_ids] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Keys, [TEXT_ROWS, LLM_DIM], DType::F32),
            port(Role::Keys, [REF_ROWS, REF_CH], DType::F32),
            port(Role::Tokens, vec![2u64.into()], DType::U32),
        ],
    );
    let ii = m.embed(&ind_ids, &w.img_indicator);
    let ri = m.embed(&ind_ids, &w.ref_indicator);
    let img0 = ii.slice(0, 0u64, 1u64).reshape([Hidden]);
    let img1 = ii.slice(0, 1u64, 1u64).reshape([Hidden]);
    let ref0 = ri.slice(0, 0u64, 1u64).reshape([Hidden]);
    let ref1 = ri.slice(0, 1u64, 1u64).reshape([Hidden]);
    let text_bias = Vector::of(img0.add(&ref0).add_vector(&w.llm_cond_proj_bias));
    let ref_bias = Vector::of(img0.add(&ref1).add_vector(&w.ref_latent_proj_bias));
    let out_ind = img1.add(&ref0);

    let text_h = llm
        .rms_norm(&w.llm_cond_norm, 1e-6)
        .matmul(&w.llm_cond_proj)
        .add_vector(&text_bias);
    let ref_h = refs.matmul(&w.ref_latent_proj).add_vector(&ref_bias);
    m.finish([
        (Role::Logits, &text_h),
        (Role::Taps, &ref_h),
        (Role::Taps, &out_ind),
    ])
}

/// Per-layer AdaLN modulation weights.
#[derive(Weights)]
struct AdalnBlock {
    #[shape(ADALN, MOD_DIM)]
    adaln_mod: Linear,
    #[shape(MOD_DIM)]
    adaln_mod_bias: Vector,
}

/// Timestep MLP and per-layer AdaLN projection weights.
#[derive(Weights)]
struct AdalnWeights {
    #[shape(Hidden, Hidden)]
    t_in: Linear,
    #[shape(Hidden)]
    t_in_bias: Vector,
    #[shape(Hidden, Hidden)]
    t_out: Linear,
    #[shape(Hidden)]
    t_out_bias: Vector,
    #[shape(Hidden, ADALN)]
    adaln_proj: Linear,
    #[shape(ADALN)]
    adaln_proj_bias: Vector,
    #[shape(Layers)]
    layers: Vec<AdalnBlock>,
    #[shape(ADALN, Hidden)]
    final_adaln: Linear,
    #[shape(Hidden)]
    final_adaln_bias: Vector,
}

/// Batched AdaLN timestep projection graph across up to `max_steps` steps.
pub fn adaln_program(c: &Config, max_steps: u64) -> Graph {
    let dims = vec![
        Dim::bounded(STEP_ROWS, max_steps.max(1)),
        Dim::fixed(Hidden, c.hidden),
        Dim::fixed(Layers, c.layers),
        Dim::fixed(ADALN, c.adaln_dim),
        Dim::fixed(MOD_DIM, 4 * c.hidden),
    ];
    let m = Model::new(dims);
    let w: AdalnWeights = tessera_trace::declare(&m);
    let [t_sin] = m.entry(
        EntryKind::Forward,
        [port(Role::Keys, [STEP_ROWS, Hidden], DType::F32)],
    );
    let t_cond = t_sin
        .matmul(&w.t_in)
        .add_vector(&w.t_in_bias)
        .act(Act::Silu)
        .matmul(&w.t_out)
        .add_vector(&w.t_out_bias);
    let adaln_in = t_cond
        .matmul(&w.adaln_proj)
        .add_vector(&w.adaln_proj_bias)
        .act(Act::Silu);
    let layer_mods: Vec<_> = w
        .layers
        .iter()
        .map(|blk| {
            adaln_in
                .matmul(&blk.adaln_mod)
                .add_vector(&blk.adaln_mod_bias)
        })
        .collect();
    let final_mod = adaln_in
        .act(Act::Silu)
        .matmul(&w.final_adaln)
        .add_vector(&w.final_adaln_bias);
    let mut outs = Vec::with_capacity(layer_mods.len() + 1);
    for t in &layer_mods {
        outs.push((Role::Taps, t));
    }
    outs.push((Role::Logits, &final_mod));
    m.finish_many(&outs)
}

/// One Ideogram 4.6 single-stream transformer layer.
#[derive(Weights)]
struct Block {
    #[shape(Hidden)]
    attn_norm1: Norm,
    #[shape(Hidden)]
    attn_norm2: Norm,
    #[shape(Hidden)]
    ffn_norm1: Norm,
    #[shape(Hidden)]
    ffn_norm2: Norm,
    #[shape(Hidden, QKV_DIM)]
    qkv: Linear,
    #[shape(HeadDim)]
    q_norm: Norm,
    #[shape(HeadDim)]
    k_norm: Norm,
    #[shape(Hidden, Hidden)]
    o: Linear,
    #[shape(Hidden, Ffn)]
    w1: Linear,
    #[shape(Ffn, Hidden)]
    w2: Linear,
    #[shape(Hidden, Ffn)]
    w3: Linear,
}

/// Denoising step backbone weights.
#[derive(Weights)]
struct StepWeights {
    #[shape(IN_CH, Hidden)]
    input_proj: Linear,
    #[shape(Hidden)]
    input_proj_bias: Vector,
    #[shape(Layers)]
    layers: Vec<Block>,
    #[shape(Hidden, IN_CH)]
    final_linear: Linear,
    #[shape(IN_CH)]
    final_linear_bias: Vector,
}

/// Separate launches keep the Euler product rounded to F32.
pub fn euler_program(max_rows: u64) -> [Graph; 2] {
    let model = || {
        Model::new(vec![
            Dim::bounded(IMG_ROWS, max_rows),
            Dim::fixed(IN_CH, IN_CHANNELS),
        ])
    };
    let row = || port(Role::Tokens, [IMG_ROWS, IN_CH], DType::F32);
    let scale = model();
    let [v, dt] = scale.entry(
        EntryKind::Forward,
        [row(), port(Role::Keys, [IN_CH], DType::F32)],
    );
    let delta = v.mul_vector(&Vector::of(dt));
    let add = model();
    let [z, d] = add.entry(EntryKind::Forward, [row(), row()]);
    [
        scale.finish([(Role::Logits, &delta)]),
        add.finish([(Role::Logits, &z.add(&d))]),
    ]
}

/// Single Euler denoising step graph with precomputed conditioning and AdaLN.
pub fn step_program(c: &Config) -> Graph {
    let m = Model::new(c.step_dims());
    let w: StepWeights = tessera_trace::declare(&m);
    let total: DimExpr = COND_ROWS + IMG_ROWS;
    let [cond_h, x_img, img_ind, mod_all, positions, bounds] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Keys, [COND_ROWS, Hidden], DType::F32),
            port(Role::Tokens, [IMG_ROWS, IN_CH], DType::F32),
            port(Role::Keys, [Hidden], DType::F32),
            port(Role::Keys, [ALL_MOD], DType::F32),
            port(
                Role::Positions,
                vec![total.clone(), 3u64.into()],
                DType::U32,
            ),
            port(
                Role::Positions,
                vec![total.clone(), 2u64.into()],
                DType::U32,
            ),
        ],
    );
    let img_bias = Vector::of(img_ind.add_vector(&w.input_proj_bias));
    let img_h = x_img.matmul(&w.input_proj).add_vector(&img_bias);
    let mut x = join_rows(&cond_h, &img_h);

    let scale = (c.head_dim as f32).powf(-0.5);
    let head_shape = vec![total.clone(), Heads.into(), HeadDim.into()];
    let flat_shape = vec![total, Hidden.into()];
    let h = c.hidden;

    for (i, blk) in w.layers.iter().enumerate() {
        // The last layer's MLP runs on image rows only.
        let last = i + 1 == w.layers.len();
        let [next_x] = m.composite(Composite::Layer, || {
            let base = (i as u64) * 4 * h;
            let scale_msa = Vector::of(mod_all.slice(0, base, h));
            let gate_msa = Vector::of(mod_all.slice(0, base + h, h));
            let scale_mlp = Vector::of(mod_all.slice(0, base + 2 * h, h));
            let gate_mlp = Vector::of(mod_all.slice(0, base + 3 * h, h));

            let [attn] = m.composite(Composite::Attention, || {
                let n1 = x.rms_norm(&blk.attn_norm1, c.norm_eps);
                let h_in = n1.mul_vector(&scale_msa).add(&n1);
                let qkv = h_in.matmul(&blk.qkv);
                let q = qkv
                    .slice(1, 0u64, h)
                    .reshape(head_shape.clone())
                    .rms_norm(&blk.q_norm, 1e-5)
                    .mrope(&positions, c.rope_theta, c.mrope_section, true);
                let k = qkv
                    .slice(1, h, h)
                    .reshape(head_shape.clone())
                    .rms_norm(&blk.k_norm, 1e-5)
                    .mrope(&positions, c.rope_theta, c.mrope_section, true);
                let v = qkv.slice(1, 2 * h, h).reshape(head_shape.clone());
                let o = m
                    .attend_packed(false, scale, [&q, &k, &v], &bounds)
                    .reshape(flat_shape.clone());
                [o.matmul(&blk.o)]
            });
            let (x, attn) = match last {
                true => (
                    x.slice(0, COND_ROWS, IMG_ROWS),
                    attn.slice(0, COND_ROWS, IMG_ROWS),
                ),
                false => (x.clone(), attn),
            };
            let mid = x.add(
                &attn
                    .rms_norm(&blk.attn_norm2, c.norm_eps)
                    .mul_vector(&gate_msa),
            );

            let [mlp] = m.composite(Composite::Mlp, || {
                let n2 = mid.rms_norm(&blk.ffn_norm1, c.norm_eps);
                let h_in = n2.mul_vector(&scale_mlp).add(&n2);
                let gate = h_in.matmul(&blk.w1);
                let up = h_in.matmul(&blk.w3);
                [gate.act(Act::Silu).mul(&up).matmul(&blk.w2)]
            });
            [mid.add(
                &mlp.rms_norm(&blk.ffn_norm2, c.norm_eps)
                    .mul_vector(&gate_mlp),
            )]
        });
        x = next_x;
    }

    let img_out = match c.layers {
        0 => x.slice(0, COND_ROWS, IMG_ROWS),
        _ => x,
    };
    let f_scale = Vector::of(mod_all.slice(0, c.layers * 4 * h, h));
    let normed = img_out.center().rms(1e-6);
    let velocity = normed
        .mul_vector(&f_scale)
        .add(&normed)
        .matmul(&w.final_linear)
        .add_vector(&w.final_linear_bias);
    m.finish([(Role::Logits, &velocity)])
}
