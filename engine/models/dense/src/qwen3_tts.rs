//! Qwen3-TTS 12Hz Dual-AR Talker and Code Predictor step graphs.

use crate::decoder::{HeadNorm, Layer, Mlp};
use serde_json::json;
use std::collections::BTreeMap;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{Attend, Dense, Stack, Swiglu, part, port};
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{
    Composite, DType, Dim, DimName, Embed, EntryKind, Graph, Kept, Linear, Mask, Model, Norm,
    Pairs, PathSeg, Role, Size, Tensor, TensorType, Vector, Weights, declare,
};

const TALKER_HIDDEN: DimName = DimName::named("TalkerHidden");
const PROJ_CHUNK: u64 = 128;

/// Special text and codec token IDs for Qwen3-TTS generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialTokens {
    pub im_start: u32,
    pub im_end: u32,
    pub assistant: u32,
    pub tts_bos: u32,
    pub tts_eos: u32,
    pub tts_pad: u32,
    pub codec_pad: u32,
    pub codec_bos: u32,
    pub codec_eos: u32,
    pub codec_think: u32,
    pub codec_nothink: u32,
    pub codec_think_bos: u32,
    pub codec_think_eos: u32,
}

impl Default for SpecialTokens {
    fn default() -> Self {
        Self {
            im_start: 151_644,
            im_end: 151_645,
            assistant: 77_091,
            tts_bos: 151_672,
            tts_eos: 151_673,
            tts_pad: 151_671,
            codec_pad: 2148,
            codec_bos: 2149,
            codec_eos: 2150,
            codec_think: 2154,
            codec_nothink: 2155,
            codec_think_bos: 2156,
            codec_think_eos: 2157,
        }
    }
}

/// Default 10-language codec token map for `Qwen3-TTS-12Hz-1.7B-Base`.
pub(crate) fn default_languages() -> BTreeMap<String, u32> {
    [
        ("chinese", 2055),
        ("english", 2050),
        ("french", 2061),
        ("german", 2053),
        ("italian", 2070),
        ("japanese", 2058),
        ("korean", 2064),
        ("portuguese", 2071),
        ("russian", 2069),
        ("spanish", 2054),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

/// Qwen3-TTS Talker backbone configuration.
#[derive(Clone, Debug)]
pub struct TalkerConfig {
    pub stack: Stack,
    pub kv_heads: u64,
    pub rope_theta: f32,
    pub eps: f32,
    pub num_code_groups: u64,
    pub text_vocab: u64,
    pub text_hidden: u64,
    pub languages: BTreeMap<String, u32>,
    pub special: SpecialTokens,
}

impl TalkerConfig {
    /// Reads Talker settings from `config.json`.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let top = At::top();
        let at = top.child("talker_config");
        k.fix(&at, HIDDEN_ACT.name, json!("silu"));
        k.fix(&at, ATTENTION_BIAS.name, json!(false));
        let vocab = k.read(&at, VOCAB);
        let hidden = k.read(&at, HIDDEN);
        let layers = k.read(&at, LAYERS);
        let heads = k.read(&at, HEADS);
        let head_dim = k.read_or(&at, HEAD_DIM, hidden.checked_div(heads).unwrap_or(0));
        let ffn = k.read(&at, FFN);
        let kv_heads = k.read(&at, KV_HEADS);
        let d = SpecialTokens::default();
        let special = SpecialTokens {
            im_start: k.read_or(&top, "im_start_token_id", d.im_start),
            im_end: k.read_or(&top, "im_end_token_id", d.im_end),
            assistant: k.read_or(&top, "assistant_token_id", d.assistant),
            tts_bos: k.read_or(&top, "tts_bos_token_id", d.tts_bos),
            tts_eos: k.read_or(&top, "tts_eos_token_id", d.tts_eos),
            tts_pad: k.read_or(&top, "tts_pad_token_id", d.tts_pad),
            codec_pad: k.read_or(&at, "codec_pad_id", d.codec_pad),
            codec_bos: k.read_or(&at, "codec_bos_id", d.codec_bos),
            codec_eos: k.read_or(&at, "codec_eos_token_id", d.codec_eos),
            codec_think: k.read_or(&at, "codec_think_id", d.codec_think),
            codec_nothink: k.read_or(&at, "codec_nothink_id", d.codec_nothink),
            codec_think_bos: k.read_or(&at, "codec_think_bos_id", d.codec_think_bos),
            codec_think_eos: k.read_or(&at, "codec_think_eos_id", d.codec_think_eos),
        };
        let languages = k.read_or(&at, "codec_language_id", default_languages());
        Self {
            stack: Stack::sized(
                [vocab, hidden, layers, heads, head_dim, ffn],
                max_seqs,
                max_context,
            ),
            kv_heads,
            rope_theta: k.read_or(&at, ROPE_THETA, 1e6),
            eps: k.read_or(&at, EPS, 1e-6),
            num_code_groups: k.read_or(&at, "num_code_groups", 16),
            text_vocab: k.read_or(&at, "text_vocab_size", 151_936),
            text_hidden: k.read_or(&at, "text_hidden_size", hidden),
            languages,
            special,
        }
    }

    /// Suppressed token band `[vocab - 1024, vocab)` excluding `codec_eos`.
    pub fn suppress_range(&self) -> (usize, usize) {
        let vocab = self.stack.vocab as usize;
        (vocab.saturating_sub(1024), vocab)
    }
}

/// Qwen3-TTS 5-layer Code Predictor configuration.
#[derive(Clone, Copy, Debug)]
pub struct CodePredictorConfig {
    pub hidden: u64,
    pub talker_hidden: u64,
    pub intermediate: u64,
    pub layers: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub vocab: u64,
    pub groups: u64,
    pub rope_theta: f32,
    pub eps: f32,
}

impl CodePredictorConfig {
    /// Reads Code Predictor settings from `talker_config.code_predictor_config`.
    pub fn read(k: &mut Keys, talker_hidden: u64, num_code_groups: u64) -> Self {
        let at = At::top()
            .child("talker_config")
            .child("code_predictor_config");
        k.fix(&at, HIDDEN_ACT.name, json!("silu"));
        k.fix(&at, ATTENTION_BIAS.name, json!(false));
        let hidden = k.read(&at, HIDDEN);
        let heads = k.read(&at, HEADS);
        let head_dim = k.read_or(&at, HEAD_DIM, hidden.checked_div(heads).unwrap_or(0));
        let code_groups = k.read_or(&at, "num_code_groups", num_code_groups);
        Self {
            hidden,
            talker_hidden,
            intermediate: k.read(&at, FFN),
            layers: k.read(&at, LAYERS),
            heads,
            kv_heads: k.read(&at, KV_HEADS),
            head_dim,
            vocab: k.read_or(&at, VOCAB, 2048),
            groups: code_groups.saturating_sub(1),
            rope_theta: k.read_or(&at, ROPE_THETA, 1e6),
            eps: k.read_or(&at, EPS, 1e-6),
        }
    }

    /// True when input embeddings must project from `talker_hidden` to `hidden`.
    pub fn needs_proj(&self) -> bool {
        self.talker_hidden != self.hidden
    }

    /// Maximum sequence length per frame (`past_hidden` + `num_code_groups`).
    pub fn max_steps(&self) -> u64 {
        self.groups + 2
    }
}

/// Complete `Qwen3TTSForConditionalGeneration` configuration.
#[derive(Clone, Debug)]
pub struct Config {
    pub talker: TalkerConfig,
    pub code_predictor: CodePredictorConfig,
    pub speaker_enc_dim: u64,
    pub speaker_sample_rate: u32,
}

impl Config {
    /// Reads full Qwen3-TTS config from Hugging Face `config.json`.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let talker = TalkerConfig::read(k, max_seqs, max_context);
        let code_predictor =
            CodePredictorConfig::read(k, talker.stack.hidden, talker.num_code_groups);
        let spk = At::top().child("speaker_encoder_config");
        Self {
            speaker_enc_dim: k.read_or(&spk, "enc_dim", talker.stack.hidden),
            speaker_sample_rate: k.read_or(&spk, "sample_rate", 24_000u32),
            talker,
            code_predictor,
        }
    }

    /// Released `Qwen/Qwen3-TTS-12Hz-1.7B-Base` configuration.
    pub fn release_1b7(max_seqs: u64, max_context: u64) -> Self {
        Self {
            talker: TalkerConfig {
                stack: Stack::sized([3072, 2048, 28, 16, 128, 6144], max_seqs, max_context),
                kv_heads: 8,
                rope_theta: 1e6,
                eps: 1e-6,
                num_code_groups: 16,
                text_vocab: 151_936,
                text_hidden: 2048,
                languages: default_languages(),
                special: SpecialTokens::default(),
            },
            code_predictor: CodePredictorConfig {
                hidden: 1024,
                talker_hidden: 2048,
                intermediate: 3072,
                layers: 5,
                heads: 16,
                kv_heads: 8,
                head_dim: 128,
                vocab: 2048,
                groups: 15,
                rope_theta: 1e6,
                eps: 1e-6,
            },
            speaker_enc_dim: 2048,
            speaker_sample_rate: 24_000,
        }
    }

    /// Tiny two-layer config for unit tests.
    pub fn small() -> Self {
        Self {
            talker: TalkerConfig {
                stack: Stack::sized([64, 32, 2, 4, 8, 64], 2, 32),
                kv_heads: 2,
                rope_theta: 1e4,
                eps: 1e-6,
                num_code_groups: 4,
                text_vocab: 128,
                text_hidden: 32,
                languages: default_languages(),
                special: SpecialTokens {
                    codec_pad: 48,
                    codec_bos: 49,
                    codec_eos: 50,
                    codec_think: 54,
                    codec_nothink: 55,
                    codec_think_bos: 56,
                    codec_think_eos: 57,
                    ..SpecialTokens::default()
                },
            },
            code_predictor: CodePredictorConfig {
                hidden: 16,
                talker_hidden: 32,
                intermediate: 32,
                layers: 2,
                heads: 4,
                kv_heads: 2,
                head_dim: 8,
                vocab: 32,
                groups: 3,
                rope_theta: 1e4,
                eps: 1e-6,
            },
            speaker_enc_dim: 32,
            speaker_sample_rate: 24_000,
        }
    }
}

/// Optional Talker-to-Code-Predictor hidden projection.
trait InputProj: Weights {
    fn apply(&self, x: Tensor) -> Tensor;
}

#[derive(Weights)]
struct MtpProj {
    #[shape(TALKER_HIDDEN, Hidden)]
    weight: Linear,
    #[shape(Hidden)]
    bias: Vector,
}

impl InputProj for MtpProj {
    fn apply(&self, x: Tensor) -> Tensor {
        x.matmul(&self.weight).add_vector(&self.bias)
    }
}

impl InputProj for () {
    fn apply(&self, x: Tensor) -> Tensor {
        x
    }
}

#[derive(Weights)]
struct TalkerWeights<D: Dense = Linear> {
    #[shape(Layers)]
    layers: Vec<Layer<Norm, Swiglu<D>, D, ()>>,
    #[shape(Hidden)]
    norm: Norm,
    #[shape(Vocab, Hidden)]
    head: Embed,
}

#[derive(Weights)]
struct CodePredictorCore<P: InputProj, D: Dense = Linear> {
    proj: P,
    #[shape(Layers)]
    layers: Vec<Layer<Norm, Swiglu<D>, D, ()>>,
    #[shape(Hidden)]
    norm: Norm,
}

/// Runs Qwen3 GQA layers with kept KV caches.
fn run_qwen3_layers<D: Dense>(
    m: &Model,
    layers: &[Layer<Norm, Swiglu<D>, D, ()>],
    kept: &[[Kept; 2]],
    mut x: Tensor,
    by: [&Tensor; 2],
    (head_dim, rope_theta, eps): (u64, f32, f32),
) -> Tensor {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let [slots, pos] = by;
    for (i, l) in layers.iter().enumerate() {
        let [out] = m.composite(Composite::Layer, || {
            let h = x.rms_norm(&l.ln1, eps);
            let [attn] = m.composite(Composite::Attention, || {
                let shape = [Heads.into(), KvHeads.into(), HeadDim.into()];
                let heads = Attend::new(&l.o, vec![Rows.into()], shape).rotary(
                    pos,
                    rope_theta,
                    Pairs::Halves,
                );
                let (ql, kl, vl) = (l.q.apply(&h), l.k.apply(&h), l.v.apply(&h));
                let q = heads.rotate(l.q_norm.apply(heads.split(ql, Heads, HeadDim), eps));
                let k = heads.rotate(l.k_norm.apply(heads.split(kl, KvHeads, HeadDim), eps));
                let v = heads.split(vl, KvHeads, HeadDim);
                let [keys, vals] = &kept[i];
                let (k, v) = (k.append(keys, [slots, pos]), v.append(vals, [slots, pos]));
                let ctx = m.attend_rows(Mask::Causal, scale, [&q, &k, &v], [slots, pos], None);
                [heads.merge(ctx)]
            });
            let x = attn.add(&x);
            let h = x.rms_norm(&l.ln2, eps);
            let [mlp] = m.composite(Composite::Mlp, || [l.mlp.apply(m, &h)]);
            [mlp.add(&x)]
        });
        x = out;
    }
    x
}

/// Allocates KV caches, runs Qwen3 layers, and applies norm.
fn run_normed_stack<D: Dense>(
    m: &Model,
    layers: &[Layer<Norm, Swiglu<D>, D, ()>],
    norm: &Norm,
    x: Tensor,
    by: [&Tensor; 2],
    params: (u64, f32, f32),
) -> Tensor {
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let kept: Vec<[Kept; 2]> = layers
        .iter()
        .map(|_| [m.kept(kv_ty.clone()), m.kept(kv_ty.clone())])
        .collect();
    run_qwen3_layers(m, layers, &kept, x, by, params).rms_norm(norm, params.2)
}

/// Talker step graph: embeddings in, hidden taps and logits out.
pub fn talker_stepper(c: &TalkerConfig) -> Graph {
    let mut dims = c.stack.dims(&[(KvHeads, c.kv_heads)]);
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let w: TalkerWeights = declare(&m);
    let ports = [
        port(Role::Ple, [Rows, Hidden], DType::F32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
    ];
    let [ple, pos, slots] = m.entry(EntryKind::Step, ports);
    let [hidden, logits] = m.composite(Composite::Model, || {
        let h = run_normed_stack(
            &m,
            &w.layers,
            &w.norm,
            ple,
            [&slots, &pos],
            (c.stack.head_dim, c.rope_theta, c.eps),
        );
        let logits = h.unembed(&w.head);
        [h, logits]
    });
    m.finish([(Role::Taps, &hidden), (Role::Logits, &logits)])
}

/// Multi-entry Code Predictor graph with per-group embeddings and heads.
pub fn code_predictor_stepper(c: &CodePredictorConfig, max_seqs: u64, max_context: u64) -> Graph {
    if c.needs_proj() {
        code_predictor_inner::<MtpProj>(c, max_seqs, max_context)
    } else {
        code_predictor_inner::<()>(c, max_seqs, max_context)
    }
}

fn code_predictor_inner<P: InputProj>(
    c: &CodePredictorConfig,
    max_seqs: u64,
    max_context: u64,
) -> Graph {
    assert!(c.groups >= 1, "code predictor requires at least one group");
    let groups = c.groups as usize;
    let ctx = max_context.max(c.max_steps());
    let max_rows = if c.needs_proj() {
        ctx.max(PROJ_CHUNK).max(max_seqs * 2)
    } else {
        ctx.max(max_seqs * 2)
    };
    let mut dims = vec![
        Dim::fixed(Vocab, c.vocab),
        Dim::fixed(Hidden, c.hidden),
        Dim::fixed(Layers, c.layers),
        Dim::fixed(Heads, c.heads),
        Dim::fixed(KvHeads, c.kv_heads),
        Dim::fixed(HeadDim, c.head_dim),
        Dim::fixed(Ffn, c.intermediate),
        Dim::bounded(Seqs, max_seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, max_rows),
    ];
    let in_dim = if c.needs_proj() {
        dims.push(Dim::fixed(TALKER_HIDDEN, c.talker_hidden));
        TALKER_HIDDEN
    } else {
        Hidden
    };
    let m = Model::new(dims);
    let w: CodePredictorCore<P> = declare(&m);
    let mut cp_embs: Vec<Embed> = Vec::with_capacity(groups.saturating_sub(1));
    for g in 0..groups.saturating_sub(1) {
        let mut path = vec![PathSeg::Field("cp_embs".into())];
        cp_embs.push(part(
            &m,
            &mut path,
            &g.to_string(),
            &[Vocab.into(), Hidden.into()],
        ));
    }
    let mut lm_heads: Vec<Embed> = Vec::with_capacity(groups);
    for g in 0..groups {
        let mut path = vec![PathSeg::Field("lm_heads".into())];
        lm_heads.push(part(
            &m,
            &mut path,
            &g.to_string(),
            &[Vocab.into(), Hidden.into()],
        ));
    }
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let kept: Vec<[Kept; 2]> = w
        .layers
        .iter()
        .map(|_| [m.kept(kv_ty.clone()), m.kept(kv_ty.clone())])
        .collect();
    let params = (c.head_dim, c.rope_theta, c.eps);

    // Entry 0: binds all weights and KV caches for `StepRunner::open`.
    let bind_ports = [
        port(Role::Ple, [Rows, in_dim], DType::F32),
        port(Role::Tokens, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
    ];
    let [b_ple, b_tok, b_pos, b_sl] = m.entry(EntryKind::Step, bind_ports);
    let mut b_x = w.proj.apply(b_ple);
    for emb in &cp_embs {
        b_x = b_x.add(&m.embed(&b_tok, emb));
    }
    let b_h = run_qwen3_layers(&m, &w.layers, &kept, b_x, [&b_sl, &b_pos], params)
        .rms_norm(&w.norm, c.eps);
    let b_logits: Vec<Tensor> = lm_heads.iter().map(|head| b_h.unembed(head)).collect();
    let b_outs: Vec<(Role, &Tensor)> = b_logits.iter().map(|l| (Role::Logits, l)).collect();
    let _ = m.finish_many(&b_outs);

    // Entry 1: group 0 gathering odd rows for head 0.
    let step0_ports = [
        port(Role::Ple, [Rows, in_dim], DType::F32),
        port(Role::Picks, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
    ];
    let [s0_ple, s0_out_ids, s0_pos, s0_sl] = m.entry(EntryKind::Step, step0_ports);
    let [logits0] = m.composite(Composite::Model, || {
        let h = run_qwen3_layers(
            &m,
            &w.layers,
            &kept,
            w.proj.apply(s0_ple),
            [&s0_sl, &s0_pos],
            params,
        )
        .rms_norm(&w.norm, c.eps);
        [h.gather(&s0_out_ids).unembed(&lm_heads[0])]
    });
    if groups == 1 && !c.needs_proj() {
        return m.finish([(Role::Logits, &logits0)]);
    }
    let _ = m.finish([(Role::Logits, &logits0)]);

    // Entries `2..=groups`: steps `g = 1..groups` taking device-sampled `code` directly.
    let mut graph = None;
    for g in 1..groups {
        let ports = [
            port(Role::Tokens, [Rows], DType::U32),
            port(Role::Positions, [Rows], DType::U32),
            port(Role::Slots, [Rows], DType::U32),
        ];
        let [code, pos, slots] = m.entry(EntryKind::Step, ports);
        let [logits] = m.composite(Composite::Model, || {
            let x = m.embed(&code, &cp_embs[g - 1]);
            let h = run_qwen3_layers(&m, &w.layers, &kept, x, [&slots, &pos], params)
                .rms_norm(&w.norm, c.eps);
            [h.unembed(&lm_heads[g])]
        });
        if g + 1 < groups || c.needs_proj() {
            let _ = m.finish([(Role::Logits, &logits)]);
        } else {
            graph = Some(m.finish([(Role::Logits, &logits)]));
        }
    }

    if c.needs_proj() {
        // Standalone `Forward` entry to pre-project `cp_embs` once at open time.
        let [x] = m.entry(
            EntryKind::Forward,
            [port(Role::Ple, [Rows, TALKER_HIDDEN], DType::F32)],
        );
        let y = w.proj.apply(x);
        return m.finish([(Role::Taps, &y)]);
    }
    graph.expect("finished last group entry")
}
