//! Fish Audio Drama-3 (`fish_omni`): hybrid GDN/GQA MoE backbone.

use crate::qwen4_exp::MoeOf;
use crate::qwen35::{
    self, DeltaNet, Full, GDN_HIST, KEY_DIM, KEY_HEADS, Mixing, Recurrent, VALUE_DIM, VALUE_HEADS,
    WINDOW, kept_linear, mixing, norm, rope_or, rotary,
};
use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{
    CodedExperts, ExpertSet, NOPE, PlainExperts, ROPE, Stack, Steps, TapSink, part, port,
    rows as kept_rows, step_ports_vis,
};
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{
    Composite, DType, Dim, DimName, Embed, EntryKind, Graph, Kept, Model, PathSeg, Role, Tensor,
    TensorType, Vector, pick, tokens,
};

const SHARED_FFN: DimName = DimName::named("SharedFfn");
const TTS_HEAD: DimName = DimName::named("TtsHead");

/// Special token IDs for Drama-3 speech synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialTokens {
    pub eos: u32,
    pub pad: u32,
    pub audio_pad: u32,
    pub semantic_start: u32,
    pub semantic_end: u32,
}

impl Default for SpecialTokens {
    fn default() -> Self {
        Self {
            eos: 248_046,
            pad: 248_044,
            audio_pad: 248_076,
            semantic_start: 248_099,
            semantic_end: 252_194,
        }
    }
}

impl SpecialTokens {
    /// Sorted legal main-head candidate token IDs: EOS plus semantic band.
    pub fn main_candidates(&self) -> Vec<u32> {
        let mut ids = Vec::with_capacity(self.main_candidate_count());
        ids.push(self.eos);
        ids.extend(self.semantic_start..=self.semantic_end);
        ids.sort_unstable();
        ids
    }

    /// Number of legal main-head candidate rows.
    pub fn main_candidate_count(&self) -> usize {
        1 + (self.semantic_end.saturating_sub(self.semantic_start) as usize) + 1
    }

    /// Padded row count for 16-aligned sliced `lm_head` kernels.
    pub fn main_head_rows(&self) -> u64 {
        self.main_candidate_count().next_multiple_of(16) as u64
    }

    /// True when `tok` falls inside the semantic codebook band.
    pub fn is_semantic(&self, tok: u32) -> bool {
        tok >= self.semantic_start && tok <= self.semantic_end
    }
}

/// Codebook-MTP Dual-AR audio decoder tower configuration.
#[derive(Clone, Copy, Debug)]
pub struct TowerConfig {
    pub shared_layers: u64,
    pub residual_layers: u64,
    pub num_codebooks: u64,
    pub vq_backbone_codebooks: u64,
    pub hidden: u64,
    pub intermediate: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub rotary: u64,
    pub rope_base: f32,
    pub eps: f32,
    pub vocab: u64,
    pub residual_vocab: u64,
    pub rotary_interleaved: bool,
}

impl Default for TowerConfig {
    fn default() -> Self {
        Self {
            shared_layers: 4,
            residual_layers: 9,
            num_codebooks: 10,
            vq_backbone_codebooks: 1,
            hidden: 2048,
            intermediate: 6144,
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            rotary: 64,
            rope_base: 1e7,
            eps: 1e-6,
            vocab: 4096,
            residual_vocab: 1024,
            rotary_interleaved: true,
        }
    }
}

impl TowerConfig {
    fn read(k: &mut Keys, hidden: u64) -> Self {
        let at = At::top().child("audio_decoder_config");
        let d = Self::default();
        k.fix(&at, "decoder_type", json!("codebook_mtp_shared"));
        k.fix(&at, "attention_output_gate", json!(true));
        k.fix(&at, "layernorm_zero_centered_gamma", json!(true));
        let num_codebooks = k.read_or(&at, "num_codebooks", d.num_codebooks);
        let head_dim = k.read_or(&at, "head_dim", d.head_dim);
        let rot_pct: f64 = k.read_or(&at, "rotary_percent", 0.25);
        let rotary = (head_dim as f64 * rot_pct).round() as u64;
        Self {
            shared_layers: k.read_or(&at, "shared_enrichment_layers", d.shared_layers),
            residual_layers: num_codebooks.saturating_sub(1),
            num_codebooks,
            vq_backbone_codebooks: k.read_or(&at, "vq_backbone_codebooks", d.vq_backbone_codebooks),
            hidden: k.read_or(&at, "dim", hidden),
            intermediate: k.read_or(&at, "intermediate_size", d.intermediate),
            heads: k.read_or(&at, "n_head", d.heads),
            kv_heads: k.read_or(&at, "n_local_heads", d.kv_heads),
            head_dim,
            rotary,
            rope_base: k.read_or(&at, "rope_base", d.rope_base),
            eps: k.read_or(&at, "norm_eps", d.eps),
            vocab: k.read_or(&at, "vocab_size", d.vocab),
            residual_vocab: d.residual_vocab,
            rotary_interleaved: k.read_or(&at, "rotary_interleaved", d.rotary_interleaved),
        }
    }
}

/// Fish Audio Drama-3 (`FishOmniModel`) configuration.
#[derive(Clone, Debug)]
pub struct Config {
    /// Its `ffn` is the routed expert intermediate width.
    pub stack: Stack,
    pub kv_heads: u64,
    pub rotary: u64,
    pub rope_theta: f32,
    pub eps: f32,
    pub linear: Recurrent,
    pub layers: Vec<Mixing>,
    pub experts: u64,
    pub top_k: u64,
    pub shared_ffn: u64,
    pub norm_topk_prob: bool,
    pub tied: bool,
    pub special: SpecialTokens,
    pub tower: TowerConfig,
}

impl Config {
    /// Reads Drama-3 configuration from Hugging Face `config.json`.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let top = At::top();
        let at = At::text_or_top();
        for (key, want) in [
            (HIDDEN_ACT.name, json!("silu")),
            ("layernorm_zero_centered_gamma", json!(true)),
            ("attn_output_gate", json!(true)),
            ("use_qk_norm", json!(true)),
            ("rotary_interleaved", json!(false)),
            ("shared_expert_gate", json!(true)),
        ] {
            k.fix(&at, key, want);
        }
        k.fix(&at.under(ROPE_PARAMETERS), ROPE_TYPE.name, json!("default"));
        let vocab = k.read(&at, VOCAB);
        let hidden = k.read(&at, HIDDEN);
        let layers = k.read(&at, LAYERS);
        let heads = k.read(&at, HEADS);
        let head_dim = k.read(&at, HEAD_DIM);
        let kv_heads = k.read(&at, KV_HEADS);
        let def_ffn: u64 = k.read_or(&at, FFN.name, 512);
        let ffn = k.read_or(&at, "moe_intermediate_size", def_ffn);
        let shared_ffn = k.read_or(&at, "shared_expert_intermediate_size", ffn);
        let d = SpecialTokens::default();
        let special = SpecialTokens {
            eos: k.read_or(&top, "eos_token_id", d.eos),
            pad: k.read_or(&top, "pad_token_id", d.pad),
            audio_pad: k.read_or(&top, "audio_pad_token_id", d.audio_pad),
            semantic_start: k.read_or(&top, "semantic_start_token_id", d.semantic_start),
            semantic_end: k.read_or(&top, "semantic_end_token_id", d.semantic_end),
        };
        let tower = TowerConfig::read(k, hidden);
        Self {
            stack: Stack::sized(
                [vocab, hidden, layers, heads, head_dim, ffn],
                max_seqs,
                max_context,
            ),
            kv_heads,
            rotary: rotary(k, head_dim),
            rope_theta: rope_or(k, ROPE_THETA, 1e7),
            eps: k.read_or(&at, EPS, 1e-6),
            linear: Recurrent::read(k, &at),
            layers: mixing(k, layers),
            experts: k.read_or(&at, "num_experts", 256u64),
            top_k: k.read_or(&at, TOP_K, 8u64),
            shared_ffn,
            norm_topk_prob: k.read_or(&at, "norm_topk_prob", true),
            tied: k.read_or(&at, TIED, false),
            special,
            tower,
        }
    }

    /// Released Drama-3 (`fishaudio/drama-3`) 40-layer configuration.
    pub fn drama3(max_seqs: u64, max_context: u64) -> Self {
        let layers = (0..40)
            .map(|l| {
                if l % 4 == 3 {
                    Mixing::Full
                } else {
                    Mixing::Linear
                }
            })
            .collect();
        Self {
            stack: Stack::sized([252_288, 2048, 40, 16, 256, 512], max_seqs, max_context),
            kv_heads: 2,
            rotary: 64,
            rope_theta: 1e7,
            eps: 1e-6,
            linear: Recurrent {
                key_heads: 16,
                value_heads: 32,
                key_dim: 128,
                value_dim: 128,
                window: 4,
            },
            layers,
            experts: 256,
            top_k: 8,
            shared_ffn: 512,
            norm_topk_prob: true,
            tied: false,
            special: SpecialTokens::default(),
            tower: TowerConfig::default(),
        }
    }

    /// Tiny two-layer hybrid config for unit tests.
    pub fn small() -> Self {
        Self {
            stack: Stack::sized([64, 32, 2, 4, 16, 8], 4, 16),
            kv_heads: 2,
            rotary: 8,
            rope_theta: 1e4,
            eps: 1e-6,
            linear: Recurrent {
                key_heads: 2,
                value_heads: 4,
                key_dim: 8,
                value_dim: 8,
                window: 4,
            },
            layers: vec![Mixing::Linear, Mixing::Full],
            experts: 4,
            top_k: 2,
            shared_ffn: 8,
            norm_topk_prob: true,
            tied: false,
            special: SpecialTokens {
                eos: 1,
                pad: 0,
                audio_pad: 2,
                semantic_start: 16,
                semantic_end: 31,
            },
            tower: TowerConfig {
                shared_layers: 1,
                residual_layers: 2,
                num_codebooks: 3,
                vq_backbone_codebooks: 1,
                hidden: 32,
                intermediate: 64,
                heads: 4,
                kv_heads: 2,
                head_dim: 16,
                rotary: 8,
                rope_base: 1e4,
                eps: 1e-6,
                vocab: 16,
                residual_vocab: 16,
                rotary_interleaved: true,
            },
        }
    }

    fn as_qwen35(&self) -> qwen35::Config {
        qwen35::Config {
            stack: self.stack.clone(),
            kv_heads: self.kv_heads,
            rotary: self.rotary,
            rope_theta: self.rope_theta,
            eps: self.eps,
            linear: self.linear,
            layers: self.layers.clone(),
            tied: self.tied,
            mrope_section: [0, 0, 0],
            mrope_interleaved: false,
            multimodal: false,
        }
    }

    /// Dimension declarations for this backbone.
    pub fn dims(&self) -> Vec<Dim> {
        let (width, l) = (self.stack.head_dim, &self.linear);
        assert!(self.rotary <= width && self.rotary.is_multiple_of(2));
        let mut own = vec![
            (KvHeads, self.kv_heads),
            (KEY_HEADS, l.key_heads),
            (VALUE_HEADS, l.value_heads),
            (KEY_DIM, l.key_dim),
            (VALUE_DIM, l.value_dim),
            (WINDOW, l.window),
            (GDN_HIST, l.window.saturating_sub(1)),
            (Experts, self.experts),
            (TopK, self.top_k),
            (SHARED_FFN, self.shared_ffn),
        ];
        if self.rotary < width {
            own.extend([(ROPE, self.rotary), (NOPE, width - self.rotary)]);
        }
        self.stack.dims(&own)
    }
}

enum Mixer {
    Linear(Box<DeltaNet>),
    Full(Box<Full>),
}

struct Layer<E: ExpertSet> {
    ln1: Vector,
    mixer: Mixer,
    ln2: Vector,
    moe: MoeOf<E>,
}

struct Backbone<E: ExpertSet> {
    embed: Option<Embed>,
    layers: Vec<Layer<E>>,
    norm: Vector,
    head: Option<Embed>,
}

impl<E: ExpertSet> Backbone<E> {
    fn declare(m: &Model, c: &Config, host_embed: bool, head_dim: Option<DimName>) -> Self {
        let shape = [Vocab.into(), Hidden.into()];
        let embed = (!host_embed).then(|| part(m, &mut Vec::new(), "embed", &shape));
        let mut layers = Vec::with_capacity(c.layers.len());
        for (i, kind) in c.layers.iter().enumerate() {
            let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(i as u32)];
            let ln1 = part(m, &mut path, "ln1", &[Hidden.into()]);
            let mixer = match kind {
                Mixing::Linear => Mixer::Linear(Box::new(part(m, &mut path, "linear", &[]))),
                Mixing::Full => Mixer::Full(Box::new(part(m, &mut path, "attn", &[]))),
            };
            let ln2 = part(m, &mut path, "ln2", &[Hidden.into()]);
            let moe = part(m, &mut path, "moe", &[]);
            layers.push(Layer {
                ln1,
                mixer,
                ln2,
                moe,
            });
        }
        let norm = part(m, &mut Vec::new(), "norm", &[Hidden.into()]);
        let head = match head_dim {
            Some(d) => Some(part(m, &mut Vec::new(), "head", &[d.into(), Hidden.into()])),
            None if !c.tied => Some(part(m, &mut Vec::new(), "head", &shape)),
            None => None,
        };
        Self {
            embed,
            layers,
            norm,
            head,
        }
    }
}

enum LayerCache {
    Linear { conv: [Kept; 3], state: Kept },
    Full { k: Kept, v: Kept },
}

fn alloc_caches(m: &Model, layers: &[Mixing]) -> Vec<LayerCache> {
    let kv = || {
        m.kept(TensorType::new(
            kept_rows([KvHeads.into(), HeadDim.into()]),
            DType::F32,
        ))
    };
    layers
        .iter()
        .map(|kind| match kind {
            Mixing::Linear => {
                let (conv, state) = kept_linear(m);
                LayerCache::Linear { conv, state }
            }
            Mixing::Full => LayerCache::Full { k: kv(), v: kv() },
        })
        .collect()
}

fn hidden_from<E: ExpertSet>(
    m: &Model,
    c: &Config,
    w: &Backbone<E>,
    mut x: Tensor,
    positions: &Tensor,
    step: Option<(&Tensor, &[LayerCache])>,
    mut tap: impl FnMut(u64, &Tensor),
) -> Tensor {
    let q35 = c.as_qwen35();
    for (i, l) in w.layers.iter().enumerate() {
        let [out] = m.composite(Composite::Layer, || {
            let h = norm(&x, &l.ln1, c.eps);
            let mixed = match (&l.mixer, step.map(|(sl, cs)| (sl, &cs[i]))) {
                (
                    Mixer::Linear(net),
                    Some((
                        sl,
                        LayerCache::Linear {
                            conv: [q, k, v],
                            state,
                        },
                    )),
                ) => net.apply_step(m, &q35, &h, Some(([q, k, v], state, [sl, positions]))),
                (Mixer::Linear(net), None) => net.apply(m, &q35, &h),
                (Mixer::Full(a), Some((sl, LayerCache::Full { k, v }))) => {
                    let [o] = m.composite(Composite::Attention, || {
                        [a.apply_step(m, &q35, &h, positions, None, Some((k, v, sl)))]
                    });
                    o
                }
                (Mixer::Full(a), None) => {
                    let [o] = m.composite(Composite::Attention, || {
                        [a.apply_step(m, &q35, &h, positions, None, None)]
                    });
                    o
                }
                _ => unreachable!("layer cache matches mixer"),
            };
            let x = x.add(&mixed);
            let h = norm(&x, &l.ln2, c.eps);
            let [mlp] = m.composite(Composite::Moe, || [l.moe.apply(m, &h, c.norm_topk_prob)]);
            [x.add(&mlp)]
        });
        x = out;
        tap(i as u64 + 1, &x);
    }
    let h = norm(&x, &w.norm, c.eps);
    tap(w.layers.len() as u64 + 1, &h);
    h
}

/// Whole-sequence forward entry: tokens and positions in, logits out.
pub fn program<E: ExpertSet>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w = Backbone::<E>::declare(&m, c, false, None);
    let [tokens, positions] = tokens(&m);
    let [logits] = m.composite(Composite::Model, || {
        let x = m.embed(&tokens, w.embed.as_ref().expect("embed"));
        let h = hidden_from(&m, c, &w, x, &positions, None, |_, _| {});
        [h.unembed(w.head.as_ref().or(w.embed.as_ref()).expect("head"))]
    });
    m.finish([(Role::Logits, &logits)])
}

/// Whole-sequence forward entry with rotated EXLR8 experts.
pub fn program_rotated(c: &Config) -> Graph {
    program::<CodedExperts>(c)
}

/// Standard step entry with kept GDN and KV states.
pub fn stepper<E: ExpertSet>(c: &Config) -> Graph {
    stepper_of::<E>(c, false)
}

/// Standard step entry with rotated EXLR8 experts.
pub fn stepper_rotated(c: &Config) -> Graph {
    stepper_of::<CodedExperts>(c, false)
}

/// Standard step entry reading embeddings from host `Role::Ple`.
pub fn stepper_host_embed<E: ExpertSet>(c: &Config) -> Graph {
    assert!(!c.tied, "host embed requires untied head");
    stepper_of::<E>(c, true)
}

fn stepper_of<E: ExpertSet>(c: &Config, host_embed: bool) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.stack.max_context));
    let m = Model::new(dims);
    let w = Backbone::<E>::declare(&m, c, host_embed, None);
    let masked = c.stack.steps == Steps::Masked;
    let ple = host_embed.then(|| port(Role::Ple, [Rows, Hidden], DType::F32));
    let ([tokens, pos, slots], ple_in, _, allowed) = step_ports_vis(&m, masked, ple, false, true);
    let caches = alloc_caches(&m, &c.layers);
    let x = ple_in.unwrap_or_else(|| m.embed(&tokens, w.embed.as_ref().expect("embed")));
    let head = w.head.as_ref().or(w.embed.as_ref()).expect("head");
    if c.stack.taps.is_empty() {
        let [logits] = m.composite(Composite::Model, || {
            let h = hidden_from(&m, c, &w, x, &pos, Some((&slots, &caches)), |_, _| {});
            [h.unembed(head)]
        });
        pick(&m, &logits, allowed.as_ref(), None)
    } else {
        let [logits, tapped] = m.composite(Composite::Model, || {
            let mut sink = TapSink::new(&c.stack.taps);
            let h = hidden_from(&m, c, &w, x, &pos, Some((&slots, &caches)), |at, r| {
                sink.record(at, r)
            });
            [h.unembed(head), sink.join().expect("tap layers")]
        });
        pick(&m, &logits, allowed.as_ref(), Some(&tapped))
    }
}

/// TTS backbone step graph with host `Role::Ple` and sliced head.
pub fn tts_stepper<E: ExpertSet>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.stack.max_context));
    dims.push(Dim::fixed(TTS_HEAD, c.special.main_head_rows()));
    let m = Model::new(dims);
    let w = Backbone::<E>::declare(&m, c, true, Some(TTS_HEAD));
    let ports = [
        port(Role::Ple, [Rows, Hidden], DType::F32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
    ];
    let [x, pos, slots] = m.entry(EntryKind::Step, ports);
    let caches = alloc_caches(&m, &c.layers);
    let head = w.head.as_ref().expect("sliced tts head");
    let [h, logits] = m.composite(Composite::Model, || {
        let h = hidden_from(&m, c, &w, x, &pos, Some((&slots, &caches)), |_, _| {});
        let logits = h.unembed(head);
        [h, logits]
    });
    let _ = m.finish([(Role::Taps, &h), (Role::Logits, &logits)]);
    // Standalone sliced-head unembed for last-row prefill logits.
    let [h_in] = m.entry(
        EntryKind::Forward,
        [port(Role::Taps, [Rows, Hidden], DType::F32)],
    );
    let head_logits = h_in.unembed(head);
    m.finish([(Role::Logits, &head_logits)])
}

/// TTS backbone step graph with rotated EXLR8 experts.
pub fn tts_stepper_rotated(c: &Config) -> Graph {
    tts_stepper::<CodedExperts>(c)
}

/// Plain-expert backbone preset for model tooling.
pub type Moe = MoeOf<PlainExperts>;
/// Rotated EXLR8 backbone preset for model tooling.
pub type RotatedMoe = MoeOf<CodedExperts>;

tessera_models_core::model_preset!("drama3", small: || stepper::<PlainExperts>(&Config::small()));
