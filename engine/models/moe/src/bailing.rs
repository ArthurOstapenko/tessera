//! Ling (`bailing_hybrid`): KDA and gated MLA layers, group-routed MoE.

use crate::glm53f::clamped_swiglu;
use crate::kda;
use crate::mla::{self, Attention, DENSE_FFN, DENSE_LAYERS, MOE_LAYERS, MoeOf};
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{
    CodedExperts, ExpertSet, NormGate, PlainExperts, Stack, Steps, Swiglu, TapSink, cat, port, rows,
};
use tessera_trace::DimName::*;
use tessera_trace::hf::{EPS, HEADS, HIDDEN, LAYERS, TOP_K, VOCAB};
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear, Model,
    Norm, Role, Size, Taps, Tensor, TensorType, Vector, Weights, pick, step_ports_with, tokens,
};

const WINDOW: DimName = DimName::named("Window");
const KDA_HIST: DimName = DimName::named("KdaHist");
const KDA_LAYERS: DimName = DimName::named("KdaLayers");
const MLA_LAYERS: DimName = DimName::named("MlaLayers");

/// Token mixer kind per layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixing {
    Kda,
    Mla,
}

#[derive(Clone)]
pub struct Config {
    /// Compressed sparse attention on MLA layers.
    pub index: Option<crate::bailing_csa::Config>,
    /// Sizes the MLA layers and the MoE share.
    pub base: mla::Config,
    pub layers: Vec<Mixing>,
    pub conv_window: u64,
    pub gate_lower_bound: f32,
    /// Per layer clamp on routed experts.
    pub limits: Vec<Option<f32>>,
    /// Per layer clamp on the shared expert.
    pub shared_limits: Vec<Option<f32>>,
}

/// MLA each `every`-th layer and on the tail.
pub(crate) fn schedule(layers: u64, every: u64) -> Vec<Mixing> {
    let tail = layers / every * every;
    let mut kinds = Vec::with_capacity(layers as usize);
    for l in 0..layers {
        if (l + 1).is_multiple_of(every) || l >= tail {
            kinds.push(Mixing::Mla);
        } else {
            kinds.push(Mixing::Kda);
        }
    }
    kinds
}

fn limits(raw: &[f32]) -> Vec<Option<f32>> {
    raw.iter().map(|&l| (l > 0.0).then_some(l)).collect()
}

impl Config {
    /// Parses a Ling `config.json`, nested `text_config` or flat.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let at = At::text_or_top();
        for (name, want) in [
            ("score_function", serde_json::json!("sigmoid")),
            ("gated_attention_proj_granularity_type", "head_wise".into()),
            ("no_kda_lora", true.into()),
            ("group_norm_size", 1.into()),
            ("use_mla_nope", false.into()),
            ("moe_router_enable_expert_bias", true.into()),
            ("norm_topk_prob", true.into()),
            ("kda_safe_gate", true.into()),
            ("linear_silu", true.into()),
        ] {
            k.fix(&at, name, want);
        }
        k.fix(&at, "tie_word_embeddings", false.into());
        k.fix(&at, "rope_scaling", serde_json::Value::Null);
        k.fix(&at, "rope_interleave", true.into());
        k.fix(&at, "num_shared_experts", 1.into());
        let layers: u64 = k.read(&at, LAYERS);
        let heads: u64 = k.read(&at, HEADS);
        let head_dim: u64 = k.read(&at, "head_dim");
        let v_head_dim: u64 = k.read(&at, "v_head_dim");
        let ffn: u64 = k.read(&at, "moe_intermediate_size");
        let shared_ffn: u64 = k.read(&at, "moe_shared_expert_intermediate_size");
        if head_dim != v_head_dim {
            k.misfit("head_dim", format!("KDA and MLA share {v_head_dim}"));
        }
        if shared_ffn != ffn {
            k.misfit(
                "moe_shared_expert_intermediate_size",
                format!("must be {ffn}"),
            );
        }
        let dense_layers: u64 = k.read(&at, "first_k_dense_replace");
        if dense_layers > layers {
            let why = format!("exceeds num_hidden_layers {layers}");
            k.misfit("first_k_dense_replace", why);
        }
        let sizes = [
            k.read(&at, VOCAB),
            k.read(&at, HIDDEN),
            layers,
            heads,
            v_head_dim,
            ffn,
        ];
        let base = mla::Config {
            stack: Stack::sized(sizes, max_seqs, max_context),
            dense_layers,
            nope: k.read(&at, "qk_nope_head_dim"),
            rope: k.read(&at, "qk_rope_head_dim"),
            rope_theta: k.read(&at, "rope_theta"),
            rope_scale: None,
            q_latent: k.read(&at, "q_lora_rank"),
            latent: k.read(&at, "kv_lora_rank"),
            dense_ffn: k.read(&at, "intermediate_size"),
            experts: k.read(&at, "num_experts"),
            top_k: k.read(&at, TOP_K),
            groups: k.read(&at, "n_group"),
            keep_groups: k.read(&at, "topk_group"),
            route_scale: k.read(&at, "routed_scaling_factor"),
            index: None,
            eps: k.read(&at, EPS),
            multimodal: false,
            mrope: None,
            tree_verify: false,
            looped: None,
        };
        let raw: serde_json::Value = k.read(&at, "layer_group_size");
        let mixing = match raw {
            serde_json::Value::Number(n) if n.as_u64().is_some_and(|v| v > 0) => {
                schedule(layers, n.as_u64().expect("positive integer"))
            }
            serde_json::Value::Array(items) => {
                if items.len() != layers as usize {
                    k.misfit("layer_group_size", format!("needs {layers} entries"));
                }
                items
                    .into_iter()
                    .map(|v| match v.as_u64() {
                        Some(0) => Mixing::Mla,
                        Some(1) => Mixing::Kda,
                        _ => {
                            k.misfit("layer_group_size", "entries must be 0 or 1");
                            Mixing::Mla
                        }
                    })
                    .collect()
            }
            _ => {
                k.misfit(
                    "layer_group_size",
                    "needs a positive integer or an array of 0 and 1",
                );
                Vec::new()
            }
        };
        let index = crate::bailing_csa::Config::read(k, &at, base.rope);
        let routed: Vec<f32> = k.read(&at, "expert_swiglu_limit_list");
        let shared: Vec<f32> = k.read(&at, "share_expert_swiglu_limit_list");
        for (name, list) in [
            ("expert_swiglu_limit_list", &routed),
            ("share_expert_swiglu_limit_list", &shared),
        ] {
            if list.len() != layers as usize {
                k.misfit(name, format!("needs {layers} entries"));
            }
        }
        Self {
            base,
            index,
            layers: mixing,
            conv_window: k.read(&at, "short_conv_kernel_size"),
            gate_lower_bound: k.read(&at, "kda_lower_bound"),
            limits: limits(&routed),
            shared_limits: limits(&shared),
        }
    }

    /// Ling-3.2-Flash at its released sizes.
    pub fn ling32_flash(max_seqs: u64, max_context: u64) -> Self {
        let sizes = [157_184, 4096, 72, 64, 128, 1280];
        let clamp = |l| (l >= 64).then_some(10.0);
        Self {
            index: None,
            base: mla::Config {
                stack: Stack::sized(sizes, max_seqs, max_context),
                dense_layers: 4,
                nope: 128,
                rope: 64,
                rope_theta: 6e6,
                rope_scale: None,
                q_latent: 1536,
                latent: 512,
                dense_ffn: 10_240,
                experts: 512,
                top_k: 8,
                groups: 8,
                keep_groups: 4,
                route_scale: 2.5,
                index: None,
                eps: 1e-6,
                multimodal: false,
                mrope: None,
                tree_verify: false,
                looped: None,
            },
            layers: schedule(72, 8),
            conv_window: 4,
            gate_lower_bound: -5.0,
            limits: (0..72).map(clamp).collect(),
            shared_limits: (0..72).map(clamp).collect(),
        }
    }

    /// Ling-3.3-Flash text model at its released sizes.
    pub fn ling33_flash(max_seqs: u64, max_context: u64) -> Self {
        let mut c = Self::ling32_flash(max_seqs, max_context);
        c.base.rope_theta = 20_000_000.0;
        c.index = Some(crate::bailing_csa::Config {
            heads: 32,
            dim: 128,
            ratio: 4,
            budget: 512,
            eps: 1e-6,
        });
        c
    }

    /// Small compressed-attention model for tracing and parity tests.
    pub fn small_csa() -> Self {
        let mut c = Self::small();
        c.index = Some(crate::bailing_csa::Config {
            heads: 2,
            dim: 16,
            ratio: 4,
            budget: 2,
            eps: 1e-6,
        });
        c.base.rope_theta = 20_000_000.0;
        c
    }

    /// Four layers: both mixers, dense MLP, plain and clamped MoE.
    pub fn small() -> Self {
        let full = Self::ling32_flash(4, 16);
        Self {
            base: mla::Config {
                // Unequal `head_dim < nope + rope`, as released.
                stack: Stack::sized([64, 128, 4, 2, 16, 128], 4, 16),
                dense_layers: 1,
                nope: 16,
                rope: 8,
                q_latent: 32,
                latent: 32,
                dense_ffn: 64,
                experts: 8,
                top_k: 2,
                groups: 4,
                keep_groups: 2,
                ..full.base
            },
            layers: schedule(4, 2),
            limits: vec![None, None, None, Some(10.0)],
            shared_limits: vec![None, None, Some(10.0), Some(10.0)],
            ..full
        }
    }

    /// Index of layer `l` among the layers of its kind.
    pub fn slot(&self, l: usize) -> usize {
        let kind = self.layers[l];
        self.layers[..l].iter().filter(|&&k| k == kind).count()
    }

    fn count(&self, kind: Mixing) -> u64 {
        self.layers.iter().filter(|&&k| k == kind).count() as u64
    }

    pub fn dims(&self) -> Vec<Dim> {
        let mut dims = self.base.dims_with(&[
            (WINDOW, self.conv_window),
            (KDA_HIST, self.conv_window.saturating_sub(1)),
            (KDA_LAYERS, self.count(Mixing::Kda)),
            (crate::bailing_csa::GATED_LAYERS, self.count(Mixing::Mla)),
            (
                MLA_LAYERS,
                if self.index.is_none() {
                    self.count(Mixing::Mla)
                } else {
                    0
                },
            ),
            (
                crate::bailing_csa::CSA_LAYERS,
                if self.index.is_some() {
                    self.count(Mixing::Mla)
                } else {
                    0
                },
            ),
        ]);
        crate::bailing_csa::dims(&mut dims, self.index.as_ref());
        dims
    }
}

/// KDA with a full-rank decay projection.
#[derive(Weights)]
struct Kda {
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Heads * HeadDim)]
    pub q: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    pub k: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    pub v: Linear,
    #[shape(Heads * HeadDim, WINDOW)]
    pub conv_q: Taps,
    #[shape(Heads * HeadDim, WINDOW)]
    pub conv_k: Taps,
    #[shape(Heads * HeadDim, WINDOW)]
    pub conv_v: Taps,
    #[shape(Hidden, Heads * HeadDim)]
    pub f: Linear,
    #[shape(Heads * HeadDim)]
    pub dt_bias: Vector,
    #[shape(Heads)]
    pub a_log: Vector,
    #[shape(Hidden, Heads)]
    pub b: Linear,
    #[shape(Hidden, Heads * HeadDim)]
    pub g: Linear,
    #[shape(HeadDim)]
    pub o_norm: Norm,
    #[shape(Heads * HeadDim, Hidden)]
    pub o: Linear,
}

/// Full Ling weights.
#[derive(Weights)]
struct Bailing<E: ExpertSet> {
    #[shape(Vocab, Hidden)]
    pub embed: Embed,
    #[shape(KDA_LAYERS)]
    pub kda: Vec<Kda>,
    /// The MLA layers, with `norm` as their input norm.
    #[shape(MLA_LAYERS)]
    pub mla: Vec<Attention>,
    #[shape(crate::bailing_csa::CSA_LAYERS)]
    pub csa: Vec<crate::bailing_csa::Attention>,
    /// One sigmoid gate per head, for each MLA layer.
    #[shape(crate::bailing_csa::GATED_LAYERS, Hidden, Heads)]
    pub gate: Vec<Linear>,
    #[shape(Layers, Hidden)]
    pub mlp_norm: Vec<Norm>,
    #[shape(DENSE_LAYERS, Hidden, DENSE_FFN)]
    pub dense: Vec<Swiglu>,
    #[shape(MOE_LAYERS)]
    pub moe: Vec<MoeOf<E>>,
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Vocab)]
    pub head: Linear,
}

pub type Moe = PlainExperts;
pub type RotatedMoe = CodedExperts;

/// vLLM `SwigluStepAndMul`: `min(silu(gate), limit) * clamp(up, -limit, limit)`.
pub(crate) fn clamp_join(gate: Tensor, up: Tensor, limit: f32) -> Tensor {
    gate.act(Act::Silu)
        .min(limit)
        .mul(&up.min(limit).max(-limit))
}

/// A SwiGLU MLP, clamped when `limit` is set.
fn shared_mlp(s: &Swiglu, h: &Tensor, limit: Option<f32>) -> Tensor {
    match limit {
        Some(lim) => clamp_join(h.matmul(&s.gate), h.matmul(&s.up), lim).matmul(&s.down),
        None => {
            let [out, _] = s.eval_tapped(h);
            out
        }
    }
}

pub(crate) fn apply_moe<E: ExpertSet>(
    w: &MoeOf<E>,
    m: &Model,
    c: &Config,
    l: usize,
    h: &Tensor,
) -> Tensor {
    let picks = crate::mla_route::route(&c.base, &w.router, &w.router_bias, h);
    let [ids, gates] = &picks;
    let routed = match c.limits[l] {
        Some(lim) => {
            // vLLM `_swiglu_limit_torch`: `silu(min(gate, limit)) * clamp(up)`.
            let join = |g, u| match c.index {
                Some(_) => clamp_join(g, u, lim),
                None => clamped_swiglu(g, u, Some(lim)),
            };
            w.experts.apply_with(m, h, [ids, gates], &join).0
        }
        None => w.experts.apply(m, h, [ids, gates]),
    };
    let shared = shared_mlp(&w.shared, h, c.shared_limits[l]);
    routed.add(&shared)
}

/// Per-KDA-layer kept state for stepping.
struct KdaCache {
    conv: [Kept; 3],
    state: Kept,
}

/// State that one pass over the layers shares.
struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    positions: &'a Tensor,
    /// RoPE logical positions. Equals `positions` outside tree verify.
    rope_positions: &'a Tensor,
    /// Optional `[Rows, 3]` tree ancestor mask for MLA tree verification.
    tree_meta: Option<&'a Tensor>,
    /// Optional `[Rows]` tree parent row indices for KDA/conv tree verification.
    tree_parents: Option<&'a Tensor>,
    /// When stepping: slots, KDA states, and MLA caches.
    step: Option<(&'a Tensor, &'a [KdaCache], &'a [mla::Cache])>,
    csa_cache: Option<&'a [crate::bailing_csa::Cache]>,
}

impl Pass<'_> {
    fn lead(&self) -> Vec<DimExpr> {
        match self.step {
            Some(_) => vec![Rows.into()],
            None => rows([]),
        }
    }

    fn kda(&self, slot: usize, w: &Kda, h: &Tensor) -> Tensor {
        let (m, c) = (self.m, self.c);
        let step = self.step.map(|(slots, caches, _)| {
            let at = &caches[slot];
            let (pos, parents) = match self.tree_parents {
                Some(pa) => (self.rope_positions, Some(pa)),
                None => (self.positions, None),
            };
            (at.conv.each_ref(), &at.state, [slots, pos], parents)
        });
        let lead = self.lead();
        let heads = (&lead[..], [Heads, HeadDim]);
        let width = c.base.stack.head_dim as f32;
        let taps = [&w.conv_q, &w.conv_k, &w.conv_v];
        // Emit w.g first so g,q,k,v fuse.
        let z = h.matmul(&w.g);
        let [q, k, v] = kda::qkv(h, [&w.q, &w.k, &w.v], taps, heads, width, step);
        let stored = [w.f.stored(), w.dt_bias.stored(), w.a_log.stored()];
        let parts = (&w.f, &w.dt_bias, stored);
        let decay = kda::decay(m, h, parts, c.gate_lower_bound, [Heads, HeadDim])
            .reshape(cat(&lead, [Heads.into(), HeadDim.into()]));
        let rate = h.matmul(&w.b).act(Act::Sigmoid);
        let by = NormGate {
            norm: &w.o_norm,
            eps: c.base.eps,
            act: Act::Sigmoid,
            gate_first: true,
        };
        let gates = [&decay, &rate];
        kda::mix(m, [&q, &k, &v], gates, heads, (&by, &z), &w.o, width, step)
    }

    fn layer<E: ExpertSet>(&self, w: &Bailing<E>, l: usize, x: &Tensor) -> Tensor {
        let (m, c) = (self.m, self.c);
        let (slot, eps) = (c.slot(l), c.base.eps);
        let slots = self.step.map(|(s, _, _)| s);
        let h = match c.layers[l] {
            Mixing::Kda => x.rms_norm(&w.kda[slot].norm, eps),
            Mixing::Mla if c.index.is_some() => x.rms_norm(&w.csa[slot].base.norm, eps),
            Mixing::Mla => x.rms_norm(&w.mla[slot].norm, eps),
        };
        let [attn] = m.composite(Composite::Attention, || match c.layers[l] {
            Mixing::Kda => [self.kda(slot, &w.kda[slot], &h)],
            Mixing::Mla if c.index.is_some() => {
                let cache = self.csa_cache.map(|caches| &caches[slot]);
                [crate::bailing_csa::attention_normed(
                    m,
                    c,
                    (&w.csa[slot], &w.gate[slot]),
                    &h,
                    self.positions,
                    slots.zip(cache),
                )]
            }
            Mixing::Mla => {
                let mla_cache = self.step.map(|(_, _, mc)| &mc[slot]);
                let at = (&w.mla[slot], &w.gate[slot]);
                [mla::gated_attention_with(
                    m,
                    &c.base,
                    at,
                    &h,
                    self.positions,
                    self.rope_positions,
                    slots,
                    mla_cache,
                    self.tree_meta,
                )]
            }
        });
        let x = x.add(&attn);
        let h = x.rms_norm(&w.mlp_norm[l], eps);
        let [ffn] = match l.checked_sub(w.dense.len()) {
            None => m.composite(Composite::Mlp, || [shared_mlp(&w.dense[l], &h, None)]),
            Some(i) => {
                let body = || [apply_moe(&w.moe[i], m, c, l, &h)];
                m.composite(Composite::Moe, body)
            }
        };
        x.add(&ffn)
    }

    /// Logits, and joined 1-based layer taps when requested.
    fn logits<E: ExpertSet>(
        &self,
        w: &Bailing<E>,
        tokens: &Tensor,
        taps: &[u64],
    ) -> (Tensor, Option<Tensor>) {
        let (m, c) = (self.m, self.c);
        let run = |sink: &mut TapSink| {
            let mut x = m.embed(tokens, &w.embed);
            for l in 0..c.layers.len() {
                let [next] = m.composite(Composite::Layer, || [self.layer(w, l, &x)]);
                x = next;
                sink.record(l as u64 + 1, &x);
            }
            let h = x.rms_norm(&w.norm, c.base.eps);
            sink.record(c.base.stack.layers + 1, &h);
            h.matmul(&w.head)
        };
        if taps.is_empty() {
            let [logits] = m.composite(Composite::Model, || [run(&mut TapSink::new(&[]))]);
            return (logits, None);
        }
        let [logits, tapped] = m.composite(Composite::Model, || {
            let mut sink = TapSink::new(taps);
            let logits = run(&mut sink);
            [logits, sink.join().expect("tap layers")]
        });
        (logits, Some(tapped))
    }
}

/// One forward entry: tokens and positions in, logits out.
pub fn program<E: ExpertSet>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: Bailing<E> = tessera_trace::declare(&m);
    let [tokens, positions] = tokens(&m);
    let pass = Pass {
        m: &m,
        c,
        positions: &positions,
        rope_positions: &positions,
        tree_meta: None,
        tree_parents: None,
        step: None,
        csa_cache: None,
    };
    let (logits, _) = pass.logits(&w, &tokens, &[]);
    m.finish([(Role::Logits, &logits)])
}

/// One step entry: ragged rows in, tokens and logits out.
pub fn stepper<E: ExpertSet>(c: &Config) -> Graph {
    assert!(
        !(c.index.is_some() && c.base.tree_verify),
        "compressed Ling tree verification is not supported"
    );
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.base.stack.max_context),
    });
    let m = Model::new(dims);
    let w: Bailing<E> = tessera_trace::declare(&m);
    let masked = c.base.stack.steps == Steps::Masked;
    let ([tok, pos, slots], _, allowed) = step_ports_with(&m, masked, None);
    let conv_ty = TensorType::new(
        vec![Seqs.into(), KDA_HIST.into(), Heads * HeadDim],
        DType::F32,
    );
    let state_ty = TensorType::new([Seqs, Heads, HeadDim, HeadDim], DType::F32);
    let mut kda_caches = Vec::new();
    for _ in 0..c.count(Mixing::Kda) {
        kda_caches.push(KdaCache {
            conv: std::array::from_fn(|_| m.kept(conv_ty.clone())),
            state: m.kept(state_ty.clone()),
        });
    }
    let mla_caches: Vec<mla::Cache> = (0..if c.index.is_none() {
        c.count(Mixing::Mla)
    } else {
        0
    })
        .map(|_| mla::mla_cache(&m))
        .collect();
    let csa_caches: Vec<_> = (0..if c.index.is_some() {
        c.count(Mixing::Mla)
    } else {
        0
    })
        .map(|_| crate::bailing_csa::Cache::new(&m))
        .collect();
    let pass = Pass {
        m: &m,
        c,
        positions: &pos,
        rope_positions: &pos,
        tree_meta: None,
        tree_parents: None,
        step: Some((&slots, &kda_caches, &mla_caches)),
        csa_cache: Some(&csa_caches),
    };
    let (logits, taps) = pass.logits(&w, &tok, &c.base.stack.taps);
    let mut g = pick(&m, &logits, allowed.as_ref(), taps.as_ref());
    if !c.base.stack.taps.is_empty() {
        // Shared unembed entry for the headless MTP drafter.
        let [h_in] = m.entry(
            EntryKind::Forward,
            [port(Role::Taps, [Rows, Hidden], DType::F32)],
        );
        let head_logits = h_in.matmul(&w.head);
        let head_ids = head_logits.top_k(1u64).reshape([Rows]);
        g = m.finish([(Role::Tokens, &head_ids), (Role::Logits, &head_logits)]);
    }
    if !c.base.tree_verify {
        return g;
    }
    let ([ttok, tkv, tslot, trope, tmeta, tparents], _, tallowed) =
        crate::tree_verify_entry(&m, false, masked);
    let tpass = Pass {
        m: &m,
        c,
        positions: &tkv,
        rope_positions: &trope,
        tree_meta: Some(&tmeta),
        tree_parents: Some(&tparents),
        step: Some((&tslot, &kda_caches, &mla_caches)),
        csa_cache: Some(&csa_caches),
    };
    let (tlogits, ttaps) = tpass.logits(&w, &ttok, &c.base.stack.taps);
    let _ = pick(&m, &tlogits, tallowed.as_ref(), ttaps.as_ref());
    crate::compact_kv_entry(&m, mla_caches.iter().map(|cache| &cache.kv))
}

tessera_models_core::traced!("bailing", Config::small, Config::ling32_flash, [RotatedMoe]);
