//! Qwen3.8-Flash-Next (`qwen4_exp`): 4-stream HC, PLE, GDN, GQA and MoE.

use crate::keys::{At, Keys};
use crate::qwen35::{
    Full, KEY_DIM, KEY_HEADS, L2_EPS, Mixing, Recurrent, VALUE_DIM, VALUE_HEADS, WINDOW, mixing,
    norm, rope_or, rotary,
};
use crate::shared::{
    Attend, CalibTaps, CodedExperts, ExpertSet, NOPE, PlainExperts, ROPE, Stack, Steps, TapSink,
    cat, part, routed_calib, rows, swiglu_tapped,
};
use serde_json::json;
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{
    Act, CalibTap, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear,
    Mask, Model, Norm, Pairs, PathSeg, Port, Role, Size, Taps, Tensor, TensorType, Vector, Weights,
};
use tessera_trace::{pick, step_ports_with};

const GDN_HIST: DimName = DimName::named("GdnHist");
const HC: DimName = DimName::named("Hc");
const HC_RANK: DimName = DimName::named("HcRank");
const SHARED_FFN: DimName = DimName::named("SharedFfn");
const PLE_DIM: DimName = DimName::named("PleDim");
const PLE_WINDOW: DimName = DimName::named("PleWindow");
const PLE_HIST: DimName = DimName::named("PleHist");

/// Layer PLE configuration.
#[derive(Clone, Copy, Debug)]
pub struct Ple {
    /// 0-based layer index receiving PLE.
    pub layer: u64,
    pub dim: u64,
    pub window: u64,
    /// The n-gram size, which is also the conv dilation.
    pub dilation: u32,
    /// Hash heads: one group per n-gram order past unigrams.
    pub heads: u64,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub stack: Stack,
    pub kv_heads: u64,
    pub rotary: u64,
    pub rope_theta: f32,
    pub eps: f32,
    pub hc_count: u64,
    pub hc_rank: u64,
    pub experts: u64,
    pub top_k: u64,
    pub shared_ffn: u64,
    pub linear: Recurrent,
    pub layers: Vec<Mixing>,
    pub ple: Option<Ple>,
    pub eos_token: i32,
    pub tied: bool,
}

impl Config {
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let at = At::text_or_top();
        let fixed = [
            (HIDDEN_ACT.name, json!("silu")),
            (ATTENTION_BIAS.name, json!(false)),
            (OUTPUT_GATE_TYPE.name, json!("sigmoid")),
        ];
        for (key, want) in fixed {
            k.fix(&at, key, want);
        }
        let [vocab, hidden, layers, heads, head_dim] =
            [VOCAB, HIDDEN, LAYERS, HEADS, HEAD_DIM].map(|key| k.read(&at, key));
        let ffn = k.read(&at, "moe_intermediate_size");
        let sizes = [vocab, hidden, layers, heads, head_dim, ffn];
        let layers = mixing(k, layers);
        let rotary = rotary(k, head_dim);
        let linear = Recurrent::read(k, &at);
        let ids = at.paths("ple_layer_ids");
        let ple_ids: Vec<u64> = k.or(&ids, Vec::new());
        if ple_ids.len() > 1 {
            k.misfit(
                &ids[0],
                format!("one PLE layer is supported, not {ple_ids:?}"),
            );
        }
        let ple = ple_ids.first().map(|&id| {
            let ngram: u32 = k.read(&at, "ngram_size");
            let per: u64 = k.read(&at, "heads_per_ngram");
            Ple {
                layer: id.saturating_sub(1),
                dim: k.read(&at, "ple_embed_dim"),
                window: k.read(&at, "ple_conv_kernel_size"),
                dilation: ngram,
                heads: per * u64::from(ngram.saturating_sub(1)),
            }
        });
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            kv_heads: k.read(&at, KV_HEADS),
            rotary,
            rope_theta: rope_or(k, ROPE_THETA, 1e7),
            eps: k.read(&at, EPS),
            hc_count: k.read(&at, "hc_count"),
            hc_rank: k.read(&at, "hc_lowrank"),
            experts: k.read(&at, "num_experts"),
            top_k: k.read(&at, TOP_K),
            shared_ffn: k.read_or(&at, "shared_expert_intermediate_size", ffn),
            linear,
            layers,
            ple,
            eos_token: k.read(&at, "eos_token_id"),
            tied: k.read_or(&at, TIED, false),
        }
    }

    /// Small two-layer configuration with PLE for tests.
    pub fn tiny() -> Self {
        Self {
            stack: Stack::sized([16, 16, 2, 2, 8, 8], 2, 16),
            kv_heads: 1,
            rotary: 4,
            rope_theta: 1e4,
            eps: 1e-6,
            hc_count: 4,
            hc_rank: 8,
            experts: 4,
            top_k: 2,
            shared_ffn: 8,
            linear: Recurrent {
                key_heads: 2,
                value_heads: 4,
                key_dim: 4,
                value_dim: 4,
                window: 4,
            },
            layers: vec![Mixing::Linear, Mixing::Full],
            ple: Some(Ple {
                layer: 1,
                dim: 16,
                window: 4,
                dilation: 3,
                heads: 16,
            }),
            eos_token: 15,
            tied: false,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        let (width, l) = (self.stack.head_dim, &self.linear);
        let mut own = vec![
            (KvHeads, self.kv_heads),
            (KEY_HEADS, l.key_heads),
            (VALUE_HEADS, l.value_heads),
            (KEY_DIM, l.key_dim),
            (VALUE_DIM, l.value_dim),
            (WINDOW, l.window),
            (GDN_HIST, l.window.saturating_sub(1)),
            (HC, self.hc_count),
            (HC_RANK, self.hc_rank),
            (Experts, self.experts),
            (TopK, self.top_k),
            (SHARED_FFN, self.shared_ffn),
        ];
        if self.rotary < width {
            own.extend([(ROPE, self.rotary), (NOPE, width - self.rotary)]);
        }
        if let Some(p) = self.ple {
            let hist = p.window.saturating_sub(1) * u64::from(p.dilation);
            own.extend([(PLE_DIM, p.dim), (PLE_WINDOW, p.window), (PLE_HIST, hist)]);
        }
        self.stack.dims(&own)
    }

    fn partial(&self) -> bool {
        self.rotary < self.stack.head_dim
    }
}

/// Grouped zero-centered RMSNorm over `[..lead, HC, Hidden]`, flattened.
fn grouped_norm(x: &Tensor, gain: &Vector, lead: &[DimExpr], eps: f32) -> Tensor {
    let r = x.rms(eps).reshape(cat(lead, [HC * Hidden]));
    r.add(&r.mul_vector(gain))
}

/// Low-rank 4-stream hyper-connection with residual injection.
#[derive(Weights)]
struct HyperConn {
    #[shape(HC * Hidden)]
    norm: Vector,
    #[shape(HC * Hidden, HC_RANK)]
    down: Linear,
    #[shape(HC_RANK, HC * Hidden)]
    up: Linear,
    #[shape(HC * Hidden, HC)]
    inject: Linear,
}

impl HyperConn {
    fn pre(&self, hyper: &Tensor, lead: &[DimExpr], eps: f32) -> [Tensor; 2] {
        let hn = grouped_norm(hyper, &self.norm, lead, eps);
        let down = hn.matmul(&self.down).scale(0.25).act(Act::Silu);
        let mix_w = down.matmul(&self.up).act(Act::Sigmoid);
        let mixed = hn
            .mul(&mix_w)
            .reshape(cat(lead, [HC.into(), Hidden.into()]))
            .mean(lead.len() as u32);
        let inj = hn
            .matmul(&self.inject)
            .scale(0.25)
            .act(Act::Sigmoid)
            .scale(2.0);
        [mixed, inj]
    }

    fn post(hyper: &Tensor, y: &Tensor, inj: &Tensor, lead: &[DimExpr]) -> Tensor {
        let axis = lead.len() as u32;
        let y_exp = y
            .reshape(cat(lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        let i_exp = inj
            .reshape(cat(lead, [HC.into(), 1u64.into()]))
            .expand(axis + 1, Hidden);
        hyper.add(&y_exp.mul(&i_exp))
    }
}

/// Final hyper-connection mixer collapsing streams to one residual.
#[derive(Weights)]
struct FinalMixer {
    #[shape(HC * Hidden)]
    norm: Vector,
    #[shape(HC * Hidden, HC_RANK)]
    down: Linear,
    #[shape(HC_RANK, HC * Hidden)]
    up: Linear,
}

impl FinalMixer {
    fn apply(&self, hyper: &Tensor, lead: &[DimExpr], eps: f32) -> Tensor {
        let hn = grouped_norm(hyper, &self.norm, lead, eps);
        let down = hn.matmul(&self.down).scale(0.25).act(Act::Silu);
        let mix_w = down.matmul(&self.up).act(Act::Sigmoid);
        hn.mul(&mix_w)
            .reshape(cat(lead, [HC.into(), Hidden.into()]))
            .mean(lead.len() as u32)
    }
}

/// Per-layer n-gram embedding block injected before layer attention.
#[derive(Weights)]
struct PleBlock {
    #[shape(PLE_DIM, HC * Hidden)]
    key_proj: Linear,
    #[shape(PLE_DIM, Hidden)]
    value_proj: Linear,
    #[shape(HC * Hidden, PLE_WINDOW)]
    conv: Taps,
    #[shape(HC * Hidden)]
    norm_key: Vector,
    #[shape(HC * Hidden)]
    norm_query: Vector,
    #[shape(HC * Hidden)]
    norm_conv: Vector,
}

impl PleBlock {
    fn apply(
        &self,
        c: &Config,
        hyper: &Tensor,
        ple: &Tensor,
        lead: &[DimExpr],
        step: Option<(&Kept, [&Tensor; 2])>,
    ) -> Tensor {
        let axis = lead.len() as u32;
        let p = c.ple.expect("ple configured");
        let hc_shape = cat(lead, [HC.into(), Hidden.into()]);
        let key_raw = ple.matmul(&self.key_proj).reshape(hc_shape.clone());
        let key_n = grouped_norm(&key_raw, &self.norm_key, lead, c.eps).reshape(hc_shape.clone());
        let q_n = grouped_norm(hyper, &self.norm_query, lead, c.eps).reshape(hc_shape.clone());
        let val = ple.matmul(&self.value_proj);
        let dot = key_n
            .mul(&q_n)
            .mean(axis + 1)
            .scale((c.stack.hidden as f32).sqrt());
        let gate = dot.act(Act::SignedSqrt).act(Act::Sigmoid);
        let val_exp = val
            .reshape(cat(lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        let gate_exp = gate
            .reshape(cat(lead, [HC.into(), 1u64.into()]))
            .expand(axis + 1, Hidden);
        let gv = val_exp.mul(&gate_exp);
        let gv_n = grouped_norm(&gv, &self.norm_conv, lead, c.eps);
        let conv = match step {
            Some((state, ids)) => gv_n.conv_rows(&self.conv, p.dilation, state, ids),
            None => gv_n.conv_dilated(&self.conv, p.dilation),
        };
        let conv = conv.act(Act::Silu).reshape(hc_shape);
        hyper.add(&gv).add(&conv)
    }
}

/// Applies full GQA attention, whole-sequence or ragged step.
fn apply_full(
    f: &Full,
    m: &Model,
    c: &Config,
    h: &Tensor,
    positions: &Tensor,
    lead: &[DimExpr],
    step: Option<(&Kept, &Kept, &Tensor)>,
) -> Tensor {
    let shape = [Heads.into(), KvHeads.into(), HeadDim.into()];
    let mut heads =
        Attend::new(&f.o, lead.to_vec(), shape).rotary(positions, c.rope_theta, Pairs::Halves);
    if c.partial() {
        heads = heads.partial([ROPE.into(), NOPE.into()]);
    }
    let both = heads.split(h.matmul(&f.q), Heads, HeadDim * 2u64);
    let last = both.ty().rank() as u32 - 1;
    let q = norm(&both.slice(last, 0u64, HeadDim), &f.q_norm, c.eps);
    let gate = both.slice(last, HeadDim, HeadDim).act(Act::Sigmoid);
    let k = norm(
        &heads.split(h.matmul(&f.k), KvHeads, HeadDim),
        &f.k_norm,
        c.eps,
    );
    let v = heads.split(h.matmul(&f.v), KvHeads, HeadDim);
    let (q, k) = (heads.rotate(q), heads.rotate(k));
    let scale = 1.0 / (c.stack.head_dim as f32).sqrt();
    let out = match step {
        Some((k_kept, v_kept, slots)) => {
            let k = k.append(k_kept, [slots, positions]);
            let v = v.append(v_kept, [slots, positions]);
            m.attend_rows(Mask::Causal, scale, [&q, &k, &v], [slots, positions], None)
        }
        None => m.attend(Mask::Causal, scale, [&q, &k, &v], None),
    };
    heads.merge(out.mul(&gate))
}

/// GDN weights with separate `q`, `k`, `v` projections.
#[derive(Weights)]
struct GdnWeights {
    #[shape(Hidden, KEY_HEADS * KEY_DIM)]
    q: Linear,
    #[shape(Hidden, KEY_HEADS * KEY_DIM)]
    k: Linear,
    #[shape(Hidden, VALUE_HEADS * VALUE_DIM)]
    v: Linear,
    #[shape(Hidden, VALUE_HEADS * VALUE_DIM)]
    z: Linear,
    #[shape(Hidden, VALUE_HEADS)]
    b: Linear,
    #[shape(Hidden, VALUE_HEADS)]
    a: Linear,
    #[shape(KEY_HEADS * KEY_DIM, WINDOW)]
    conv_q: Taps,
    #[shape(KEY_HEADS * KEY_DIM, WINDOW)]
    conv_k: Taps,
    #[shape(VALUE_HEADS * VALUE_DIM, WINDOW)]
    conv_v: Taps,
    #[shape(VALUE_HEADS)]
    dt_bias: Vector,
    #[shape(VALUE_HEADS)]
    a_log: Vector,
    #[shape(VALUE_DIM)]
    norm: Norm,
    #[shape(VALUE_HEADS * VALUE_DIM, Hidden)]
    out: Linear,
}

type GdnStep<'a> = (&'a Kept, &'a Kept, &'a Kept, &'a Kept, [&'a Tensor; 2]);

/// Applies GDN with sigmoid output gate, whole or ragged step.
fn apply_gdn(
    d: &GdnWeights,
    m: &Model,
    c: &Config,
    h: &Tensor,
    lead: &[DimExpr],
    step: Option<GdnStep<'_>>,
) -> Tensor {
    let values = VALUE_HEADS * VALUE_DIM;
    let (q_raw, k_raw, v_raw) = (h.matmul(&d.q), h.matmul(&d.k), h.matmul(&d.v));
    let (q_m, k_m, v_m) = match step {
        Some((cq, ck, cv, _, ids)) => (
            q_raw.conv_rows(&d.conv_q, 1, cq, ids).act(Act::Silu),
            k_raw.conv_rows(&d.conv_k, 1, ck, ids).act(Act::Silu),
            v_raw.conv_rows(&d.conv_v, 1, cv, ids).act(Act::Silu),
        ),
        None => (
            q_raw.conv(&d.conv_q).act(Act::Silu),
            k_raw.conv(&d.conv_k).act(Act::Silu),
            v_raw.conv(&d.conv_v).act(Act::Silu),
        ),
    };
    let key = [KEY_HEADS.into(), KEY_DIM.into()];
    let width = c.linear.key_dim as f32;
    let q = q_m.reshape(cat(lead, key.clone())).rms(L2_EPS / width);
    let k = k_m
        .reshape(cat(lead, key))
        .rms(L2_EPS / width)
        .scale(width.sqrt().recip());
    let v = v_m.reshape(cat(lead, [VALUE_HEADS.into(), VALUE_DIM.into()]));
    let decay = h
        .matmul(&d.a)
        .add_vector(&d.dt_bias)
        .act(Act::Softplus)
        .mul(&d.a_log.stored().act(Act::Exp))
        .scale(-1.0);
    let rate = h.matmul(&d.b).act(Act::Sigmoid);
    let out = match step {
        Some((_, _, _, delta_st, ids)) => {
            m.delta_rows(width.recip(), delta_st, [&q, &k, &v], [&decay, &rate], ids)
        }
        None => m.delta(width.recip(), [&q, &k, &v], [&decay, &rate]),
    };
    let z = h
        .matmul(&d.z)
        .reshape(cat(lead, [VALUE_HEADS.into(), VALUE_DIM.into()]));
    let gated = out.rms_norm(&d.norm, c.eps).mul(&z.act(Act::Sigmoid));
    gated.reshape(cat(lead, [values])).matmul(&d.out)
}

/// Shared expert MLP with scalar sigmoid output gate.
#[derive(Weights)]
struct SharedMlp {
    #[shape(Hidden, SHARED_FFN)]
    gate: Linear,
    #[shape(Hidden, SHARED_FFN)]
    up: Linear,
    #[shape(SHARED_FFN, Hidden)]
    down: Linear,
    #[shape(Hidden, 1)]
    scale: Linear,
}

impl SharedMlp {
    fn apply_tapped(&self, h: &Tensor) -> [Tensor; 2] {
        let last = h.ty().rank() as u32 - 1;
        let g = h.matmul(&self.scale).act(Act::Sigmoid).expand(last, Hidden);
        let [out, inner] = swiglu_tapped(h, [&self.gate, &self.up, &self.down]);
        [out.mul(&g), inner]
    }
}

/// Softmax top-k router, normalized over selected experts.
fn route(router: &Linear, h: &Tensor) -> [Tensor; 2] {
    let probs = h.matmul(router).softmax();
    let ids = probs.top_k(TopK);
    let gates = probs.take(&ids).unit_sum();
    [ids, gates]
}

/// A layer's routed MoE block.
pub trait Routed: Weights {
    /// The block's output, recording calibration taps in `taps`.
    fn apply_calib(&self, m: &Model, h: &Tensor, taps: &CalibTaps) -> Tensor;

    /// Rotates a tap into this layer's input gauge, when present.
    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        h.clone()
    }
}

/// Routed experts stored as `E`, plus gated shared expert.
#[derive(Weights)]
pub struct MoeOf<E: ExpertSet> {
    #[shape(Hidden, Experts)]
    router: Linear,
    #[flatten]
    experts: E,
    shared: SharedMlp,
}

pub type Moe = MoeOf<PlainExperts>;
pub type RotatedMoe = MoeOf<CodedExperts>;

impl<E: ExpertSet> Routed for MoeOf<E> {
    fn apply_calib(&self, m: &Model, h: &Tensor, taps: &CalibTaps) -> Tensor {
        let picks = route(&self.router, h);
        let shared = || self.shared.apply_tapped(h);
        routed_calib(m, &self.experts, h, picks, shared, taps)
    }

    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        self.experts.tap_gauge(h)
    }
}

enum Mixer {
    Linear(Box<GdnWeights>),
    Full(Box<Full>),
}

struct Layer<R: Routed> {
    ple: Option<PleBlock>,
    attn_hc: HyperConn,
    mixer: Mixer,
    mlp_hc: HyperConn,
    moe: R,
}

struct Qwen4Exp<R: Routed> {
    embed: Embed,
    layers: Vec<Layer<R>>,
    final_hc: FinalMixer,
    head: Option<Embed>,
}

impl<R: Routed> Qwen4Exp<R> {
    fn declare(m: &Model, c: &Config) -> Self {
        let shape = [Vocab.into(), Hidden.into()];
        let embed = part(m, &mut Vec::new(), "embed", &shape);
        let mut layers = Vec::with_capacity(c.layers.len());
        for (i, kind) in c.layers.iter().enumerate() {
            let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(i as u32)];
            let ple = c
                .ple
                .filter(|p| p.layer == i as u64)
                .map(|_| part(m, &mut path, "ple", &[]));
            let attn_hc = part(m, &mut path, "attn_hc", &[]);
            let mixer = match kind {
                Mixing::Linear => Mixer::Linear(Box::new(part(m, &mut path, "linear", &[]))),
                Mixing::Full => Mixer::Full(Box::new(part(m, &mut path, "attn", &[]))),
            };
            let mlp_hc = part(m, &mut path, "mlp_hc", &[]);
            let moe = part(m, &mut path, "moe", &[]);
            layers.push(Layer {
                ple,
                attn_hc,
                mixer,
                mlp_hc,
                moe,
            });
        }
        let final_hc = part(m, &mut Vec::new(), "final_hc", &[]);
        let head = (!c.tied).then(|| part(m, &mut Vec::new(), "head", &shape));
        Self {
            embed,
            layers,
            final_hc,
            head,
        }
    }
}

enum LayerCache {
    Linear {
        conv_q: Kept,
        conv_k: Kept,
        conv_v: Kept,
        state: Kept,
    },
    Full {
        k: Kept,
        v: Kept,
    },
}

struct StepState<'a> {
    slots: &'a Tensor,
    /// Layers whose mean hidden row the step also returns.
    taps: &'a [u64],
    ple: Option<Kept>,
    layers: Vec<LayerCache>,
}

/// Runs all layers and returns logits, with optional taps.
fn run<R: Routed>(
    m: &Model,
    c: &Config,
    w: &Qwen4Exp<R>,
    [tokens, positions]: [&Tensor; 2],
    ple_in: Option<&Tensor>,
    step: Option<&StepState>,
    calib: &CalibTaps,
) -> (Tensor, Option<Tensor>) {
    let taps = step.map_or(&[][..], |s| s.taps);
    let lead: Vec<DimExpr> = match step {
        Some(_) => vec![Rows.into()],
        None => vec![Seqs.into(), Context.into()],
    };
    let axis = lead.len() as u32;
    let body = || {
        let mut sink = TapSink::new(taps);
        let mut hyper = m
            .embed(tokens, &w.embed)
            .reshape(cat(&lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        for (i, l) in w.layers.iter().enumerate() {
            let [next] = m.composite(Composite::Layer, || {
                let mut h_in = hyper.clone();
                if let Some(ple) = &l.ple {
                    let ple_emb = ple_in.expect("ple port present");
                    let ple_step =
                        step.and_then(|s| s.ple.as_ref().map(|k| (k, [s.slots, positions])));
                    h_in = ple.apply(c, &h_in, ple_emb, &lead, ple_step);
                }
                let [mixed, inj] = l.attn_hc.pre(&h_in, &lead, c.eps);
                let [attn_out] = m.composite(Composite::Attention, || {
                    let out = match (&l.mixer, step.map(|s| (&s.layers[i], s.slots))) {
                        (
                            Mixer::Linear(net),
                            Some((
                                LayerCache::Linear {
                                    conv_q,
                                    conv_k,
                                    conv_v,
                                    state,
                                },
                                sl,
                            )),
                        ) => apply_gdn(
                            net,
                            m,
                            c,
                            &mixed,
                            &lead,
                            Some((conv_q, conv_k, conv_v, state, [sl, positions])),
                        ),
                        (Mixer::Linear(net), None) => apply_gdn(net, m, c, &mixed, &lead, None),
                        (Mixer::Full(attn), Some((LayerCache::Full { k, v }, sl))) => {
                            apply_full(attn, m, c, &mixed, positions, &lead, Some((k, v, sl)))
                        }
                        (Mixer::Full(attn), None) => {
                            apply_full(attn, m, c, &mixed, positions, &lead, None)
                        }
                        _ => unreachable!("layer cache matches mixer"),
                    };
                    [out]
                });
                let mid = HyperConn::post(&h_in, &attn_out, &inj, &lead);
                let [mlp_in, mlp_inj] = l.mlp_hc.pre(&mid, &lead, c.eps);
                calib.note(CalibTap::MlpIn, &mlp_in);
                let [mlp_out] =
                    m.composite(Composite::Moe, || [l.moe.apply_calib(m, &mlp_in, calib)]);
                [HyperConn::post(&mid, &mlp_out, &mlp_inj, &lead)]
            });
            hyper = next;
            if !taps.is_empty() {
                let plain_id = i as u64 + 1;
                let gauge_id = 1000 + plain_id;
                if taps.contains(&plain_id) {
                    sink.record(plain_id, &hyper.mean(axis));
                }
                if taps.contains(&gauge_id) {
                    sink.record(gauge_id, &l.moe.tap_gauge(&hyper.mean(axis)));
                }
            }
        }
        let h = w.final_hc.apply(&hyper, &lead, c.eps);
        let logits = h.unembed(w.head.as_ref().unwrap_or(&w.embed));
        (logits, sink.join())
    };
    if taps.is_empty() {
        let [logits] = m.composite(Composite::Model, || [body().0]);
        return (logits, None);
    }
    let [logits, tapped] = m.composite(Composite::Model, || {
        let (l, t) = body();
        [l, t.expect("taps requested")]
    });
    (logits, Some(tapped))
}

fn forward_entry(m: &Model, c: &Config) -> (Tensor, Tensor, Option<Tensor>) {
    let tok_ty = TensorType::new([Seqs, Context], DType::U32);
    if c.ple.is_some() {
        let [t, p, ple] = m.entry(
            EntryKind::Forward,
            [
                Port {
                    role: Role::Tokens,
                    ty: tok_ty.clone(),
                },
                Port {
                    role: Role::Positions,
                    ty: tok_ty,
                },
                Port {
                    role: Role::Ple,
                    ty: TensorType::new([Seqs, Context, PLE_DIM], DType::F32),
                },
            ],
        );
        (t, p, Some(ple))
    } else {
        let [t, p] = m.entry(
            EntryKind::Forward,
            [
                Port {
                    role: Role::Tokens,
                    ty: tok_ty.clone(),
                },
                Port {
                    role: Role::Positions,
                    ty: tok_ty,
                },
            ],
        );
        (t, p, None)
    }
}

fn traced<R: Routed>(c: &Config, calib: CalibTaps) -> Graph {
    let m = Model::new(c.dims());
    let w = Qwen4Exp::<R>::declare(&m, c);
    let (tokens, positions, ple) = forward_entry(&m, c);
    let inputs = [&tokens, &positions];
    let (logits, _) = run(&m, c, &w, inputs, ple.as_ref(), None, &calib);
    calib.finish(&m, &logits)
}

/// Whole-sequence forward graph.
pub fn program<R: Routed>(c: &Config) -> Graph {
    traced::<R>(c, CalibTaps::default())
}

/// Whole-sequence forward graph with per-layer calibration taps.
pub fn calib_program<R: Routed>(c: &Config) -> Graph {
    traced::<R>(c, CalibTaps::on())
}

/// Ragged step graph with kept KV and recurrent states.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let w = Qwen4Exp::<R>::declare(&m, c);
    let ple = c.ple.map(|_| Port {
        role: Role::Ple,
        ty: TensorType::new([Rows, PLE_DIM], DType::F32),
    });
    let masked = c.stack.steps == Steps::Masked;
    let ([tokens, positions, slots], ple_in, allowed) = step_ports_with(&m, masked, ple);
    let ple_state = c.ple.map(|_| {
        m.kept(TensorType::new(
            vec![Seqs.into(), PLE_HIST.into(), HC * Hidden],
            DType::F32,
        ))
    });
    let key_width = KEY_HEADS * KEY_DIM;
    let val_width = VALUE_HEADS * VALUE_DIM;
    let mut layers = Vec::with_capacity(c.layers.len());
    for kind in &c.layers {
        layers.push(match kind {
            Mixing::Linear => LayerCache::Linear {
                conv_q: m.kept(TensorType::new(
                    vec![Seqs.into(), GDN_HIST.into(), key_width.clone()],
                    DType::F32,
                )),
                conv_k: m.kept(TensorType::new(
                    vec![Seqs.into(), GDN_HIST.into(), key_width.clone()],
                    DType::F32,
                )),
                conv_v: m.kept(TensorType::new(
                    vec![Seqs.into(), GDN_HIST.into(), val_width.clone()],
                    DType::F32,
                )),
                state: m.kept(TensorType::new(
                    vec![
                        Seqs.into(),
                        VALUE_HEADS.into(),
                        KEY_DIM.into(),
                        VALUE_DIM.into(),
                    ],
                    DType::F32,
                )),
            },
            Mixing::Full => LayerCache::Full {
                k: m.kept(TensorType::new(
                    rows([KvHeads.into(), HeadDim.into()]),
                    DType::F32,
                )),
                v: m.kept(TensorType::new(
                    rows([KvHeads.into(), HeadDim.into()]),
                    DType::F32,
                )),
            },
        });
    }
    let state = StepState {
        slots: &slots,
        taps: &c.stack.taps,
        ple: ple_state,
        layers,
    };
    let (logits, taps) = run(
        &m,
        c,
        &w,
        [&tokens, &positions],
        ple_in.as_ref(),
        Some(&state),
        &CalibTaps::default(),
    );
    pick(&m, &logits, allowed.as_ref(), taps.as_ref())
}
