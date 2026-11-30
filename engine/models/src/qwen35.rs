//! Qwen3.5: gated delta rule layers and gated full attention.

use crate::decoder::{Mlp, Swiglu};
use crate::keys::{At, Keys};
use crate::shared::{Attend, NOPE, ROPE, Stack, Steps, TapSink, part, rows as kept_rows, sizes};
use serde::de::DeserializeOwned;
use serde_json::json;
use tessera_trace::DimName::*;
use tessera_trace::hf::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear, Mask,
    Model, Norm, Pairs, PathSeg, Port, Role, Size, Taps, Tensor, TensorType, Vector, Weights,
    mask_port, pick, step_ports_with, tokens,
};

/// A linear-attention layer's query and key heads.
pub(crate) const KEY_HEADS: DimName = DimName::named("KeyHeads");
/// A linear-attention layer's value heads.
pub(crate) const VALUE_HEADS: DimName = DimName::named("ValueHeads");
pub(crate) const KEY_DIM: DimName = DimName::named("KeyDim");
pub(crate) const VALUE_DIM: DimName = DimName::named("ValueDim");
/// Rows a causal filter reads, its own included.
pub(crate) const WINDOW: DimName = DimName::named("Window");
/// Kept conv history rows per linear layer.
const GDN_HIST: DimName = DimName::named("GdnHist");
/// Active vocabulary prefix for headless MTP unembed.
const DRAFT_VOCAB: DimName = DimName::named("DraftVocab");

#[derive(Clone)]
pub struct Config {
    /// `heads` and `head_dim` are the full-attention layers'.
    pub stack: Stack,
    pub kv_heads: u64,
    /// The leading width of each full-attention head that rotates.
    pub rotary: u64,
    pub rope_theta: f32,
    pub eps: f32,
    pub linear: Recurrent,
    /// Each layer's token mixer, in order.
    pub layers: Vec<Mixing>,
    /// The output head is the embedding table.
    pub tied: bool,
    /// Multi-axis rotary sections `(t, h, w)` summing to `rotary / 2`.
    pub mrope_section: [u32; 3],
    /// Whether 3D M-RoPE interleaves axes across rotary pairs.
    pub mrope_interleaved: bool,
    /// Adds `Role::Mrope`, `Role::Visual`, and `Role::VisualMask` ports.
    pub multimodal: bool,
}

/// How a layer mixes its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixing {
    /// The gated delta rule.
    Linear,
    Full,
}

/// A linear-attention layer's sizes.
#[derive(Clone, Copy, Debug)]
pub struct Recurrent {
    pub key_heads: u64,
    pub value_heads: u64,
    pub key_dim: u64,
    pub value_dim: u64,
    /// Rows the causal filter reads.
    pub window: u64,
}

impl Recurrent {
    /// The sizes `k` holds in `at`.
    pub(crate) fn read(k: &mut Keys, at: &At) -> Self {
        Self {
            key_heads: k.read(at, LINEAR_KEY_HEADS),
            value_heads: k.read(at, LINEAR_VALUE_HEADS),
            key_dim: k.read(at, LINEAR_KEY_DIM),
            value_dim: k.read(at, LINEAR_VALUE_DIM),
            window: k.read(at, LINEAR_WINDOW),
        }
    }
}

impl Config {
    /// The model `k` describes, for these launch bounds.
    pub fn read(k: &mut Keys, max_seqs: u64, max_context: u64) -> Self {
        let at = At::text_or_top();
        let fixed = [
            (HIDDEN_ACT.name, json!("silu")),
            (ATTENTION_BIAS.name, json!(false)),
            ("attn_output_gate", json!(true)),
            (OUTPUT_GATE_TYPE.name, json!("swish")),
            (ROPE_SCALING.name, json!(null)),
        ];
        for (key, want) in fixed {
            k.fix(&at, key, want);
        }
        for key in [ROPE_TYPE.name, "type"] {
            k.fix(&at.under(ROPE_PARAMETERS), key, json!("default"));
        }
        let sizes = sizes(k, &at);
        let rot = rotary(k, sizes[4]);
        let half = (rot / 2) as u32;
        let base = half / 3;
        let rem = half - 3 * base;
        let def_sec = [base + rem.min(1), base + rem.saturating_sub(1), base];
        let sec_at = at.under(ROPE_PARAMETERS).or(at.under(ROPE_SCALING));
        let mrope_section: [u32; 3] = k.read_or(&sec_at, "mrope_section", def_sec);
        let mrope_interleaved: bool = k.read_or(&sec_at, "mrope_interleaved", true);
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            kv_heads: k.read(&at, KV_HEADS),
            rotary: rot,
            rope_theta: rope_or(k, ROPE_THETA, 1e4),
            eps: k.read(&at, EPS),
            linear: Recurrent::read(k, &at),
            layers: mixing(k, sizes[2]),
            tied: k.read_or(&at, TIED, false),
            mrope_section,
            mrope_interleaved,
            multimodal: false,
        }
    }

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
        ];
        if self.partial() {
            own.extend([(ROPE, self.rotary), (NOPE, width - self.rotary)]);
        }
        self.stack.dims(&own)
    }

    fn partial(&self) -> bool {
        self.rotary < self.stack.head_dim
    }
}

/// Rows over their root mean square, times one plus `gain`.
pub(crate) fn norm(x: &Tensor, gain: &Vector, eps: f32) -> Tensor {
    let r = x.rms(eps);
    r.add(&r.mul_vector(gain))
}

/// Gated causal attention.
#[derive(Weights)]
pub struct Full {
    /// Each head's query, then its gate.
    #[shape(Hidden, Heads * HeadDim * 2)]
    pub q: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    pub k: Linear,
    #[shape(Hidden, KvHeads * HeadDim)]
    pub v: Linear,
    #[shape(HeadDim)]
    pub q_norm: Vector,
    #[shape(HeadDim)]
    pub k_norm: Vector,
    #[shape(Heads * HeadDim, Hidden)]
    pub o: Linear,
}

impl Full {
    /// Normed rows `h` `[Seqs, Context, Hidden]`, at `positions`.
    pub fn apply(&self, m: &Model, c: &Config, h: &Tensor, positions: &Tensor) -> Tensor {
        self.apply_step(m, c, h, positions, None, None)
    }

    /// Whole-sequence or ragged-step gated attention.
    pub fn apply_step(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        positions: &Tensor,
        mrope: Option<&Tensor>,
        step: Option<(&Kept, &Kept, &Tensor)>,
    ) -> Tensor {
        let lead: Vec<DimExpr> = match step {
            Some(_) => vec![Rows.into()],
            None => vec![Seqs.into(), Context.into()],
        };
        let shape = [Heads.into(), KvHeads.into(), HeadDim.into()];
        let mut heads =
            Attend::new(&self.o, lead, shape).rotary(positions, c.rope_theta, Pairs::Halves);
        if c.partial() {
            heads = heads.partial([ROPE.into(), NOPE.into()]);
        }
        let both = heads.split(h.matmul(&self.q), Heads, HeadDim * 2u64);
        let last = both.ty().rank() as u32 - 1;
        let q = norm(&both.slice(last, 0u64, HeadDim), &self.q_norm, c.eps);
        let gate = both.slice(last, HeadDim, HeadDim).act(Act::Sigmoid);
        let k = heads.split(h.matmul(&self.k), KvHeads, HeadDim);
        let k = norm(&k, &self.k_norm, c.eps);
        let v = heads.split(h.matmul(&self.v), KvHeads, HeadDim);
        let turn = |t: Tensor| match mrope {
            Some(mr) if c.partial() => {
                let axis = t.ty().rank() as u32 - 1;
                let front = t.slice(axis, 0u64, ROPE).mrope_pairs(
                    mr,
                    c.rope_theta,
                    c.mrope_section,
                    c.mrope_interleaved,
                    Pairs::Halves,
                );
                let back = t.slice(axis, ROPE, NOPE);
                front.concat(&back)
            }
            Some(mr) => t.mrope_pairs(
                mr,
                c.rope_theta,
                c.mrope_section,
                c.mrope_interleaved,
                Pairs::Halves,
            ),
            None => heads.rotate(t),
        };
        let (q, k) = (turn(q), turn(k));
        let scale = 1.0 / (c.stack.head_dim as f32).sqrt();
        let out = match step {
            Some((k_kept, v_kept, slots)) => {
                let by = [slots, positions];
                let (k, v) = (k.append(k_kept, by), v.append(v_kept, by));
                m.attend_rows(Mask::Causal, scale, [&q, &k, &v], by, None)
            }
            None => m.attend(Mask::Causal, scale, [&q, &k, &v], None),
        };
        heads.merge(out.mul(&gate))
    }
}

/// The gated delta rule over a causal filter.
#[derive(Weights)]
pub struct DeltaNet {
    #[shape(Hidden, KEY_HEADS * KEY_DIM)]
    pub q: Linear,
    #[shape(Hidden, KEY_HEADS * KEY_DIM)]
    pub k: Linear,
    #[shape(Hidden, VALUE_HEADS * VALUE_DIM)]
    pub v: Linear,
    #[shape(Hidden, VALUE_HEADS * VALUE_DIM)]
    pub z: Linear,
    #[shape(Hidden, VALUE_HEADS)]
    pub b: Linear,
    #[shape(Hidden, VALUE_HEADS)]
    pub a: Linear,
    #[shape(KEY_HEADS * KEY_DIM, WINDOW)]
    pub conv_q: Taps,
    #[shape(KEY_HEADS * KEY_DIM, WINDOW)]
    pub conv_k: Taps,
    #[shape(VALUE_HEADS * VALUE_DIM, WINDOW)]
    pub conv_v: Taps,
    #[shape(VALUE_HEADS)]
    pub dt_bias: Vector,
    #[shape(VALUE_HEADS)]
    pub a_log: Vector,
    #[shape(VALUE_DIM)]
    pub norm: Norm,
    #[shape(VALUE_HEADS * VALUE_DIM, Hidden)]
    pub out: Linear,
}

/// Allocates kept conv and recurrence states for one `DeltaNet`.
pub(crate) fn kept_linear(m: &Model) -> ([Kept; 3], Kept) {
    let (keys, values) = (KEY_HEADS * KEY_DIM, VALUE_HEADS * VALUE_DIM);
    let conv_st = |w| {
        m.kept(TensorType::new(
            vec![Seqs.into(), GDN_HIST.into(), w],
            DType::F32,
        ))
    };
    let conv = [conv_st(keys.clone()), conv_st(keys), conv_st(values)];
    let state = m.kept(TensorType::new(
        [Seqs, VALUE_HEADS, KEY_DIM, VALUE_DIM],
        DType::F32,
    ));
    (conv, state)
}

impl DeltaNet {
    /// Normed rows `h` `[Seqs, Context, Hidden]`.
    pub fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        self.apply_gated(m, &c.linear, c.eps, Act::Silu, h, None)
    }

    /// Whole-sequence or ragged-step gated delta rule.
    pub fn apply_step(
        &self,
        m: &Model,
        c: &Config,
        h: &Tensor,
        step: Option<([&Kept; 3], &Kept, [&Tensor; 2])>,
    ) -> Tensor {
        self.apply_gated(m, &c.linear, c.eps, Act::Silu, h, step)
    }

    /// Whole-sequence or ragged-step gated delta rule with `gate`.
    pub(crate) fn apply_gated(
        &self,
        m: &Model,
        linear: &Recurrent,
        eps: f32,
        gate: Act,
        h: &Tensor,
        step: Option<([&Kept; 3], &Kept, [&Tensor; 2])>,
    ) -> Tensor {
        let lead: Vec<DimExpr> = match step {
            Some(_) => vec![Rows.into()],
            None => vec![Seqs.into(), Context.into()],
        };
        let shape = |rest: &[DimExpr]| -> Vec<DimExpr> {
            lead.iter().cloned().chain(rest.iter().cloned()).collect()
        };
        let filter = |proj: &Linear, taps: &Taps, idx: usize, pair: [DimExpr; 2]| {
            let raw = h.matmul(proj);
            match step {
                Some((conv_st, _, ids)) => raw.conv_rows(taps, 1, conv_st[idx], ids),
                None => raw.conv(taps),
            }
            .act(Act::Silu)
            .reshape(shape(&pair))
        };
        let key = [KEY_HEADS.into(), KEY_DIM.into()];
        let val = [VALUE_HEADS.into(), VALUE_DIM.into()];
        let q = filter(&self.q, &self.conv_q, 0, key.clone());
        let k = filter(&self.k, &self.conv_k, 1, key);
        let v = filter(&self.v, &self.conv_v, 2, val.clone());
        // Unit rows: rms over the width, eps per element.
        let width = linear.key_dim as f32;
        let q = q.rms(L2_EPS / width);
        let k = k.rms(L2_EPS / width).scale(width.sqrt().recip());
        let a_sp = h
            .matmul(&self.a)
            .add_vector(&self.dt_bias)
            .act(Act::Softplus);
        let decay = a_sp.mul(&self.a_log.stored().act(Act::Exp)).scale(-1.0);
        let rate = h.matmul(&self.b).act(Act::Sigmoid);
        let out = match step {
            Some((_, delta_st, ids)) => {
                m.delta_rows(width.recip(), delta_st, [&q, &k, &v], [&decay, &rate], ids)
            }
            None => m.delta(width.recip(), [&q, &k, &v], [&decay, &rate]),
        };
        let z = h.matmul(&self.z).reshape(shape(&val));
        let gated = out.rms_norm(&self.norm, eps).mul(&z.act(gate));
        gated
            .reshape(shape(&[VALUE_HEADS * VALUE_DIM]))
            .matmul(&self.out)
    }
}

/// The epsilon under the unit norm of queries and keys.
pub(crate) const L2_EPS: f32 = 1e-6;

/// `key` under `rope_parameters`, else beside it, else `default`.
pub(crate) fn rope_or<T: DeserializeOwned>(k: &mut Keys, key: Key<T>, default: T) -> T {
    let at = At::text_or_top();
    let beside = k.read_or(&at, key, default);
    k.read_or(&at.under(ROPE_PARAMETERS), key, beside)
}

/// The rotary width of a head `width` wide.
pub(crate) fn rotary(k: &mut Keys, width: u64) -> u64 {
    let factor = rope_or(k, PARTIAL_ROTARY, 0.25);
    let turned = (width as f64 * factor) as u64;
    if turned > width || !turned.is_multiple_of(2) {
        let path = At::top().under(ROPE_PARAMETERS).path(PARTIAL_ROTARY.name);
        k.misfit(&path, format!("{turned} of {width} cannot rotate in pairs"));
    }
    turned
}

/// Each layer's mixer, from `layer_types` or the full-layer interval.
pub(crate) fn mixing(k: &mut Keys, layers: u64) -> Vec<Mixing> {
    let at = At::text_or_top();
    let types = k.read_or(&at, LAYER_TYPES, Vec::new());
    if types.is_empty() {
        let every: u64 = k.read_or(&at, "full_attention_interval", 4).max(1);
        return (0..layers)
            .map(|l| {
                if (l + 1).is_multiple_of(every) {
                    Mixing::Full
                } else {
                    Mixing::Linear
                }
            })
            .collect();
    }
    let mut out = Vec::new();
    for t in &types {
        match t.as_str() {
            "linear_attention" => out.push(Mixing::Linear),
            "full_attention" => out.push(Mixing::Full),
            _ => k.misfit(LAYER_TYPES.name, format!("no layer type {t}")),
        }
    }
    if out.len() as u64 != layers {
        k.misfit(LAYER_TYPES.name, "one type per layer");
    }
    out
}

/// Weights every layer holds, whatever its mixer.
#[derive(Weights)]
pub struct Common {
    #[shape(Hidden)]
    pub ln1: Vector,
    #[shape(Hidden)]
    pub ln2: Vector,
    pub mlp: Swiglu,
}

/// A layer's token mixer.
pub enum Mixer {
    Linear(Box<DeltaNet>),
    Full(Box<Full>),
}

pub struct Layer {
    pub common: Common,
    pub mixer: Mixer,
}

#[derive(Weights)]
pub struct Ends {
    #[shape(Vocab, Hidden)]
    pub embed: Embed,
    #[shape(Hidden)]
    pub norm: Vector,
}

pub struct Qwen35 {
    pub ends: Ends,
    pub layers: Vec<Layer>,
    /// The output head, when not tied to the embedding.
    pub head: Option<Embed>,
}

fn declare_body(m: &Model, c: &Config) -> (Vec<Layer>, Option<Embed>) {
    let mut layers = Vec::with_capacity(c.layers.len());
    for (i, kind) in c.layers.iter().enumerate() {
        let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(i as u32)];
        let common = Common::declare(m, &mut path, &[]);
        let mixer = match kind {
            Mixing::Linear => Mixer::Linear(Box::new(part(m, &mut path, "linear", &[]))),
            Mixing::Full => Mixer::Full(Box::new(part(m, &mut path, "attn", &[]))),
        };
        layers.push(Layer { common, mixer });
    }
    let head = (!c.tied).then(|| part(m, &mut Vec::new(), "head", &[Vocab.into(), Hidden.into()]));
    (layers, head)
}

impl Qwen35 {
    /// Every weight `c` names, each layer as its mixer needs.
    pub fn declare(m: &Model, c: &Config) -> Self {
        let (ends, (layers, head)) = (tessera_trace::declare(m), declare_body(m, c));
        Self { ends, layers, head }
    }
}

/// One layer's kept state during autoregressive stepping.
enum LayerCache {
    Linear { conv: [Kept; 3], state: Kept },
    Full { k: Kept, v: Kept },
}

/// Each row's logits, from tokens and positions `[Seqs, Context]`.
pub fn forward(m: &Model, c: &Config, w: &Qwen35, tokens: &Tensor, positions: &Tensor) -> Tensor {
    let [logits] = m.composite(Composite::Model, || {
        let h = hidden(m, c, w, tokens, positions);
        [h.unembed(w.head.as_ref().unwrap_or(&w.ends.embed))]
    });
    logits
}

/// Each row's state after the final norm, before the head.
pub fn hidden(m: &Model, c: &Config, w: &Qwen35, tokens: &Tensor, positions: &Tensor) -> Tensor {
    let x = m.embed(tokens, &w.ends.embed);
    hidden_from(
        m,
        c,
        (&w.layers, &w.ends.norm),
        x,
        positions,
        None,
        None,
        |_, _| {},
    )
}

#[allow(clippy::too_many_arguments)]
fn hidden_from(
    m: &Model,
    c: &Config,
    (layers, final_norm): (&[Layer], &Vector),
    mut x: Tensor,
    positions: &Tensor,
    mrope: Option<&Tensor>,
    step: Option<(&Tensor, &[LayerCache])>,
    mut tap: impl FnMut(u64, &Tensor),
) -> Tensor {
    for (i, l) in layers.iter().enumerate() {
        let [out] = m.composite(Composite::Layer, || {
            let h = norm(&x, &l.common.ln1, c.eps);
            let mixed = match (&l.mixer, step.map(|(sl, c)| (sl, &c[i]))) {
                (
                    Mixer::Linear(net),
                    Some((
                        sl,
                        LayerCache::Linear {
                            conv: [q, k, v],
                            state,
                        },
                    )),
                ) => net.apply_step(m, c, &h, Some(([q, k, v], state, [sl, positions]))),
                (Mixer::Linear(net), None) => net.apply(m, c, &h),
                (Mixer::Full(a), Some((sl, LayerCache::Full { k, v }))) => {
                    a.apply_step(m, c, &h, positions, mrope, Some((k, v, sl)))
                }
                (Mixer::Full(a), None) => a.apply_step(m, c, &h, positions, mrope, None),
                _ => unreachable!("layer cache matches mixer"),
            };
            let x = x.add(&mixed);
            let h = norm(&x, &l.common.ln2, c.eps);
            let [mlp] = m.composite(<Swiglu>::KIND, || [l.common.mlp.apply(m, &h)]);
            [x.add(&mlp)]
        });
        x = out;
        tap(i as u64 + 1, &x);
    }
    let h = norm(&x, final_norm, c.eps);
    tap(layers.len() as u64 + 1, &h);
    h
}

/// A delta rule layer, then full attention, heads in pairs.
pub fn small() -> Config {
    let mut stack = Stack::small(64, 32, 128);
    stack.heads = 4;
    Config {
        stack,
        kv_heads: 2,
        rotary: 16,
        rope_theta: 1e4,
        eps: 1e-6,
        linear: Recurrent {
            key_heads: 2,
            value_heads: 4,
            key_dim: 16,
            value_dim: 16,
            window: 4,
        },
        layers: vec![Mixing::Linear, Mixing::Full],
        tied: false,
        mrope_section: [3, 3, 2],
        mrope_interleaved: true,
        multimodal: false,
    }
}

crate::preset::preset!("qwen35", small: || stepper(&small()));

/// One forward entry: tokens and positions in, logits out.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w = Qwen35::declare(&m, c);
    let [tokens, positions] = tokens(&m);
    let logits = forward(&m, c, &w, &tokens, &positions);
    m.finish([(Role::Logits, &logits)])
}

/// Step entry with kept GDN and KV states.
pub fn stepper(c: &Config) -> Graph {
    stepper_of(c, false)
}

/// Step entry reading untied embeddings from host `Role::Ple`.
pub fn stepper_host_embed(c: &Config) -> Graph {
    assert!(!c.tied, "host embed requires untied lm_head");
    stepper_of(c, true)
}

fn stepper_of(c: &Config, host_embed: bool) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.stack.max_context));
    if !c.stack.taps.is_empty() {
        dims.push(Dim {
            name: DRAFT_VOCAB,
            size: Size::Bounded(c.stack.vocab),
        });
    }
    let m = Model::new(dims);
    let (embed_w, norm_w, layers, head) = if host_embed {
        let (layers, head) = declare_body(&m, c);
        (
            None,
            part(&m, &mut Vec::new(), "norm", &[Hidden.into()]),
            layers,
            head,
        )
    } else {
        let w = Qwen35::declare(&m, c);
        (Some(w.ends.embed), w.ends.norm, w.layers, w.head)
    };
    let masked = c.stack.steps == Steps::Masked;
    let ([tokens, pos, slots], ple_in, vis, allowed) = if c.multimodal {
        let mut ports = vec![
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows], DType::U32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
            Port {
                role: Role::Slots,
                ty: TensorType::new([Rows], DType::U32),
            },
        ];
        if host_embed {
            ports.push(Port {
                role: Role::Ple,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            });
        }
        ports.push(Port {
            role: Role::Mrope,
            ty: TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32),
        });
        ports.push(Port {
            role: Role::Visual,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        });
        ports.push(Port {
            role: Role::VisualMask,
            ty: TensorType::new(vec![Rows.into(), 1u64.into()], DType::F32),
        });
        if masked {
            ports.push(mask_port());
        }
        let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
        let base = [
            ins.next().unwrap(),
            ins.next().unwrap(),
            ins.next().unwrap(),
        ];
        let ple_in = host_embed.then(|| ins.next().unwrap());
        let vis = Some((
            ins.next().unwrap(),
            ins.next().unwrap(),
            ins.next().unwrap(),
        ));
        let allowed = masked.then(|| ins.next().unwrap());
        (base, ple_in, vis, allowed)
    } else {
        let ple = host_embed.then(|| Port {
            role: Role::Ple,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        });
        let (base, ple_in, allowed) = step_ports_with(&m, masked, ple);
        (base, ple_in, None, allowed)
    };
    let kv = || {
        m.kept(TensorType::new(
            kept_rows([KvHeads.into(), HeadDim.into()]),
            DType::F32,
        ))
    };
    let mut caches = Vec::with_capacity(c.layers.len());
    for kind in &c.layers {
        caches.push(match kind {
            Mixing::Linear => {
                let (conv, state) = kept_linear(&m);
                LayerCache::Linear { conv, state }
            }
            Mixing::Full => LayerCache::Full { k: kv(), v: kv() },
        });
    }
    let base_x = ple_in.unwrap_or_else(|| m.embed(&tokens, embed_w.as_ref().expect("embed")));
    let (x, mrope) = match &vis {
        Some((mr, embeds, mask)) => (base_x.mul(&mask.expand(1, Hidden)).add(embeds), Some(mr)),
        None => (base_x, None),
    };
    let head_w = head.as_ref().or(embed_w.as_ref()).expect("head");
    if c.stack.taps.is_empty() {
        let [logits] = m.composite(Composite::Model, || {
            let h = hidden_from(
                &m,
                c,
                (&layers, &norm_w),
                x,
                &pos,
                mrope,
                Some((&slots, &caches)),
                |_, _| {},
            );
            [h.unembed(head_w)]
        });
        pick(&m, &logits, allowed.as_ref(), None)
    } else {
        let [logits, tapped] = m.composite(Composite::Model, || {
            let mut sink = TapSink::new(&c.stack.taps);
            let h = hidden_from(
                &m,
                c,
                (&layers, &norm_w),
                x,
                &pos,
                mrope,
                Some((&slots, &caches)),
                |at, row| sink.record(at, row),
            );
            let logits = h.unembed(head_w);
            [logits, sink.join().expect("tap layers")]
        });
        let _ = pick(&m, &logits, allowed.as_ref(), Some(&tapped));
        // Shared unembed entry for headless MTP drafting.
        let [h_in] = m.entry(
            EntryKind::Forward,
            [Port {
                role: Role::Taps,
                ty: TensorType::new(vec![Rows.into(), Hidden.into()], DType::F32),
            }],
        );
        let head_sub = head_w.stored().slice(0, 0u64, DRAFT_VOCAB);
        let head_logits = h_in.matmul_rows(&head_sub);
        let head_ids = head_logits.top_k(1u64).reshape([Rows]);
        m.finish([(Role::Tokens, &head_ids), (Role::Logits, &head_logits)])
    }
}

/// Single-layer MTP config derived from target `Config`.
pub fn mtp_config(target: &Config) -> Config {
    let mut c = target.clone();
    c.stack.layers = 1;
    c.stack.steps = Steps::Plain;
    c.stack.taps.clear();
    c.layers = vec![Mixing::Full];
    c.multimodal = false;
    c
}

/// Tap index capturing Qwen3.5 post-final-norm hidden state.
pub fn mtp_tap_layer(target: &Config) -> u64 {
    target.stack.layers + 1
}

#[derive(Weights)]
struct MtpEmbed {
    #[shape(Vocab, Hidden)]
    embed: Embed,
}

#[derive(Weights)]
struct MtpBody {
    #[shape(Hidden)]
    enorm: Vector,
    #[shape(Hidden)]
    hnorm: Vector,
    #[shape(Hidden * 2, Hidden)]
    fc: Linear,
    common: Common,
    attn: Full,
    #[shape(Hidden)]
    norm: Vector,
}

/// Native Qwen3.5 headless MTP drafter step graph.
pub fn mtp_stepper(c: &Config) -> Graph {
    mtp_stepper_of(c, false)
}

/// Native Qwen3.5 headless MTP drafter with host `Role::Ple`.
pub fn mtp_stepper_host_embed(c: &Config) -> Graph {
    mtp_stepper_of(c, true)
}

fn mtp_stepper_of(c: &Config, host_embed: bool) -> Graph {
    assert_eq!(c.stack.layers, 1, "qwen35 mtp graph expects one layer");
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.stack.max_context));
    let m = Model::new(dims);
    let embed_w = (!host_embed).then(|| tessera_trace::declare::<MtpEmbed>(&m).embed);
    let w: MtpBody = tessera_trace::declare(&m);
    let port = |role, shape: Vec<DimExpr>, dtype| Port {
        role,
        ty: TensorType::new(shape, dtype),
    };
    let ([tokens, positions, slots, hidden, scale], ple_in) = if host_embed {
        let [tokens, positions, slots, hidden, scale, ple] = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, vec![Rows.into()], DType::U32),
                port(Role::Positions, vec![Rows.into()], DType::U32),
                port(Role::Slots, vec![Rows.into()], DType::U32),
                port(Role::Taps, vec![Rows.into(), Hidden.into()], DType::F32),
                port(Role::Taps, vec![Rows.into(), DimExpr::Const(1)], DType::F32),
                port(Role::Ple, vec![Rows.into(), Hidden.into()], DType::F32),
            ],
        );
        ([tokens, positions, slots, hidden, scale], Some(ple))
    } else {
        let ports = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, vec![Rows.into()], DType::U32),
                port(Role::Positions, vec![Rows.into()], DType::U32),
                port(Role::Slots, vec![Rows.into()], DType::U32),
                port(Role::Taps, vec![Rows.into(), Hidden.into()], DType::F32),
                port(Role::Taps, vec![Rows.into(), DimExpr::Const(1)], DType::F32),
            ],
        );
        (ports, None)
    };
    let k_kept = m.kept(TensorType::new(
        kept_rows([KvHeads.into(), HeadDim.into()]),
        DType::F32,
    ));
    let v_kept = m.kept(TensorType::new(
        kept_rows([KvHeads.into(), HeadDim.into()]),
        DType::F32,
    ));
    let [out_hidden] = m.composite(Composite::Model, || {
        let emb_raw = ple_in.unwrap_or_else(|| m.embed(&tokens, embed_w.as_ref().expect("embed")));
        let emb = norm(&emb_raw, &w.enorm, c.eps).mul(&scale.expand(1, Hidden));
        let hid = norm(&hidden, &w.hnorm, c.eps);
        let x = emb.concat(&hid).matmul(&w.fc);
        let [x] = m.composite(Composite::Layer, || {
            let h1 = norm(&x, &w.common.ln1, c.eps);
            let mixed = w.attn.apply_step(
                &m,
                c,
                &h1,
                &positions,
                None,
                Some((&k_kept, &v_kept, &slots)),
            );
            let x = x.add(&mixed);
            let h2 = norm(&x, &w.common.ln2, c.eps);
            let [mlp] = m.composite(<Swiglu>::KIND, || [w.common.mlp.apply(&m, &h2)]);
            [x.add(&mlp)]
        });
        [norm(&x, &w.norm, c.eps)]
    });
    m.finish([(Role::Taps, &out_hidden)])
}
