//! Qwen4 (`qwen4` / `qwen4_exp`): HC, PLE, GDN, QSA, dense or MoE.

mod config;

pub use config::{Config, Index, Ple};

use crate::qwen35::{
    DeltaNet, Full, KEY_DIM, KEY_HEADS, L2_EPS, Mixing, VALUE_DIM, VALUE_HEADS, norm, rotate_head,
};
use crate::shared::{
    Attend, CalibTaps, CodedExperts, ExpertSet, NOPE, PlainExperts, Steps, Swiglu, TapSink, cat,
    hc_post, part, port, push_visual, routed_calib, rows, step_ports_vis, swiglu_tapped,
};
use config::{
    GDN_HIST, HC, HC_RANK, INDEX_DIM, INDEX_HEADS, INDEX_NOPE, PLE_DIM, PLE_HIST, PLE_WINDOW,
    SHARED_FFN,
};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, CalibTap, Composite, DType, Dim, DimExpr, Embed, EntryKind, Graph, Kept, Linear, Mask,
    Model, PathSeg, Qsa, QsaMrope, Role, Size, Taps, Tensor, TensorType, Vector, Weights, pick,
};

/// Grouped zero-centered RMSNorm over `[..lead, HC, Hidden]`, flattened.
fn grouped_norm(x: &Tensor, gain: &Vector, lead: &[DimExpr], eps: f32) -> Tensor {
    let r = x.rms(eps).reshape(cat(lead, [HC * Hidden]));
    r.add(&r.mul_vector(gain))
}

/// Low-rank multi-stream hyper-connection with residual injection.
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
    fn pre(&self, hyper: &Tensor, lead: &[DimExpr], hc_count: u64, eps: f32) -> [Tensor; 2] {
        let inv_hc = (hc_count as f32).recip();
        let hn = grouped_norm(hyper, &self.norm, lead, eps);
        let down = hn.matmul(&self.down).scale(inv_hc).act(Act::Silu);
        let inj = hn
            .matmul(&self.inject)
            .scale(inv_hc)
            .act(Act::Sigmoid)
            .scale(2.0);
        let mix_w = down.matmul(&self.up).act(Act::Sigmoid);
        let mixed = hn
            .mul(&mix_w)
            .reshape(cat(lead, [HC.into(), Hidden.into()]))
            .mean(lead.len() as u32);
        [mixed, inj]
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
    fn apply(&self, hyper: &Tensor, lead: &[DimExpr], hc_count: u64, eps: f32) -> Tensor {
        let inv_hc = (hc_count as f32).recip();
        let hn = grouped_norm(hyper, &self.norm, lead, eps);
        let down = hn.matmul(&self.down).scale(inv_hc).act(Act::Silu);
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

/// QSA indexer weights for one full-attention layer.
#[derive(Weights)]
struct QsaIndexer {
    #[shape(Hidden, (INDEX_HEADS + 1) * INDEX_DIM)]
    qk: Linear,
    #[shape(INDEX_DIM)]
    q_norm: Vector,
    #[shape(INDEX_DIM)]
    k_norm: Vector,
}

/// Gated GQA attention with optional QSA block indexer.
struct FullAttn {
    full: Full,
    indexer: Option<QsaIndexer>,
}

struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    pos: &'a Tensor,
    mrope: Option<(&'a Tensor, Option<&'a Tensor>)>,
    lead: &'a [DimExpr],
}

impl Pass<'_> {
    fn rot(&self, t: Tensor, nope: Option<tessera_trace::DimName>) -> Tensor {
        let mr = self
            .mrope
            .map(|(r, _)| (r, self.c.mrope_section, self.c.mrope_interleaved));
        rotate_head(t, self.pos, mr, self.c.rope_theta, nope)
    }

    fn pick_qsa(&self, ix: &QsaIndexer, h: &Tensor, step: Option<(&Kept, &Tensor)>) -> Tensor {
        let (c, cfg) = (self.c, self.c.qsa.expect("qsa configured"));
        let axis = self.lead.len() as u32;
        let q_width = INDEX_HEADS * INDEX_DIM;
        let qk = h.matmul(&ix.qk);
        let q_raw = qk
            .slice(axis, 0u64, q_width.clone())
            .reshape(cat(self.lead, [INDEX_HEADS.into(), INDEX_DIM.into()]));
        let qn = norm(&q_raw, &ix.q_norm, c.eps);
        let q_idx = match c.rotary {
            0 => qn,
            _ => self.rot(qn, (c.rotary < cfg.head_dim).then_some(INDEX_NOPE)),
        };
        let k_raw = qk.slice(axis, q_width, INDEX_DIM);
        let mr_keys = self.mrope.and_then(|(_, k)| k).filter(|_| c.rotary > 0);
        let op = Qsa {
            compress: cfg.compress as u32,
            budget: cfg.budget as u32,
            rotary: c.rotary as u32,
            theta: c.rope_theta,
            eps: c.eps,
            ragged: false,
            mrope: mr_keys.map(|_| QsaMrope {
                sections: c.mrope_section,
                interleaved: c.mrope_interleaved,
            }),
        };
        let kn = ix.k_norm.stored();
        let Some((idx_kept, slots)) = step else {
            return self.m.qsa_mrope(op, [&q_idx, &k_raw, kn], mr_keys);
        };
        let by = [slots, self.pos];
        self.m
            .qsa_rows_mrope(op, [&q_idx, &k_raw.append(idx_kept, by), kn], by, mr_keys)
    }

    fn full(
        &self,
        a: &FullAttn,
        h: &Tensor,
        step: Option<(&Kept, &Kept, Option<&Kept>, &Tensor)>,
    ) -> Tensor {
        let (f, c) = (&a.full, self.c);
        let picked = a.indexer.as_ref().map(|ix| {
            self.pick_qsa(
                ix,
                h,
                step.map(|(_, _, ik, sl)| (ik.expect("qsa index"), sl)),
            )
        });
        let heads = Attend::new(
            &f.o,
            self.lead.to_vec(),
            [Heads.into(), KvHeads.into(), HeadDim.into()],
        );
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
        let nope = c.partial().then_some(NOPE);
        let (q, k) = (self.rot(q, nope), self.rot(k, nope));
        let scale = 1.0 / (c.stack.head_dim as f32).sqrt();
        let out = match step {
            Some((k_kept, v_kept, _, slots)) => {
                let by = [slots, self.pos];
                let (k, v) = (k.append(k_kept, by), v.append(v_kept, by));
                self.m
                    .attend_rows(Mask::Causal, scale, [&q, &k, &v], by, picked.as_ref())
            }
            None => self
                .m
                .attend(Mask::Causal, scale, [&q, &k, &v], picked.as_ref()),
        };
        heads.merge(out.mul(&gate))
    }

    fn gdn(&self, d: &DeltaNet, h: &Tensor, step: Option<(&[Kept; 4], &Tensor)>) -> Tensor {
        let (c, lead) = (self.c, self.lead);
        let (q_raw, k_raw, v_raw) = (h.matmul(&d.q), h.matmul(&d.k), h.matmul(&d.v));
        let (q_m, k_m, v_m) = match step {
            Some(([cq, ck, cv, _], sl)) => {
                let ids = [sl, self.pos];
                (
                    q_raw.conv_rows(&d.conv_q, 1, cq, ids).act(Act::Silu),
                    k_raw.conv_rows(&d.conv_k, 1, ck, ids).act(Act::Silu),
                    v_raw.conv_rows(&d.conv_v, 1, cv, ids).act(Act::Silu),
                )
            }
            None => (
                q_raw.conv(&d.conv_q).act(Act::Silu),
                k_raw.conv(&d.conv_k).act(Act::Silu),
                v_raw.conv(&d.conv_v).act(Act::Silu),
            ),
        };
        let key = [KEY_HEADS.into(), KEY_DIM.into()];
        let val = [VALUE_HEADS.into(), VALUE_DIM.into()];
        let width = c.linear.key_dim as f32;
        let q = q_m.reshape(cat(lead, key.clone())).rms(L2_EPS / width);
        let k = k_m
            .reshape(cat(lead, key))
            .rms(L2_EPS / width)
            .scale(width.sqrt().recip());
        let v = v_m.reshape(cat(lead, val.clone()));
        let decay = h
            .matmul(&d.a)
            .add_vector(&d.dt_bias)
            .act(Act::Softplus)
            .mul(&d.a_log.stored().act(Act::Exp))
            .scale(-1.0);
        let rate = h.matmul(&d.b).act(Act::Sigmoid);
        let out = match step {
            Some(([_, _, _, st], sl)) => self.m.delta_rows(
                width.recip(),
                st,
                [&q, &k, &v],
                [&decay, &rate],
                [sl, self.pos],
            ),
            None => self.m.delta(width.recip(), [&q, &k, &v], [&decay, &rate]),
        };
        let z = h.matmul(&d.z).reshape(cat(lead, val));
        let gated = out.rms_norm(&d.norm, c.eps).mul(&z.act(c.gate_act));
        gated
            .reshape(cat(lead, [VALUE_HEADS * VALUE_DIM]))
            .matmul(&d.out)
    }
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

/// A layer's feed-forward block (dense MLP or routed MoE).
pub trait Routed: Weights {
    /// Weight path segment under each layer.
    const FIELD: &'static str;
    /// Composite region kind for this block.
    const KIND: Composite;

    /// The block's output, recording calibration taps in `taps`.
    fn apply_calib(&self, m: &Model, h: &Tensor, taps: &CalibTaps) -> Tensor;

    /// Rotates a tap into this layer's input gauge, when present.
    fn tap_gauge(&self, h: &Tensor) -> Tensor {
        h.clone()
    }
}

/// Dense SwiGLU feed-forward block.
#[derive(Weights)]
pub struct DenseMlp {
    #[flatten]
    pub mlp: Swiglu,
}

impl Routed for DenseMlp {
    const FIELD: &'static str = "mlp";
    const KIND: Composite = Composite::Mlp;

    fn apply_calib(&self, _: &Model, h: &Tensor, taps: &CalibTaps) -> Tensor {
        let [out, inner] = self.mlp.eval_tapped(h);
        taps.note(CalibTap::DenseDownIn, &inner);
        out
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
    const FIELD: &'static str = "moe";
    const KIND: Composite = Composite::Moe;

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
    Linear(Box<DeltaNet>),
    Full(Box<FullAttn>),
}

struct Layer<R: Routed> {
    ple: Option<PleBlock>,
    attn_hc: HyperConn,
    mixer: Mixer,
    mlp_hc: HyperConn,
    ffn: R,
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
                Mixing::Full => {
                    path.push(PathSeg::Field("attn".into()));
                    let full = Full::declare(m, &mut path, &[]);
                    let indexer = c.qsa.map(|_| part(m, &mut path, "indexer", &[]));
                    path.pop();
                    Mixer::Full(Box::new(FullAttn { full, indexer }))
                }
            };
            let mlp_hc = part(m, &mut path, "mlp_hc", &[]);
            let ffn = part(m, &mut path, R::FIELD, &[]);
            layers.push(Layer {
                ple,
                attn_hc,
                mixer,
                mlp_hc,
                ffn,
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
    Linear([Kept; 4]),
    Full {
        k: Kept,
        v: Kept,
        index: Option<Kept>,
    },
}

struct StepState<'a> {
    slots: &'a Tensor,
    /// Layers whose mean hidden row the step also returns.
    taps: &'a [u64],
    ple: Option<Kept>,
    mrope: Option<Kept>,
    layers: Vec<LayerCache>,
}

/// Runs all layers and returns logits, with optional taps.
#[allow(clippy::too_many_arguments)]
fn run<R: Routed>(
    m: &Model,
    c: &Config,
    w: &Qwen4Exp<R>,
    [tokens, positions]: [&Tensor; 2],
    ple_in: Option<&Tensor>,
    vis: Option<&[Tensor; 3]>,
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
        let base_x = m.embed(tokens, &w.embed);
        let base_x = match vis {
            Some([_, embeds, mask]) => base_x.mul(&mask.expand(axis, Hidden)).add(embeds),
            None => base_x,
        };
        let mut hyper = base_x
            .reshape(cat(&lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        let mrope_keys = match (vis.map(|v| &v[0]), step) {
            (Some(mr), Some(s)) => s.mrope.as_ref().map(|k| mr.append(k, [s.slots, positions])),
            (Some(mr), None) if c.qsa.is_some() && c.rotary > 0 => Some(mr.clone()),
            _ => None,
        };
        let pass = Pass {
            m,
            c,
            pos: positions,
            mrope: vis.map(|v| (&v[0], mrope_keys.as_ref())),
            lead: &lead,
        };
        for (i, l) in w.layers.iter().enumerate() {
            let [next] = m.composite(Composite::Layer, || {
                let mut h_in = hyper.clone();
                if let Some(ple) = &l.ple {
                    let ple_emb = ple_in.expect("ple port present");
                    let ple_step =
                        step.and_then(|s| s.ple.as_ref().map(|k| (k, [s.slots, positions])));
                    h_in = ple.apply(c, &h_in, ple_emb, &lead, ple_step);
                }
                let [mixed, inj] = l.attn_hc.pre(&h_in, &lead, c.hc_count, c.eps);
                let [attn_out] = m.composite(Composite::Attention, || {
                    let out = match (&l.mixer, step.map(|s| (&s.layers[i], s.slots))) {
                        (Mixer::Linear(net), Some((LayerCache::Linear(st), sl))) => {
                            pass.gdn(net, &mixed, Some((st, sl)))
                        }
                        (Mixer::Linear(net), None) => pass.gdn(net, &mixed, None),
                        (Mixer::Full(attn), Some((LayerCache::Full { k, v, index }, sl))) => {
                            pass.full(attn, &mixed, Some((k, v, index.as_ref(), sl)))
                        }
                        (Mixer::Full(attn), None) => pass.full(attn, &mixed, None),
                        _ => unreachable!("layer cache matches mixer"),
                    };
                    [out]
                });
                let mid = hc_post(&h_in, &attn_out, &inj, &lead, HC);
                let [mlp_in, mlp_inj] = l.mlp_hc.pre(&mid, &lead, c.hc_count, c.eps);
                calib.note(CalibTap::MlpIn, &mlp_in);
                let [mlp_out] = m.composite(R::KIND, || [l.ffn.apply_calib(m, &mlp_in, calib)]);
                [hc_post(&mid, &mlp_out, &mlp_inj, &lead, HC)]
            });
            hyper = next;
            if !taps.is_empty() {
                let plain_id = i as u64 + 1;
                let gauge_id = 1000 + plain_id;
                if taps.contains(&plain_id) {
                    sink.record(plain_id, &hyper.mean(axis));
                }
                if taps.contains(&gauge_id) {
                    sink.record(gauge_id, &l.ffn.tap_gauge(&hyper.mean(axis)));
                }
            }
        }
        let h = w.final_hc.apply(&hyper, &lead, c.hc_count, c.eps);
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

fn forward_entry(m: &Model, c: &Config) -> ([Tensor; 2], Option<Tensor>, Option<[Tensor; 3]>) {
    let mut ports = vec![
        port(Role::Tokens, [Seqs, Context], DType::U32),
        port(Role::Positions, [Seqs, Context], DType::U32),
    ];
    if c.ple.is_some() {
        ports.push(port(Role::Ple, [Seqs, Context, PLE_DIM], DType::F32));
    }
    if c.multimodal {
        push_visual(&mut ports, &rows([]), true);
    }
    let mut ins = m.entry_many(EntryKind::Forward, &ports).into_iter();
    let mut next = || ins.next().unwrap();
    let base = [next(), next()];
    let ple = c.ple.map(|_| next());
    let vis = c.multimodal.then(|| [next(), next(), next()]);
    (base, ple, vis)
}

fn traced<R: Routed>(c: &Config, calib: CalibTaps) -> Graph {
    let m = Model::new(c.dims());
    let w = Qwen4Exp::<R>::declare(&m, c);
    let ([tokens, positions], ple, vis) = forward_entry(&m, c);
    let inputs = [&tokens, &positions];
    let (logits, _) = run(&m, c, &w, inputs, ple.as_ref(), vis.as_ref(), None, &calib);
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
    let ple = c.ple.map(|_| port(Role::Ple, [Rows, PLE_DIM], DType::F32));
    let masked = c.stack.steps == Steps::Masked;
    let ([tokens, positions, slots], ple_in, vis, allowed) =
        step_ports_vis(&m, masked, ple, c.multimodal, true);
    let vis = vis.map(|(mr, e, mk)| [mr.expect("mrope"), e, mk]);
    let ple_state = c.ple.map(|_| {
        m.kept(TensorType::new(
            vec![Seqs.into(), PLE_HIST.into(), HC * Hidden],
            DType::F32,
        ))
    });
    let has_qsa = c.qsa.is_some() && c.rotary > 0 && c.layers.contains(&Mixing::Full);
    let mrope_state =
        (c.multimodal && has_qsa).then(|| m.kept(TensorType::new(rows([3u64.into()]), DType::U32)));
    let key_width = KEY_HEADS * KEY_DIM;
    let val_width = VALUE_HEADS * VALUE_DIM;
    let mut layers = Vec::with_capacity(c.layers.len());
    for kind in &c.layers {
        layers.push(match kind {
            Mixing::Linear => {
                let k_conv = TensorType::new(
                    vec![Seqs.into(), GDN_HIST.into(), key_width.clone()],
                    DType::F32,
                );
                let v_conv = TensorType::new(
                    vec![Seqs.into(), GDN_HIST.into(), val_width.clone()],
                    DType::F32,
                );
                let delta = TensorType::new(
                    vec![
                        Seqs.into(),
                        VALUE_HEADS.into(),
                        KEY_DIM.into(),
                        VALUE_DIM.into(),
                    ],
                    DType::F32,
                );
                LayerCache::Linear([
                    m.kept(k_conv.clone()),
                    m.kept(k_conv),
                    m.kept(v_conv),
                    m.kept(delta),
                ])
            }
            Mixing::Full => LayerCache::Full {
                k: m.kept(TensorType::new(
                    rows([KvHeads.into(), HeadDim.into()]),
                    DType::F32,
                )),
                v: m.kept(TensorType::new(
                    rows([KvHeads.into(), HeadDim.into()]),
                    DType::F32,
                )),
                index: c
                    .qsa
                    .map(|_| m.kept(TensorType::new(rows([INDEX_DIM.into()]), DType::F32))),
            },
        });
    }
    let state = StepState {
        slots: &slots,
        taps: &c.stack.taps,
        ple: ple_state,
        mrope: mrope_state,
        layers,
    };
    let (logits, taps) = run(
        &m,
        c,
        &w,
        [&tokens, &positions],
        ple_in.as_ref(),
        vis.as_ref(),
        Some(&state),
        &CalibTaps::default(),
    );
    pick(&m, &logits, allowed.as_ref(), taps.as_ref())
}

crate::preset::traced!(
    "qwen4_dense",
    Config::dense_tiny,
    Config::qwen4_27b,
    [DenseMlp]
);
