//! DeepSeek-style decoders: low-rank attention, MoE, indexed keys.

use crate::shared::{
    Attend, CalibTaps, CodedExperts, Dense, ExpertSet, NOPE, PlainExperts, ROPE, Stack, Steps,
    Swiglu, TapSink, routed_calib, rows,
};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, CalibTap, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear,
    Mask, Model, Norm, Pairs, Port, Role, Shape, Size, Tensor, TensorType, Vector, Weights,
};
use tessera_trace::{mask_port, pick, tokens};

/// Width of the low-rank query.
const Q_LATENT: DimName = DimName::named("QLatent");
/// Width of the low-rank keys and values.
const LATENT: DimName = DimName::named("Latent");
/// A dense layer's MLP width. Experts use `Ffn`.
const DENSE_FFN: DimName = DimName::named("DenseFfn");
const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
/// Unrotated tail of an indexer key or query.
const INDEX_NOPE: DimName = DimName::named("IndexNope");
/// Keys an indexer keeps for each query.
const INDEX_KEEP: DimName = DimName::named("IndexKeep");
const DENSE_LAYERS: DimName = DimName::named("DenseLayers");
const MOE_LAYERS: DimName = DimName::named("MoeLayers");
/// Layers that run their own indexer.
pub(crate) const INDEX_LAYERS: DimName = DimName::named("IndexLayers");

#[derive(Clone)]
pub struct Config {
    /// Its `ffn` is an expert's width. Values use `head_dim`.
    pub stack: Stack,
    /// Leading layers with a dense MLP.
    pub dense_layers: u64,
    /// A head's unrotated key width, and its rotated width.
    pub nope: u64,
    pub rope: u64,
    pub rope_theta: f32,
    pub q_latent: u64,
    pub latent: u64,
    pub dense_ffn: u64,
    pub experts: u64,
    pub top_k: u64,
    pub route_scale: f32,
    /// Some layers score keys first. None read them all.
    pub index: Option<Index>,
    pub eps: f32,
    /// Exposes visual embedding splice ports before layer 0.
    pub multimodal: bool,
}

/// The indexer's shape, and which layers run one.
#[derive(Clone, Copy)]
pub struct Index {
    pub heads: u64,
    pub dim: u64,
    pub keep: u64,
    /// Past the dense layers, every n-th layer indexes.
    pub every: u64,
    /// Interleaved RoPE pairs when true, split halves otherwise.
    pub rope_interleave: bool,
}

impl Config {
    /// GLM-5.3 at its released sizes.
    pub fn glm53(max_seqs: u64, max_context: u64) -> Self {
        let sizes = [154_880, 6144, 78, 64, 256, 2048];
        let index = Index {
            heads: 32,
            dim: 128,
            keep: 2048,
            every: 4,
            rope_interleave: true,
        };
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            dense_layers: 3,
            nope: 192,
            rope: 64,
            rope_theta: 8e6,
            q_latent: 2048,
            latent: 512,
            dense_ffn: 12_288,
            experts: 256,
            top_k: 8,
            route_scale: 2.5,
            index: Some(index),
            eps: 1e-5,
            multimodal: false,
        }
    }

    /// DeepSeek-V3 at its released sizes. Experts are picked without groups.
    pub fn deepseek_v3(max_seqs: u64, max_context: u64) -> Self {
        let sizes = [129_280, 7168, 61, 128, 128, 2048];
        Self {
            stack: Stack::sized(sizes, max_seqs, max_context),
            dense_layers: 3,
            nope: 128,
            rope: 64,
            rope_theta: 1e4,
            q_latent: 1536,
            latent: 512,
            dense_ffn: 18_432,
            experts: 256,
            top_k: 8,
            route_scale: 2.5,
            index: None,
            eps: 1e-6,
            multimodal: false,
        }
    }

    /// Three layers of low-rank attention. Weight rows hold whole blocks.
    pub fn deepseek_small() -> Self {
        Self {
            stack: Stack::sized([64, 64, 3, 2, 32, 32], 4, 16),
            dense_layers: 1,
            nope: 16,
            rope: 16,
            rope_theta: 1e4,
            q_latent: 32,
            latent: 32,
            dense_ffn: 64,
            experts: 32,
            top_k: 2,
            route_scale: 2.5,
            index: None,
            eps: 1e-6,
            multimodal: false,
        }
    }

    /// One dense layer, two routed. The middle reuses picked keys.
    pub fn glm53_small() -> Self {
        let index = Index {
            heads: 2,
            dim: 32,
            keep: 4,
            every: 2,
            rope_interleave: true,
        };
        // Rotations turn 128 channels at a time.
        Self {
            stack: Stack::sized([64, 128, 3, 2, 32, 128], 4, 16),
            index: Some(index),
            ..Self::deepseek_small()
        }
    }

    /// Whether layer `l` picks keys. Others reuse the last pick.
    pub fn indexes(&self, l: u64) -> bool {
        let Some(index) = &self.index else {
            return false;
        };
        let dense = self.dense_layers;
        l < dense || (l + 1 - dense).is_multiple_of(index.every)
    }

    pub fn dims(&self) -> Vec<Dim> {
        let layers = self.stack.layers;
        let indexing = (0..layers).filter(|&l| self.indexes(l)).count();
        let mut own = vec![
            (NOPE, self.nope),
            (ROPE, self.rope),
            (Q_LATENT, self.q_latent),
            (LATENT, self.latent),
            (DENSE_FFN, self.dense_ffn),
            (Experts, self.experts),
            (TopK, self.top_k),
            (DENSE_LAYERS, self.dense_layers),
            (MOE_LAYERS, layers - self.dense_layers),
            (INDEX_LAYERS, indexing as u64),
        ];
        if let Some(i) = &self.index {
            own.extend([
                (INDEX_HEADS, i.heads),
                (INDEX_DIM, i.dim),
                (INDEX_KEEP, i.keep),
            ]);
            if self.rope > 0 && i.dim > self.rope {
                own.push((INDEX_NOPE, i.dim - self.rope));
            }
        }
        self.stack.dims(&own)
    }
}

#[derive(Weights)]
pub struct Attention {
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Q_LATENT)]
    pub q_a: Linear,
    #[shape(Q_LATENT)]
    pub q_norm: Norm,
    #[shape(Q_LATENT, Heads * (NOPE + ROPE))]
    pub q_b: Linear,
    #[shape(Hidden, LATENT + ROPE)]
    pub kv_a: Linear,
    #[shape(LATENT)]
    pub kv_norm: Norm,
    /// Per head: an unrotated key part, then a value.
    #[shape(LATENT, Heads * (NOPE + HeadDim))]
    pub kv_b: Linear,
    #[shape(Heads * HeadDim, Hidden)]
    pub o: Linear,
}

/// Scores every key cheaply, so attention reads only the best.
#[derive(Weights)]
pub struct Indexer {
    #[shape(Q_LATENT, INDEX_HEADS * INDEX_DIM)]
    pub wq: Linear,
    #[shape(Hidden, INDEX_DIM)]
    pub wk: Linear,
    #[shape(INDEX_DIM)]
    pub k_norm: Norm,
    #[shape(INDEX_DIM)]
    pub k_bias: Vector,
    #[shape(Hidden, INDEX_HEADS)]
    pub weights: Linear,
}

/// Routed experts stored as `E`, and a shared one.
#[derive(Weights)]
pub struct MoeOf<E: ExpertSet> {
    #[shape(Hidden, Experts)]
    pub router: Linear,
    /// Added to scores for the pick only.
    #[shape(Experts)]
    pub router_bias: Vector,
    #[flatten]
    pub experts: E,
    pub shared: Swiglu,
}

pub type Moe = MoeOf<PlainExperts>;
pub type RotatedMoe = MoeOf<CodedExperts>;

/// Layer `l` uses `dense[l]`, or `moe[l - DENSE_LAYERS]`.
#[derive(Weights)]
pub struct MlaBody<R: Routed> {
    #[shape(Layers)]
    pub attn: Vec<Attention>,
    /// One per indexing layer, in layer order.
    #[shape(INDEX_LAYERS)]
    pub indexers: Vec<Indexer>,
    #[shape(Layers, Hidden)]
    pub mlp_norm: Vec<Norm>,
    #[shape(DENSE_LAYERS, Hidden, DENSE_FFN)]
    pub dense: Vec<Swiglu>,
    #[shape(MOE_LAYERS)]
    pub moe: Vec<R>,
    #[shape(Hidden)]
    pub norm: Norm,
    #[shape(Hidden, Vocab)]
    pub head: Linear,
}

/// Full MLA weights including device token embeddings.
#[derive(Weights)]
pub struct Mla<R: Routed> {
    #[shape(Vocab, Hidden)]
    pub embed: Embed,
    #[flatten]
    pub body: MlaBody<R>,
}

/// One layer's kept KV cache and optional index keys.
struct Cache {
    kv: Kept,
    index: Option<Kept>,
}

/// The keys a layer reads.
enum Keys<'a> {
    All,
    /// Keys an earlier layer picked.
    Given(Tensor),
    /// Keys this indexer picks.
    Pick(&'a Indexer),
}

/// State one pass over the layers shares.
struct Pass<'a> {
    m: &'a Model,
    c: &'a Config,
    positions: &'a Tensor,
    /// Host-backed token embeddings when `Role::Ple` replaces `embed`.
    ple: Option<&'a Tensor>,
    /// Optional visual embeddings and keep mask (`1` text, `0` visual).
    visual: Option<(&'a Tensor, &'a Tensor)>,
    /// When stepping: each row's slot, and every layer's kept rows.
    step: Option<(&'a Tensor, Vec<Cache>)>,
    /// Calibration taps recorded during tracing.
    calib: CalibTaps,
}

pub fn forward<R: Routed>(
    m: &Model,
    c: &Config,
    w: &Mla<R>,
    tokens: &Tensor,
    positions: &Tensor,
) -> Tensor {
    let pass = Pass {
        m,
        c,
        positions,
        ple: None,
        visual: None,
        step: None,
        calib: CalibTaps::default(),
    };
    pass.logits(&w.body, Some(&w.embed), tokens)
}

impl Pass<'_> {
    fn note(&self, tap: CalibTap, t: &Tensor) {
        self.calib.note(tap, t);
    }

    fn logits<R: Routed>(&self, w: &MlaBody<R>, embed: Option<&Embed>, tokens: &Tensor) -> Tensor {
        self.logits_taps(w, embed, tokens, &[]).0
    }

    /// Logits, and joined tapped layers when requested.
    fn logits_taps<R: Routed>(
        &self,
        w: &MlaBody<R>,
        embed: Option<&Embed>,
        tokens: &Tensor,
        layers: &[u64],
    ) -> (Tensor, Option<Tensor>) {
        if layers.is_empty() {
            let [logits] = self.m.composite(Composite::Model, || {
                let x = self.trunk(w, embed, tokens, |_, _| {});
                [x.rms_norm(&w.norm, self.c.eps).matmul(&w.head)]
            });
            return (logits, None);
        }
        let [logits, tapped] = self.m.composite(Composite::Model, || {
            let mut sink = TapSink::new(layers);
            let x = self.trunk(w, embed, tokens, |at, row| sink.record(at, row));
            let h = x.rms_norm(&w.norm, self.c.eps);
            sink.record(self.c.stack.layers + 1, &h);
            let logits = h.matmul(&w.head);
            [logits, sink.join().expect("tap layers")]
        });
        (logits, Some(tapped))
    }

    /// The residual rows. `tap` sees each layer's, counting from 1.
    fn trunk<R: Routed>(
        &self,
        w: &MlaBody<R>,
        embed: Option<&Embed>,
        tokens: &Tensor,
        mut tap: impl FnMut(u64, &Tensor),
    ) -> Tensor {
        let (m, c) = (self.m, self.c);
        let base_emb = match self.ple {
            Some(p) => p.clone(),
            None => m.embed(tokens, embed.expect("embed")),
        };
        let axis = self.lead([]).len() as u32;
        let mut x = match self.visual {
            Some((embeds, mask)) => base_emb.mul(&mask.expand(axis, Hidden)).add(embeds),
            None => base_emb,
        };
        let mut indexers = w.indexers.iter();
        let mut keys: Option<Tensor> = None;
        for l in 0..w.attn.len() {
            let reused = keys.clone().filter(|_| !c.indexes(l as u64));
            let read = match (reused, &c.index) {
                (Some(k), _) => Keys::Given(k),
                (None, None) => Keys::All,
                (None, Some(_)) => {
                    Keys::Pick(indexers.next().expect("an indexer per indexing layer"))
                }
            };
            let picks = matches!(read, Keys::Pick(_));
            let layer = || self.layer(w, l, &x, read);
            let (out, picked) = self.region(Composite::Layer, picks, layer);
            x = out;
            keys = picked.or(keys);
            tap(l as u64 + 1, &x);
        }
        x
    }

    /// One decoder layer, and the keys its attention picked.
    fn layer<R: Routed>(
        &self,
        w: &MlaBody<R>,
        l: usize,
        x: &Tensor,
        read: Keys,
    ) -> (Tensor, Option<Tensor>) {
        let (m, c, a) = (self.m, self.c, &w.attn[l]);
        let h = x.rms_norm(&a.norm, c.eps);
        self.note(CalibTap::AttnIn, &h);
        let picks = matches!(read, Keys::Pick(_));
        let attend = || self.mla(l, a, &h, read);
        let (attn, keys) = self.region(Composite::Attention, picks, attend);
        let x = x.add(&attn);
        let h = x.rms_norm(&w.mlp_norm[l], c.eps);
        self.note(CalibTap::MlpIn, &h);
        let [mlp] = match l.checked_sub(w.dense.len()) {
            None => m.composite(Composite::Mlp, || {
                let [out, inner] = w.dense[l].eval_tapped(&h);
                self.note(CalibTap::DenseDownIn, &inner);
                [out]
            }),
            Some(i) => m.composite(Composite::Moe, || {
                [w.moe[i].apply_calib(m, c, &h, &self.calib)]
            }),
        };
        (x.add(&mlp), keys)
    }

    /// `body` as a `kind` region. Picked keys are output two.
    fn region(
        &self,
        kind: Composite,
        picks: bool,
        body: impl FnOnce() -> (Tensor, Option<Tensor>),
    ) -> (Tensor, Option<Tensor>) {
        if !picks {
            let [out] = self.m.composite(kind, || [body().0]);
            return (out, None);
        }
        let [out, keys] = self.m.composite(kind, || {
            let (out, keys) = body();
            [out, keys.expect("picked keys")]
        });
        (out, Some(keys))
    }

    /// The axes before a row's features: `[Seqs, Context]`, or `[Rows]`.
    fn lead(&self, rest: impl IntoIterator<Item = DimExpr>) -> Vec<DimExpr> {
        let lead = match self.step {
            Some(_) => vec![Rows.into()],
            None => rows([]),
        };
        lead.into_iter().chain(rest).collect()
    }

    /// The output, and the keys it picked, if any.
    fn mla(&self, l: usize, w: &Attention, h: &Tensor, read: Keys) -> (Tensor, Option<Tensor>) {
        let (m, c) = (self.m, self.c);
        let feature = self.lead([]).len() as u32;
        let shape = [Heads.into(), Heads.into(), HeadDim.into()];
        let heads = Attend::new(&w.o, self.lead([]), shape);
        let turn = |t: Tensor| t.rope(self.positions, c.rope_theta, Pairs::Adjacent);
        let qa = h.matmul(&w.q_a);
        let kv = h.matmul(&w.kv_a);
        let idx_k = match read {
            Keys::Pick(ix) => Some(h.matmul(&ix.wk)),
            _ => None,
        };
        let qr = qa.rms_norm(&w.q_norm, c.eps);
        self.note(CalibTap::QResid, &qr);
        let keys = match read {
            Keys::All => None,
            Keys::Given(k) => Some(k),
            Keys::Pick(ix) => Some(self.pick_keys(l, ix, &qr, h, idx_k.expect("picked indexer"))),
        };
        let q = heads.split(qr.matmul(&w.q_b), Heads, NOPE + ROPE);
        let head = feature + 1;
        let (nope, rope) = (q.slice(head, 0u64, NOPE), turn(q.slice(head, NOPE, ROPE)));
        let latent = kv.slice(feature, 0u64, LATENT).rms_norm(&w.kv_norm, c.eps);
        self.note(CalibTap::KvLatent, &latent);
        // Every head shares one rotary key part.
        let shared = turn(kv.slice(feature, LATENT, ROPE));
        let scale = 1.0 / ((c.nope + c.rope) as f32).sqrt();
        let out = match &self.step {
            None => {
                let q = nope.concat(&rope);
                let [k, v] = keys_values(w, &latent, &shared);
                m.attend(Mask::Causal, scale, [&q, &k, &v], keys.as_ref())
            }
            Some((slots, caches)) => {
                let by = [*slots, self.positions];
                let kv_row = latent
                    .concat(&shared)
                    .reshape(self.lead([DimExpr::Const(1), LATENT + ROPE]));
                let k = kv_row.append(&caches[l].kv, by);
                absorbed(m, w, [&nope, &rope], &k, (scale, by), keys.as_ref())
            }
        };
        let o_in = heads.merge_in(out);
        self.note(CalibTap::OIn, &o_in);
        (w.o.apply(&o_in), keys)
    }

    /// Rotates the rotary prefix of an indexer tensor.
    fn turn_index(&self, t: Tensor, index: &Index) -> Tensor {
        let c = self.c;
        if c.rope == 0 || c.rope > index.dim {
            return t;
        }
        let pairs = match index.rope_interleave {
            true => Pairs::Adjacent,
            false => Pairs::Halves,
        };
        if c.rope == index.dim {
            return t.rope(self.positions, c.rope_theta, pairs);
        }
        let last = t.ty().rank() as u32 - 1;
        let front = t
            .slice(last, 0u64, ROPE)
            .rope(self.positions, c.rope_theta, pairs);
        let back = t.slice(last, ROPE, INDEX_NOPE);
        front.concat(&back)
    }

    /// Each query's best `INDEX_KEEP` visible keys.
    fn pick_keys(&self, l: usize, w: &Indexer, qr: &Tensor, h: &Tensor, k_proj: Tensor) -> Tensor {
        let c = self.c;
        let ix = c.index.as_ref().expect("an indexer config");
        let q = qr
            .matmul(&w.wq)
            .reshape(self.lead([INDEX_HEADS.into(), INDEX_DIM.into()]));
        let q = self.turn_index(q, ix);
        let k = k_proj.center().rms_norm(&w.k_norm, c.eps);
        let k = self.turn_index(k.add_vector(&w.k_bias), ix);
        // A step reads its slot's kept keys.
        let k = match &self.step {
            None => k,
            Some((slots, caches)) => {
                let kept = caches[l].index.as_ref().expect("an index cache");
                k.append(kept, [*slots, self.positions]).gather(slots)
            }
        };
        // Per query: one score for each head and key.
        let hits = q.matmul_rows(&k).act(Act::Relu);
        let by_head = h
            .matmul(&w.weights)
            .reshape(self.lead([DimExpr::Const(1), INDEX_HEADS.into()]));
        let rank = self.lead([]).len() as u32 + 2;
        let swap: Vec<u32> = (0..rank - 2).chain([rank - 1, rank - 2]).collect();
        let scores = hits.permute(&swap).matmul_rows(&by_head);
        let scores = scores.reshape(self.lead([Context.into()]));
        let seen = match self.step {
            Some(_) => scores.causal(self.positions),
            None => scores.mask(Mask::Causal),
        };
        seen.top_k(INDEX_KEEP)
    }
}

/// Per-head keys and values from latents and rotary keys.
fn keys_values(w: &Attention, latent: &Tensor, shared: &Tensor) -> [Tensor; 2] {
    let per_head = latent
        .matmul(&w.kv_b)
        .reshape(rows([Heads.into(), NOPE + HeadDim]));
    let one = rows([DimExpr::Const(1), ROPE.into()]);
    let shared = shared.reshape(one).expand(2, Heads);
    let k = per_head.slice(3, 0u64, NOPE).concat(&shared);
    [k, per_head.slice(3, NOPE, HeadDim)]
}

/// Attention over latent keys, with `kv_b` folded into each side.
fn absorbed(
    m: &Model,
    w: &Attention,
    [nope, rope]: [&Tensor; 2],
    keys: &Tensor,
    (scale, by): (f32, [&Tensor; 2]),
    picked: Option<&Tensor>,
) -> Tensor {
    // Per head: key rows, then value rows, one view each.
    let set = || {
        w.kv_b
            .stored()
            .reshape(vec![Heads.into(), NOPE + HeadDim, LATENT.into()])
    };
    let swap = [1, 0, 2];
    let to_latent = set().slice(1, 0u64, NOPE).permute(&[0, 2, 1]);
    let q = nope.permute(&swap).matmul_rows(&to_latent).permute(&swap);
    let q = q.concat(rope);
    // One key head serves every query head.
    let out = m.attend_rows(Mask::Causal, scale, [&q, keys, keys], by, picked);
    let out = out.slice(2, 0u64, LATENT).permute(&swap);
    out.matmul_rows(&set().slice(1, NOPE, HeadDim))
        .permute(&swap)
}

/// Routed experts and a shared one, however they are stored.
pub trait Routed: Weights {
    /// The block's output, recording calibration taps in `taps`.
    fn apply_calib(&self, m: &Model, c: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor;

    fn apply(&self, m: &Model, c: &Config, h: &Tensor) -> Tensor {
        self.apply_calib(m, c, h, &CalibTaps::default())
    }
}

/// Each row's top experts, and their weights.
fn route(c: &Config, router: &Linear, bias: &Vector, h: &Tensor) -> [Tensor; 2] {
    let scores = h.matmul(router).act(Act::Sigmoid);
    let ids = scores.add_vector(bias).top_k(TopK);
    let gates = scores.take(&ids).unit_sum().scale(c.route_scale);
    [ids, gates]
}

impl<E: ExpertSet> Routed for MoeOf<E> {
    /// Each row's top experts, weighted, plus the shared expert.
    fn apply_calib(&self, m: &Model, c: &Config, h: &Tensor, taps: &CalibTaps) -> Tensor {
        let picks = route(c, &self.router, &self.router_bias, h);
        let shared = || self.shared.eval_tapped(h);
        routed_calib(m, &self.experts, h, picks, shared, taps)
    }
}

crate::preset::traced!(
    "deepseek",
    Config::deepseek_small,
    Config::deepseek_v3,
    [Moe]
);
crate::preset::traced!("glm53", Config::glm53_small, Config::glm53, [RotatedMoe]);

fn port(role: Role, shape: impl Into<Shape>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

/// One forward entry: tokens and positions in, logits out.
pub fn program<R: Routed>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: Mla<R> = tessera_trace::declare(&m);
    if !c.multimodal {
        let [tokens, positions] = tokens(&m);
        let logits = forward(&m, c, &w, &tokens, &positions);
        return m.finish([(Role::Logits, &logits)]);
    }
    let [tokens, positions, embeds, mask] = m.entry(
        EntryKind::Forward,
        [
            port(Role::Tokens, [Seqs, Context], DType::U32),
            port(Role::Positions, [Seqs, Context], DType::U32),
            port(Role::Visual, [Seqs, Context, Hidden], DType::F32),
            port(
                Role::VisualMask,
                vec![Seqs.into(), Context.into(), 1u64.into()],
                DType::F32,
            ),
        ],
    );
    let pass = Pass {
        m: &m,
        c,
        positions: &positions,
        ple: None,
        visual: Some((&embeds, &mask)),
        step: None,
        calib: CalibTaps::default(),
    };
    let logits = pass.logits(&w.body, Some(&w.embed), &tokens);
    m.finish([(Role::Logits, &logits)])
}

/// Forward graph with per-layer calibration Gram taps as outputs.
pub fn calib_program<R: Routed>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: Mla<R> = tessera_trace::declare(&m);
    let [tokens, positions] = tokens(&m);
    let pass = Pass {
        m: &m,
        c,
        positions: &positions,
        ple: None,
        visual: None,
        step: None,
        calib: CalibTaps::on(),
    };
    let logits = pass.logits(&w.body, Some(&w.embed), &tokens);
    pass.calib.finish(&m, &logits)
}

/// One step entry: rows in, each row's likeliest token out.
pub fn stepper<R: Routed>(c: &Config) -> Graph {
    stepper_of::<R>(c, false)
}

/// Step entry reading token embeddings from host `Role::Ple`.
pub fn stepper_host_embed<R: Routed>(c: &Config) -> Graph {
    stepper_of::<R>(c, true)
}

fn stepper_of<R: Routed>(c: &Config, host_embed: bool) -> Graph {
    let mut dims = c.dims();
    let size = Size::Bounded(c.stack.max_context);
    dims.push(Dim { name: Rows, size });
    let m = Model::new(dims);
    let (embed, body) = if host_embed {
        (None, tessera_trace::declare::<MlaBody<R>>(&m))
    } else {
        let w: Mla<R> = tessera_trace::declare(&m);
        (Some(w.embed), w.body)
    };
    let masked = c.stack.steps == Steps::Masked;
    let mut ports = vec![
        port(Role::Tokens, [Rows], DType::U32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
    ];
    if host_embed {
        ports.push(port(Role::Ple, [Rows, Hidden], DType::F32));
    }
    let vis_at = ports.len();
    if c.multimodal {
        ports.push(port(Role::Visual, [Rows, Hidden], DType::F32));
        ports.push(port(
            Role::VisualMask,
            vec![Rows.into(), 1u64.into()],
            DType::F32,
        ));
    }
    if masked {
        ports.push(mask_port());
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let ple = host_embed.then(|| &ins[3]);
    let visual = c.multimodal.then(|| (&ins[vis_at], &ins[vis_at + 1]));
    let allowed = masked.then(|| ins.last().expect("mask port"));
    let kv_ty = TensorType::new(rows([DimExpr::Const(1), LATENT + ROPE]), DType::F32);
    let idx_ty = TensorType::new(rows([INDEX_DIM.into()]), DType::F32);
    let cache = |l| Cache {
        kv: m.kept(kv_ty.clone()),
        index: c.indexes(l).then(|| m.kept(idx_ty.clone())),
    };
    let pass = Pass {
        m: &m,
        c,
        positions: &ins[1],
        ple,
        visual,
        step: Some((&ins[2], (0..c.stack.layers).map(cache).collect())),
        calib: CalibTaps::default(),
    };
    let (logits, taps) = pass.logits_taps(&body, embed.as_ref(), &ins[0], &c.stack.taps);
    if c.stack.taps.is_empty() {
        return pick(&m, &logits, allowed, taps.as_ref());
    }
    let _ = pick(&m, &logits, allowed, taps.as_ref());
    // Shared unembed entry for headless MTP drafting.
    let [h_in] = m.entry(
        EntryKind::Forward,
        [port(Role::Taps, [Rows, Hidden], DType::F32)],
    );
    let head_logits = h_in.matmul(&body.head);
    let head_ids = head_logits.top_k(1u64).reshape([Rows]);
    m.finish([(Role::Tokens, &head_ids), (Role::Logits, &head_logits)])
}

/// One cached MLA and MoE layer pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_layer<R: Routed>(
    m: &Model,
    c: &Config,
    attn: &Attention,
    indexer: Option<&Indexer>,
    mlp_norm: &Norm,
    moe: &R,
    x: &Tensor,
    positions: &Tensor,
    slots: &Tensor,
) -> Tensor {
    let kv_ty = TensorType::new(rows([DimExpr::Const(1), LATENT + ROPE]), DType::F32);
    let idx_ty = TensorType::new(rows([INDEX_DIM.into()]), DType::F32);
    let cache = Cache {
        kv: m.kept(kv_ty),
        index: indexer.is_some().then(|| m.kept(idx_ty)),
    };
    let pass = Pass {
        m,
        c,
        positions,
        ple: None,
        visual: None,
        step: Some((slots, vec![cache])),
        calib: CalibTaps::default(),
    };
    let read = match indexer {
        Some(ix) => Keys::Pick(ix),
        None => Keys::All,
    };
    let [out] = m.composite(Composite::Layer, || {
        let h = x.rms_norm(&attn.norm, c.eps);
        let [a] = m.composite(Composite::Attention, || [pass.mla(0, attn, &h, read).0]);
        let x = x.add(&a);
        let h = x.rms_norm(mlp_norm, c.eps);
        let [mlp] = m.composite(Composite::Moe, || [moe.apply(m, c, &h)]);
        [x.add(&mlp)]
    });
    out
}
