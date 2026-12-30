//! FLUX.2's flow transformer: double-stream blocks, then single-stream.

use crate::flux3::COND;
use crate::joint::{Joint, joint_entry};
use serde_json::json;
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{join, port, spread};
use tessera_trace::DimName::*;
use tessera_trace::hf::ROPE_THETA;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, EntryKind, Graph, Linear, Mask, Model, Norm, Pairs,
    PathSeg, Role, Tensor, Weights,
};

/// Channels per latent token.
pub const LATENT: u64 = 128;
/// Sinusoid channels the host computes from the timestep.
pub const TIME: u64 = 256;
/// RoPE axes: time, height, width, layer.
pub const AXES: usize = 4;

/// FLUX.2's own sizes.
pub struct Stacks {
    pub double: u64,
    pub single: u64,
    pub theta: f32,
    /// The most reference rows in one launch, or none.
    pub max_cond: u64,
    /// Enables per-key attention logit bias for reference weights.
    pub biased: bool,
    /// Shares `Seqs=1` reference K/V across batched CFG branches.
    pub share_cond: bool,
}

/// The text rows are fixed: image rows start after them.
pub type Config = Joint<Stacks, AXES>;

impl Config {
    /// The transformer `k` describes, `text` rows and up to `max_rows`.
    pub fn read(k: &mut Keys, max_seqs: u64, text: u64, max_rows: u64) -> Self {
        k.fixed("in_channels", json!(LATENT));
        k.fixed("patch_size", json!(1));
        k.fixed("guidance_embeds", json!(false));
        k.fixed("timestep_guidance_channels", json!(TIME));
        let ffn = |hidden: u64, ratio: f32| (hidden as f32 * ratio) as u64;
        let model = |k: &mut Keys| Stacks {
            double: k.need(&["num_layers"]),
            single: k.need(&["num_single_layers"]),
            theta: k.read(&At::top(), ROPE_THETA),
            max_cond: 0,
            biased: false,
            share_cond: false,
        };
        let bounds = [max_seqs, text, max_rows];
        Self::read_with(k, bounds, "joint_attention_dim", ffn, model)
    }

    /// Enables up to `max_cond` in-context reference rows.
    pub fn with_cond(mut self, max_cond: u64) -> Self {
        self.model.max_cond = max_cond;
        if max_cond == 0 {
            self.model.share_cond = false;
        }
        self
    }

    /// Enables per-key attention logit bias for reference weights.
    pub fn with_bias(mut self, biased: bool) -> Self {
        self.model.biased = biased;
        self
    }

    /// Shares `Seqs=1` reference K/V across batched CFG branches.
    pub fn with_shared_cond(mut self, share: bool) -> Self {
        self.model.share_cond = share && self.model.max_cond > 0;
        self
    }

    fn img_rows(&self) -> DimExpr {
        match self.model.max_cond {
            0 => Rows.into(),
            _ => Rows + COND,
        }
    }

    fn joint_rows(&self) -> DimExpr {
        match self.model.max_cond {
            0 => Context + Rows,
            _ => Context + Rows + COND,
        }
    }

    pub fn dims(&self) -> Vec<Dim> {
        let seqs = if self.model.share_cond {
            Dim::fixed(Seqs, self.max_seqs)
        } else {
            Dim::bounded(Seqs, self.max_seqs)
        };
        let mut dims = vec![
            seqs,
            Dim::bounded(Rows, self.max_rows),
            Dim::fixed(Context, self.text),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, self.hidden / self.heads),
            Dim::fixed(Ffn, self.ffn),
            Dim::fixed(Embedding, self.text_dim),
        ];
        if self.model.max_cond > 0 {
            dims.push(Dim::bounded(COND, self.model.max_cond));
        }
        dims
    }
}

/// Separate text and image weights around one joint attention.
#[derive(Weights)]
pub struct Double {
    #[shape(Hidden, Hidden)]
    pub q: Linear,
    #[shape(Hidden, Hidden)]
    pub k: Linear,
    #[shape(Hidden, Hidden)]
    pub v: Linear,
    #[shape(HeadDim)]
    pub q_norm: Norm,
    #[shape(HeadDim)]
    pub k_norm: Norm,
    #[shape(Hidden, Hidden)]
    pub out: Linear,
    #[shape(Hidden, Hidden)]
    pub text_q: Linear,
    #[shape(Hidden, Hidden)]
    pub text_k: Linear,
    #[shape(Hidden, Hidden)]
    pub text_v: Linear,
    #[shape(HeadDim)]
    pub text_q_norm: Norm,
    #[shape(HeadDim)]
    pub text_k_norm: Norm,
    #[shape(Hidden, Hidden)]
    pub text_out: Linear,
    /// Gate rows, then up rows.
    #[shape(Hidden, Ffn * 2)]
    pub ff_in: Linear,
    #[shape(Ffn, Hidden)]
    pub ff_out: Linear,
    #[shape(Hidden, Ffn * 2)]
    pub text_ff_in: Linear,
    #[shape(Ffn, Hidden)]
    pub text_ff_out: Linear,
}

/// One projection feeds attention and the MLP side by side.
#[derive(Weights)]
pub struct Single {
    /// Queries, keys, values, then the MLP's gate and up rows.
    #[shape(Hidden, Hidden * 3 + Ffn * 2)]
    pub fused: Linear,
    #[shape(HeadDim)]
    pub q_norm: Norm,
    #[shape(HeadDim)]
    pub k_norm: Norm,
    #[shape(Hidden + Ffn, Hidden)]
    pub out: Linear,
}

#[derive(Weights)]
pub struct Flux2 {
    #[shape(TIME, Hidden)]
    pub time_in: Linear,
    #[shape(Hidden, Hidden)]
    pub time_out: Linear,
    /// Shift, scale and gate for attention, then for the MLP.
    #[shape(Hidden, Hidden * 6)]
    pub image_mod: Linear,
    #[shape(Hidden, Hidden * 6)]
    pub text_mod: Linear,
    #[shape(Hidden, Hidden * 3)]
    pub single_mod: Linear,
    #[shape(LATENT, Hidden)]
    pub image_in: Linear,
    #[shape(Embedding, Hidden)]
    pub text_in: Linear,
    /// Scale, then shift.
    #[shape(Hidden, Hidden * 2)]
    pub out_mod: Linear,
    #[shape(Hidden, LATENT)]
    pub out: Linear,
}

/// Every weight. Paths name the blocks `double.i` and `single.i`.
pub fn declare(m: &Model, c: &Config) -> (Flux2, Vec<Double>, Vec<Single>) {
    fn each<W: Weights>(m: &Model, name: &str, n: u64) -> Vec<W> {
        let one = |i: u64| {
            let mut path = vec![PathSeg::Field(name.into()), PathSeg::Index(i as u32)];
            W::declare(m, &mut path, &[])
        };
        (0..n).map(one).collect()
    }
    let w: Flux2 = tessera_trace::declare(m);
    (
        w,
        each(m, "double", c.model.double),
        each(m, "single", c.model.single),
    )
}

/// The graph's inputs, one row per canvas.
pub struct Inputs {
    /// Noisy latents, `[Seqs, Rows, LATENT]`.
    pub image: Tensor,
    /// Reference latents, `[Seqs or 1, Cond, LATENT]`.
    pub cond: Option<Tensor>,
    /// Text features, `[Seqs, Context, Embedding]`.
    pub text: Tensor,
    /// The timestep's sinusoids, `[Seqs, TIME]`.
    pub time: Tensor,
    /// Positions on each RoPE axis, text then image rows.
    pub ids: [Tensor; AXES],
    /// Per-key attention logit bias, `[Seqs, joint, 1]`.
    pub bias: Option<Tensor>,
}

fn inputs(m: &Model, c: &Config) -> Inputs {
    if c.model.max_cond == 0 && !c.model.biased {
        let ([image, text], [time], ids) = joint_entry(m, LATENT, TIME);
        return Inputs {
            image,
            cond: None,
            text,
            time,
            ids,
            bias: None,
        };
    }
    let joint = c.joint_rows();
    let mut ports = vec![port(
        Role::Tokens,
        vec![Seqs.into(), Rows.into(), LATENT.into()],
        DType::F32,
    )];
    if c.model.max_cond > 0 {
        let cond_seqs: DimExpr = if c.model.share_cond {
            1u64.into()
        } else {
            Seqs.into()
        };
        ports.push(port(
            Role::Keys,
            vec![cond_seqs, COND.into(), LATENT.into()],
            DType::F32,
        ));
    }
    ports.push(port(
        Role::Keys,
        vec![Seqs.into(), Context.into(), Embedding.into()],
        DType::F32,
    ));
    ports.push(port(Role::Keys, vec![Seqs.into(), TIME.into()], DType::F32));
    for _ in 0..AXES {
        ports.push(port(
            Role::Positions,
            vec![Seqs.into(), joint.clone()],
            DType::U32,
        ));
    }
    if c.model.biased {
        ports.push(port(
            Role::Keys,
            vec![Seqs.into(), joint, 1u64.into()],
            DType::F32,
        ));
    }
    let mut all = m.entry_many(EntryKind::Forward, &ports);
    let bias = c.model.biased.then(|| all.pop().expect("bias"));
    let lead = all.len() - AXES;
    let ids: [Tensor; AXES] = all.split_off(lead).try_into().ok().expect("axis count");
    let mut it = all.into_iter();
    let image = it.next().expect("image");
    let cond = (c.model.max_cond > 0).then(|| it.next().expect("cond"));
    let text = it.next().expect("text");
    let time = it.next().expect("time");
    Inputs {
        image,
        cond,
        text,
        time,
        ids,
        bias,
    }
}

/// One modulation set: rows of shift, scale and gate.
pub(crate) struct Mods<'a> {
    pub(crate) all: &'a Tensor,
    pub(crate) rows: DimExpr,
    pub(crate) eps: f32,
}

impl Mods<'_> {
    pub(crate) fn part(&self, i: u64, hidden: u64) -> Tensor {
        spread(&self.all.slice(1, i * hidden, hidden), self.rows.clone())
    }

    fn part_one(&self, i: u64, hidden: u64) -> Tensor {
        self.all
            .slice(0, 0u64, 1u64)
            .slice(1, i * hidden, hidden)
            .reshape(vec![1u64.into(), 1u64.into(), hidden.into()])
            .expand(1, self.rows.clone())
    }

    /// `(1 + scale) * layer_norm(x) + shift`, the set at `at`.
    pub(crate) fn apply(&self, x: &Tensor, at: u64, hidden: u64) -> Tensor {
        let n = x.center().rms(self.eps);
        n.mul(&self.part(at + 1, hidden))
            .add(&n)
            .add(&self.part(at, hidden))
    }

    fn apply_one(&self, x: &Tensor, at: u64, hidden: u64) -> Tensor {
        let n = x.center().rms(self.eps);
        n.mul(&self.part_one(at + 1, hidden))
            .add(&n)
            .add(&self.part_one(at, hidden))
    }
}

/// FLUX.2's SwiGLU: the first half gates the second.
pub(crate) fn glu(x: &Tensor, ffn: u64) -> Tensor {
    let gate = x.slice(2, 0u64, ffn).act(Act::Silu);
    gate.mul(&x.slice(2, ffn, ffn))
}

fn normed_seqs(x: &Tensor, norm: &Norm, seqs: DimExpr, rows: DimExpr, eps: f32) -> Tensor {
    let heads = vec![seqs.clone(), rows.clone(), Heads.into(), HeadDim.into()];
    let flat = vec![seqs, rows, Hidden.into()];
    x.reshape(heads).rms_norm(norm, eps).reshape(flat)
}

/// Rows as heads, each normed, then rows again.
pub(crate) fn normed(x: &Tensor, norm: &Norm, rows: DimExpr, eps: f32) -> Tensor {
    normed_seqs(x, norm, Seqs.into(), rows, eps)
}

fn turn_rope(c: &Config, x: &Tensor, seqs: DimExpr, rows: DimExpr, ids: &[Tensor; AXES]) -> Tensor {
    let x = x.reshape(vec![seqs, rows, Heads.into(), HeadDim.into()]);
    let axis = |a: usize| {
        let at: u64 = c.axes[..a].iter().sum();
        x.slice(3, at, c.axes[a])
            .rope(&ids[a], c.model.theta, Pairs::Adjacent)
    };
    (1..AXES).fold(axis(0), |all, a| all.concat(&axis(a)))
}

fn sdpa(m: &Model, scale: f32, qkv: [&Tensor; 3], bias: Option<&Tensor>) -> Tensor {
    match bias {
        Some(b) => m.attend_slot_bias(Mask::Bidirectional, scale, qkv, None, b),
        None => m.attend(Mask::Bidirectional, scale, qkv, None),
    }
}

/// Joint attention. Each RoPE axis turns its own channels.
fn attend(
    m: &Model,
    c: &Config,
    [q, k, v]: [&Tensor; 3],
    ids: &[Tensor; AXES],
    bias: Option<&Tensor>,
) -> Tensor {
    let rows = c.joint_rows();
    let heads = vec![Seqs.into(), rows.clone(), Heads.into(), HeadDim.into()];
    let scale = 1.0 / ((c.hidden / c.heads) as f32).sqrt();
    let q = turn_rope(c, q, Seqs.into(), rows.clone(), ids);
    let k = turn_rope(c, k, Seqs.into(), rows.clone(), ids);
    let out = sdpa(m, scale, [&q, &k, &v.reshape(heads)], bias);
    out.reshape(vec![Seqs.into(), rows, Hidden.into()])
}

/// Shared-cond attention: main `[Seqs]` and cond `[1]` share ref K/V.
fn attend_shared(
    m: &Model,
    c: &Config,
    [q, k, v]: [&Tensor; 3],
    [cq, ck, cv]: [&Tensor; 3],
    [ids, cids]: [&[Tensor; AXES]; 2],
    bias: Option<&Tensor>,
) -> [Tensor; 2] {
    let main_rows: DimExpr = Context + Rows;
    let joint = c.joint_rows();
    let scale = 1.0 / ((c.hidden / c.heads) as f32).sqrt();
    let q_h = turn_rope(c, q, Seqs.into(), main_rows.clone(), ids);
    let k_h = turn_rope(c, k, Seqs.into(), main_rows.clone(), ids);
    let cq_h = turn_rope(c, cq, 1u64.into(), COND.into(), cids);
    let ck_h = turn_rope(c, ck, 1u64.into(), COND.into(), cids);
    let flat_m = vec![Seqs.into(), main_rows.clone(), Hidden.into()];
    let flat_c = vec![1u64.into(), COND.into(), Hidden.into()];
    let k_m = k_h.reshape(flat_m);
    let ck_f = ck_h.reshape(flat_c);
    let k_full = join(&k_m, &ck_f.expand(0, Seqs)).reshape(vec![
        Seqs.into(),
        joint.clone(),
        Heads.into(),
        HeadDim.into(),
    ]);
    let v_full = join(v, &cv.expand(0, Seqs)).reshape(vec![
        Seqs.into(),
        joint.clone(),
        Heads.into(),
        HeadDim.into(),
    ]);
    let out_m = sdpa(m, scale, [&q_h, &k_full, &v_full], bias).reshape(vec![
        Seqs.into(),
        main_rows,
        Hidden.into(),
    ]);
    let k_one = join(&k_m.slice(0, 0u64, 1u64), &ck_f).reshape(vec![
        1u64.into(),
        joint.clone(),
        Heads.into(),
        HeadDim.into(),
    ]);
    let v_one = join(&v.slice(0, 0u64, 1u64), cv).reshape(vec![
        1u64.into(),
        joint,
        Heads.into(),
        HeadDim.into(),
    ]);
    let b_one = bias.map(|b| b.slice(0, 0u64, 1u64));
    let out_c = sdpa(m, scale, [&cq_h, &k_one, &v_one], b_one.as_ref()).reshape(vec![
        1u64.into(),
        COND.into(),
        Hidden.into(),
    ]);
    [out_m, out_c]
}

/// One double block on the text and image streams.
fn double(
    m: &Model,
    c: &Config,
    d: &Double,
    [text, image]: [Tensor; 2],
    [tm, im]: [&Mods; 2],
    ids: &[Tensor; AXES],
    bias: Option<&Tensor>,
) -> [Tensor; 2] {
    let h = c.hidden;
    let (nt, ni) = (tm.apply(&text, 0, h), im.apply(&image, 0, h));
    let side = |x: &Tensor, w: &Linear, norm: Option<&Norm>, rows: DimExpr| {
        let y = x.matmul(w);
        norm.map_or(y.clone(), |n| normed(&y, n, rows, c.eps))
    };
    let (ctx, img): (DimExpr, DimExpr) = (Context.into(), c.img_rows());
    let q = join(
        &side(&nt, &d.text_q, Some(&d.text_q_norm), ctx.clone()),
        &side(&ni, &d.q, Some(&d.q_norm), img.clone()),
    );
    let k = join(
        &side(&nt, &d.text_k, Some(&d.text_k_norm), ctx.clone()),
        &side(&ni, &d.k, Some(&d.k_norm), img.clone()),
    );
    let v = join(&nt.matmul(&d.text_v), &ni.matmul(&d.v));
    let a = attend(m, c, [&q, &k, &v], ids, bias);
    let at = a.slice(1, 0u64, c.text).matmul(&d.text_out);
    let ai = a.slice(1, c.text, img).matmul(&d.out);
    let image = image.add(&ai.mul(&im.part(2, h)));
    let ff = glu(&im.apply(&image, 3, h).matmul(&d.ff_in), c.ffn).matmul(&d.ff_out);
    let image = image.add(&ff.mul(&im.part(5, h)));
    let text = text.add(&at.mul(&tm.part(2, h)));
    let ff = glu(&tm.apply(&text, 3, h).matmul(&d.text_ff_in), c.ffn).matmul(&d.text_ff_out);
    let text = text.add(&ff.mul(&tm.part(5, h)));
    [text, image]
}

/// One double block with `Seqs=1` shared reference tokens.
fn double_shared(
    m: &Model,
    c: &Config,
    d: &Double,
    [text, image, cond]: [Tensor; 3],
    [tm, im, cm]: [&Mods; 3],
    ids: [&[Tensor; AXES]; 2],
    bias: Option<&Tensor>,
) -> [Tensor; 3] {
    let h = c.hidden;
    let (nt, ni, nc) = (
        tm.apply(&text, 0, h),
        im.apply(&image, 0, h),
        cm.apply_one(&cond, 0, h),
    );
    let q = join(
        &normed(&nt.matmul(&d.text_q), &d.text_q_norm, Context.into(), c.eps),
        &normed(&ni.matmul(&d.q), &d.q_norm, Rows.into(), c.eps),
    );
    let k = join(
        &normed(&nt.matmul(&d.text_k), &d.text_k_norm, Context.into(), c.eps),
        &normed(&ni.matmul(&d.k), &d.k_norm, Rows.into(), c.eps),
    );
    let v = join(&nt.matmul(&d.text_v), &ni.matmul(&d.v));
    let cq = normed_seqs(&nc.matmul(&d.q), &d.q_norm, 1u64.into(), COND.into(), c.eps);
    let ck = normed_seqs(&nc.matmul(&d.k), &d.k_norm, 1u64.into(), COND.into(), c.eps);
    let cv = nc.matmul(&d.v);
    let [a, ac] = attend_shared(m, c, [&q, &k, &v], [&cq, &ck, &cv], ids, bias);
    let at = a.slice(1, 0u64, c.text).matmul(&d.text_out);
    let ai = a.slice(1, c.text, Rows).matmul(&d.out);
    let ac = ac.matmul(&d.out);
    let image = image.add(&ai.mul(&im.part(2, h)));
    let ff = glu(&im.apply(&image, 3, h).matmul(&d.ff_in), c.ffn).matmul(&d.ff_out);
    let image = image.add(&ff.mul(&im.part(5, h)));
    let text = text.add(&at.mul(&tm.part(2, h)));
    let ff = glu(&tm.apply(&text, 3, h).matmul(&d.text_ff_in), c.ffn).matmul(&d.text_ff_out);
    let text = text.add(&ff.mul(&tm.part(5, h)));
    let cond = cond.add(&ac.mul(&cm.part_one(2, h)));
    let ff = glu(&cm.apply_one(&cond, 3, h).matmul(&d.ff_in), c.ffn).matmul(&d.ff_out);
    let cond = cond.add(&ff.mul(&cm.part_one(5, h)));
    [text, image, cond]
}

/// One single block on the joint rows.
fn single(
    m: &Model,
    c: &Config,
    s: &Single,
    x: Tensor,
    mods: &Mods,
    ids: &[Tensor; AXES],
    bias: Option<&Tensor>,
) -> Tensor {
    let h = c.hidden;
    let rows = c.joint_rows();
    let f = mods.apply(&x, 0, h).matmul(&s.fused);
    let q = normed(&f.slice(2, 0u64, h), &s.q_norm, rows.clone(), c.eps);
    let k = normed(&f.slice(2, h, h), &s.k_norm, rows, c.eps);
    let a = attend(m, c, [&q, &k, &f.slice(2, 2 * h, h)], ids, bias);
    let mlp = glu(&f.slice(2, 3 * h, 2 * c.ffn), c.ffn);
    x.add(&a.concat(&mlp).matmul(&s.out).mul(&mods.part(2, h)))
}

/// One single block with `Seqs=1` shared reference tokens.
fn single_shared(
    m: &Model,
    c: &Config,
    s: &Single,
    [x, cond]: [Tensor; 2],
    [sm, scm]: [&Mods; 2],
    ids: [&[Tensor; AXES]; 2],
    bias: Option<&Tensor>,
) -> [Tensor; 2] {
    let h = c.hidden;
    let rows: DimExpr = Context + Rows;
    let f = sm.apply(&x, 0, h).matmul(&s.fused);
    let cf = scm.apply_one(&cond, 0, h).matmul(&s.fused);
    let q = normed(&f.slice(2, 0u64, h), &s.q_norm, rows.clone(), c.eps);
    let k = normed(&f.slice(2, h, h), &s.k_norm, rows, c.eps);
    let cq = normed_seqs(
        &cf.slice(2, 0u64, h),
        &s.q_norm,
        1u64.into(),
        COND.into(),
        c.eps,
    );
    let ck = normed_seqs(
        &cf.slice(2, h, h),
        &s.k_norm,
        1u64.into(),
        COND.into(),
        c.eps,
    );
    let [a, ac] = attend_shared(
        m,
        c,
        [&q, &k, &f.slice(2, 2 * h, h)],
        [&cq, &ck, &cf.slice(2, 2 * h, h)],
        ids,
        bias,
    );
    let mlp = glu(&f.slice(2, 3 * h, 2 * c.ffn), c.ffn);
    let cmlp = glu(&cf.slice(2, 3 * h, 2 * c.ffn), c.ffn);
    [
        x.add(&a.concat(&mlp).matmul(&s.out).mul(&sm.part(2, h))),
        cond.add(&ac.concat(&cmlp).matmul(&s.out).mul(&scm.part_one(2, h))),
    ]
}

/// The predicted velocity for each image row, `[Seqs, Rows, LATENT]`.
pub fn forward(
    m: &Model,
    c: &Config,
    (w, doubles, singles): &(Flux2, Vec<Double>, Vec<Single>),
    x: &Inputs,
) -> Tensor {
    let temb = x.time.matmul(&w.time_in).act(Act::Silu).matmul(&w.time_out);
    let t = temb.act(Act::Silu);
    let set = |lin: &Linear, rows: DimExpr| (t.matmul(lin), rows);
    let eps = c.eps;
    let bias = x.bias.as_ref().map(|b| b.expand(2, Heads));
    let (tm_t, tr) = set(&w.text_mod, Context.into());
    let (om_t, or) = set(&w.out_mod, Rows.into());
    let tm = Mods {
        all: &tm_t,
        rows: tr,
        eps,
    };
    let om = Mods {
        all: &om_t,
        rows: or,
        eps,
    };
    let xs = if c.model.share_cond {
        let (im_t, ir) = set(&w.image_mod, Rows.into());
        let (sm_t, sr) = set(&w.single_mod, Context + Rows);
        let im = Mods {
            all: &im_t,
            rows: ir,
            eps,
        };
        let cm = Mods {
            all: &im_t,
            rows: COND.into(),
            eps,
        };
        let sm = Mods {
            all: &sm_t,
            rows: sr,
            eps,
        };
        let scm = Mods {
            all: &sm_t,
            rows: COND.into(),
            eps,
        };
        let main_ids: [Tensor; AXES] =
            std::array::from_fn(|a| x.ids[a].slice(1, 0u64, Context + Rows));
        let cond_ids: [Tensor; AXES] =
            std::array::from_fn(|a| x.ids[a].slice(0, 0u64, 1u64).slice(1, Context + Rows, COND));
        let cond_in = x.cond.as_ref().expect("cond").matmul(&w.image_in);
        let mut streams = [
            x.text.matmul(&w.text_in),
            x.image.matmul(&w.image_in),
            cond_in,
        ];
        for d in doubles {
            let block = || {
                double_shared(
                    m,
                    c,
                    d,
                    streams,
                    [&tm, &im, &cm],
                    [&main_ids, &cond_ids],
                    bias.as_ref(),
                )
            };
            streams = m.composite(Composite::Layer, block);
        }
        let [text, image, cond] = streams;
        let mut pair = [join(&text, &image), cond];
        for s in singles {
            let block = || {
                single_shared(
                    m,
                    c,
                    s,
                    pair,
                    [&sm, &scm],
                    [&main_ids, &cond_ids],
                    bias.as_ref(),
                )
            };
            pair = m.composite(Composite::Layer, block);
        }
        pair[0].clone()
    } else {
        let (im_t, ir) = set(&w.image_mod, c.img_rows());
        let (sm_t, sr) = set(&w.single_mod, c.joint_rows());
        let im = Mods {
            all: &im_t,
            rows: ir,
            eps,
        };
        let sm = Mods {
            all: &sm_t,
            rows: sr,
            eps,
        };
        let image_in = match &x.cond {
            Some(cond) => join(&x.image, cond),
            None => x.image.clone(),
        };
        let mut streams = [x.text.matmul(&w.text_in), image_in.matmul(&w.image_in)];
        for d in doubles {
            let block = || double(m, c, d, streams, [&tm, &im], &x.ids, bias.as_ref());
            streams = m.composite(Composite::Layer, block);
        }
        let [text, image] = streams;
        let mut xs = join(&text, &image);
        for s in singles {
            [xs] = m.composite(Composite::Layer, || {
                [single(m, c, s, xs, &sm, &x.ids, bias.as_ref())]
            });
        }
        xs
    };
    let image = xs.slice(1, c.text, Rows);
    let n = image.center().rms(c.eps);
    let shifted = n
        .mul(&om.part(0, c.hidden))
        .add(&n)
        .add(&om.part(1, c.hidden));
    shifted.matmul(&w.out)
}

/// One forward entry: latents, text, time and positions in.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let weights = declare(&m, c);
    let x = inputs(&m, c);
    m.finish([(Role::Logits, &forward(&m, c, &weights, &x))])
}
