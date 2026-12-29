//! Ling DSpark: gated MLA over projected taps and draft tokens.

use super::{MarkovHead, Ports, entries};
use tessera_models_core::shared::{NOPE, ROPE, declare_parts, join_rows, part, rows};
use tessera_models_moe::mla::{self, Attention, LATENT, Routed};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, Embed, Graph, Kept, Linear, Mask, Model, Norm, Pairs, Tensor,
    TensorType, Weights,
};

#[derive(Clone)]
pub struct Config {
    pub base: mla::Config,
    /// One-based, in projection order.
    pub taps: Vec<u64>,
    pub block: u64,
    pub wide: Option<u64>,
    pub mask: u32,
    pub window: u64,
    pub rank: u64,
    pub shortlist: Option<u64>,
    pub shift: bool,
}

#[derive(Weights)]
struct Layer<R: Routed> {
    attn: Attention,
    #[shape(Hidden, Heads)]
    gate: Linear,
    #[shape(Hidden)]
    mlp_norm: Norm,
    moe: R,
}

impl<R: Routed> Layer<R> {
    fn append(&self, c: &mla::Config, x: &Tensor, cache: &Kept, by: [&Tensor; 2]) -> Tensor {
        let kv = x.matmul(&self.attn.kv_a);
        let latent = kv
            .slice(1, 0u64, LATENT)
            .rms_norm(&self.attn.kv_norm, c.eps);
        let rope = kv
            .slice(1, LATENT, ROPE)
            .rope(by[1], c.rope_theta, Pairs::Adjacent);
        latent
            .concat(&rope)
            .reshape(vec![x.ty().shape.0[0].clone(), 1u64.into(), LATENT + ROPE])
            .append(cache, by)
    }

    fn attention(
        &self,
        m: &Model,
        cfg: &Config,
        p: &Ports,
        (h, ctx): (&Tensor, Option<&Tensor>),
        cache: &Kept,
        block: u64,
    ) -> Tensor {
        let (c, w) = (&cfg.base, &self.attn);
        let n = Picks * block;
        let input = match ctx {
            Some(x) => join_rows(x, h),
            None => h.clone(),
        };
        let keys = self.append(c, &input, cache, [&p.kv_slots, &p.kv_pos]);
        let q = h
            .matmul(&w.q_a)
            .rms_norm(&w.q_norm, c.eps)
            .matmul(&w.q_b)
            .reshape(vec![n.clone(), Heads.into(), NOPE + ROPE]);
        let nope = q.slice(2, 0u64, NOPE);
        let rope = q
            .slice(2, NOPE, ROPE)
            .rope(&p.block_pos, c.rope_theta, Pairs::Adjacent);
        let scale = 1.0 / ((c.nope + c.rope) as f32).sqrt();
        // Queries rotate separately but see the whole block.
        let at = (
            Mask::Back(cfg.window + block - 1),
            scale,
            [&p.block_slots, &p.attend_pos],
        );
        let out = mla::absorbed(m, w, [&nope, &rope], &keys, at, None, None);
        let g = h.matmul(&self.gate).act(Act::Sigmoid).reshape(vec![
            n.clone(),
            Heads.into(),
            1u64.into(),
        ]);
        out.mul(&g.expand(2, HeadDim))
            .reshape(vec![n, Heads * HeadDim])
            .matmul(&w.o)
    }
}

/// Joint, cached, context-only and optional wide steps.
pub fn stepper<R: Routed>(cfg: &Config, host_embed: bool) -> Graph {
    let c = &cfg.base;
    let s = &c.stack;
    let max_rows = s
        .max_context
        .max(s.max_seqs * cfg.wide.unwrap_or(cfg.block));
    let mut dims = c.dims();
    dims.extend([
        Dim::fixed(Embedding, s.hidden * cfg.taps.len() as u64),
        Dim::bounded(Rows, max_rows),
        Dim::bounded(Picks, s.max_seqs),
    ]);
    let m = Model::new(dims);
    let mut r = Vec::new();
    let embed: Option<Embed> =
        (!host_embed).then(|| part(&m, &mut r, "embed", &[Vocab.into(), Hidden.into()]));
    let fc = part(&m, &mut r, "fc", &[Embedding.into(), Hidden.into()]);
    let hidden_norm = part(&m, &mut r, "hidden_norm", &[Hidden.into()]);
    let layers: Vec<Layer<R>> = declare_parts(&m, &mut r, "layers", s.layers as usize, &[]);
    let norm = part(&m, &mut r, "norm", &[Hidden.into()]);
    let head = part(&m, &mut r, "head", &[Hidden.into(), Vocab.into()]);
    let markov = MarkovHead::declare(&m, s, cfg.rank, cfg.shortlist, cfg.shift);
    let kv = TensorType::new(rows([1u64.into(), LATENT + ROPE]), DType::F32);
    let caches: Vec<_> = layers.iter().map(|_| m.kept(kv.clone())).collect();
    let project = |t: &Tensor| t.matmul(&fc).rms_norm(&hidden_norm, c.eps);
    let run = |p: &Ports, block, ctx: Option<&Tensor>| {
        let mut x = match &p.ple {
            Some(t) => t.clone(),
            None => m.embed(&p.block_tokens, embed.as_ref().expect("device embedding")),
        };
        for (layer, cache) in layers.iter().zip(&caches) {
            let h = x.rms_norm(&layer.attn.norm, c.eps);
            let [a] = m.composite(Composite::Attention, || {
                [layer.attention(&m, cfg, p, (&h, ctx), cache, block)]
            });
            x = x.add(&a);
            let h = x.rms_norm(&layer.mlp_norm, c.eps);
            let [y] = m.composite(Composite::Moe, || [layer.moe.apply(&m, c, &h)]);
            x = x.add(&y);
        }
        let logits = x.rms_norm(&norm, c.eps).matmul(&head);
        markov.finish(&m, block, &x, &logits, p)
    };
    let prime = |x: &Tensor, pos: &Tensor, slots: &Tensor| {
        for (layer, cache) in layers.iter().zip(&caches) {
            let _ = layer.append(c, x, cache, [slots, pos]);
        }
    };
    entries(&m, cfg.block, cfg.wide, host_embed, project, run, prime)
}
