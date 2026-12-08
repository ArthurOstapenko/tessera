//! Fish Audio Drama-3 Codebook-MTP Dual-AR audio decoder tower graphs.

use crate::drama3::TowerConfig;
use crate::qwen35::norm;
use tessera_models_core::shared::{NOPE, ROPE, part, port, rows as kept_rows};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimName, Embed, EntryKind, Graph, Kept, Linear, Mask, Model, Pairs,
    PathSeg, Role, Tensor, TensorType, Vector, Weights,
};

const WQKV: DimName = DimName::named("Wqkv");
const RES_VOCAB: DimName = DimName::named("ResVocab");

#[derive(Weights)]
struct TowerLayer {
    #[shape(Vocab, Hidden)]
    embed: Embed,
    #[shape(Hidden)]
    enorm: Vector,
    #[shape(Hidden)]
    hnorm: Vector,
    #[shape(Hidden * 2, Hidden)]
    eh_proj: Linear,
    #[shape(Hidden)]
    attn_norm: Vector,
    #[shape(Hidden, WQKV)]
    wqkv: Linear,
    #[shape(HeadDim)]
    q_norm: Vector,
    #[shape(HeadDim)]
    k_norm: Vector,
    #[shape(Heads * HeadDim, Hidden)]
    wo: Linear,
    #[shape(Hidden)]
    ffn_norm: Vector,
    #[shape(Hidden, Ffn)]
    w1: Linear,
    #[shape(Hidden, Ffn)]
    w3: Linear,
    #[shape(Ffn, Hidden)]
    w2: Linear,
    #[shape(Hidden)]
    final_ln: Vector,
}

fn rotate(t: Tensor, pos: &Tensor, c: &TowerConfig) -> Tensor {
    let pairs = match c.rotary_interleaved {
        true => Pairs::Adjacent,
        false => Pairs::Halves,
    };
    if c.rotary == c.head_dim {
        return t.rope(pos, c.rope_base, pairs);
    }
    let axis = t.ty().rank() as u32 - 1;
    let front = t.slice(axis, 0u64, ROPE);
    let back = t.slice(axis, ROPE, NOPE);
    front.rope(pos, c.rope_base, pairs).concat(&back)
}

impl TowerLayer {
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        m: &Model,
        c: &TowerConfig,
        h: &Tensor,
        code: &Tensor,
        is_sem: &Tensor,
        unseen: Option<&Tensor>,
        pos: &Tensor,
        slots: &Tensor,
        kv: (&Kept, &Kept),
    ) -> Tensor {
        let mut e = m.embed(code, &self.embed).mul(&is_sem.expand(1, Hidden));
        if let Some(u) = unseen {
            e = e.add(u);
        }
        let eh = norm(&e, &self.enorm, c.eps).concat(&norm(h, &self.hnorm, c.eps));
        let x = eh.matmul(&self.eh_proj);
        let [x] = m.composite(Composite::Layer, || {
            let [mixed] = m.composite(Composite::Attention, || {
                let h1 = norm(&x, &self.attn_norm, c.eps);
                let qgkv = h1.matmul(&self.wqkv);
                let (qw, kvw) = (Heads * HeadDim, KvHeads * HeadDim);
                let q_off = qw.clone();
                let k_off = qw.clone() + qw.clone();
                let v_off = k_off.clone() + kvw.clone();
                let q = qgkv.slice(1, 0u64, qw.clone()).reshape(vec![
                    Rows.into(),
                    Heads.into(),
                    HeadDim.into(),
                ]);
                let gate = qgkv.slice(1, q_off, qw.clone()).reshape(vec![
                    Rows.into(),
                    Heads.into(),
                    HeadDim.into(),
                ]);
                let k = qgkv.slice(1, k_off, kvw.clone()).reshape(vec![
                    Rows.into(),
                    KvHeads.into(),
                    HeadDim.into(),
                ]);
                let v = qgkv.slice(1, v_off, kvw).reshape(vec![
                    Rows.into(),
                    KvHeads.into(),
                    HeadDim.into(),
                ]);
                let q = rotate(norm(&q, &self.q_norm, c.eps), pos, c);
                let k = rotate(norm(&k, &self.k_norm, c.eps), pos, c);
                let by = [slots, pos];
                let (k, v) = (k.append(kv.0, by), v.append(kv.1, by));
                let scale = (c.head_dim as f32).sqrt().recip();
                let attn = m.attend_rows(Mask::Causal, scale, [&q, &k, &v], by, None);
                let gated = attn
                    .mul(&gate.act(Act::Sigmoid))
                    .reshape(vec![Rows.into(), qw]);
                [gated.matmul(&self.wo)]
            });
            let x = x.add(&mixed);
            let [ffn] = m.composite(Composite::Mlp, || {
                let h2 = norm(&x, &self.ffn_norm, c.eps);
                let inner = h2.matmul(&self.w1).act(Act::Silu).mul(&h2.matmul(&self.w3));
                [inner.matmul(&self.w2)]
            });
            [x.add(&ffn)]
        });
        norm(&x, &self.final_ln, c.eps)
    }
}

fn tower_dims(c: &TowerConfig, max_seqs: u64, max_context: u64, with_head: bool) -> Vec<Dim> {
    assert!(c.rotary <= c.head_dim && c.rotary.is_multiple_of(2));
    let wqkv = c.heads * c.head_dim * 2 + c.kv_heads * c.head_dim * 2;
    let mut dims = vec![
        Dim::fixed(Vocab, c.vocab),
        Dim::fixed(Hidden, c.hidden),
        Dim::fixed(Heads, c.heads),
        Dim::fixed(KvHeads, c.kv_heads),
        Dim::fixed(HeadDim, c.head_dim),
        Dim::fixed(Ffn, c.intermediate),
        Dim::fixed(WQKV, wqkv),
        Dim::bounded(Seqs, max_seqs),
        Dim::bounded(Context, max_context),
        Dim::bounded(Rows, max_context),
    ];
    if c.rotary < c.head_dim {
        dims.push(Dim::fixed(ROPE, c.rotary));
        dims.push(Dim::fixed(NOPE, c.head_dim - c.rotary));
    }
    if with_head {
        dims.push(Dim::fixed(RES_VOCAB, c.residual_vocab));
    }
    dims
}

fn kv_pair(m: &Model) -> (Kept, Kept) {
    let ty = || TensorType::new(kept_rows([KvHeads.into(), HeadDim.into()]), DType::F32);
    (m.kept(ty()), m.kept(ty()))
}

/// Shared enrichment tower step graph (`shared_layers` stacked layers).
pub fn tower_shared_stepper(c: &TowerConfig, max_seqs: u64, max_context: u64) -> Graph {
    let m = Model::new(tower_dims(c, max_seqs, max_context, false));
    let mut layers = Vec::with_capacity(c.shared_layers as usize);
    for i in 0..c.shared_layers {
        let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(i as u32)];
        layers.push(TowerLayer::declare(&m, &mut path, &[]));
    }
    let ports = [
        port(Role::Taps, [Rows, Hidden], DType::F32),
        port(Role::Tokens, [Rows], DType::U32),
        port(Role::Ple, [Rows, Hidden], DType::F32),
        port(Role::Taps, vec![Rows.into(), 1u64.into()], DType::F32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
    ];
    let [h_in, c0, unseen, is_sem, pos, slots] = m.entry(EntryKind::Step, ports);
    let kvs: Vec<_> = (0..layers.len()).map(|_| kv_pair(&m)).collect();
    let [h_out] = m.composite(Composite::Model, || {
        let mut h = h_in;
        for (i, layer) in layers.iter().enumerate() {
            let extra = (i == 0).then_some(&unseen);
            h = layer.apply(
                &m,
                c,
                &h,
                &c0,
                &is_sem,
                extra,
                &pos,
                &slots,
                (&kvs[i].0, &kvs[i].1),
            );
        }
        [h]
    });
    m.finish([(Role::Taps, &h_out)])
}

/// Single residual tower layer plus sliced `[RES_VOCAB, Hidden]` head.
pub fn tower_residual_stepper(c: &TowerConfig, max_seqs: u64, max_context: u64) -> Graph {
    let m = Model::new(tower_dims(c, max_seqs, max_context, true));
    let layer: TowerLayer = tessera_trace::declare(&m);
    let head: Embed = part(
        &m,
        &mut Vec::new(),
        "head",
        &[RES_VOCAB.into(), Hidden.into()],
    );
    let ports = [
        port(Role::Taps, [Rows, Hidden], DType::F32),
        port(Role::Tokens, [Rows], DType::U32),
        port(Role::Taps, vec![Rows.into(), 1u64.into()], DType::F32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
    ];
    let [h_in, prev_code, is_sem, pos, slots] = m.entry(EntryKind::Step, ports);
    let (k_kept, v_kept) = kv_pair(&m);
    let [h_out, logits] = m.composite(Composite::Model, || {
        let h = layer.apply(
            &m,
            c,
            &h_in,
            &prev_code,
            &is_sem,
            None,
            &pos,
            &slots,
            (&k_kept, &v_kept),
        );
        let logits = h.unembed(&head);
        [h, logits]
    });
    m.finish([(Role::Taps, &h_out), (Role::Logits, &logits)])
}
