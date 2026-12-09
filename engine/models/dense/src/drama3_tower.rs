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
        is_sem: Option<&Tensor>,
        unseen: Option<&Tensor>,
        pos: &Tensor,
        slots: &Tensor,
        kv: (&Kept, &Kept),
    ) -> Tensor {
        let mut e = m.embed(code, &self.embed);
        if let Some(mask) = is_sem {
            e = e.mul(&mask.expand(1, Hidden));
        }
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

fn tower_dims(c: &TowerConfig, max_seqs: u64, max_context: u64) -> Vec<Dim> {
    assert!(c.rotary <= c.head_dim && c.rotary.is_multiple_of(2));
    assert!(c.residual_layers >= 1);
    let wqkv = c.heads * c.head_dim * 2 + c.kv_heads * c.head_dim * 2;
    let mut dims = vec![
        Dim::fixed(Vocab, c.vocab),
        Dim::fixed(Hidden, c.hidden),
        Dim::fixed(Heads, c.heads),
        Dim::fixed(KvHeads, c.kv_heads),
        Dim::fixed(HeadDim, c.head_dim),
        Dim::fixed(Ffn, c.intermediate),
        Dim::fixed(WQKV, wqkv),
        Dim::fixed(RES_VOCAB, c.residual_vocab),
        Dim::bounded(Seqs, max_seqs),
        Dim::bounded(Context, max_context),
        Dim::bounded(Rows, max_context),
    ];
    if c.rotary < c.head_dim {
        dims.push(Dim::fixed(ROPE, c.rotary));
        dims.push(Dim::fixed(NOPE, c.head_dim - c.rotary));
    }
    dims
}

fn kv_pair(m: &Model) -> (Kept, Kept) {
    let ty = || TensorType::new(kept_rows([KvHeads.into(), HeadDim.into()]), DType::F32);
    (m.kept(ty()), m.kept(ty()))
}

/// Unified Drama-3 codebook tower sharing KV across entries.
pub fn tower_stepper(c: &TowerConfig, max_seqs: u64, max_context: u64) -> Graph {
    let m = Model::new(tower_dims(c, max_seqs, max_context));
    let n_sh = c.shared_layers as usize;
    let n_res = c.residual_layers as usize;
    let total = n_sh + n_res;
    let mut layers = Vec::with_capacity(total);
    for i in 0..total {
        let mut path = vec![PathSeg::Field("layers".into()), PathSeg::Index(i as u32)];
        layers.push(TowerLayer::declare(&m, &mut path, &[]));
    }
    let mut heads = Vec::with_capacity(n_res);
    for r in 0..n_res {
        let mut path = vec![PathSeg::Field("heads".into())];
        heads.push(part(
            &m,
            &mut path,
            &r.to_string(),
            &[RES_VOCAB.into(), Hidden.into()],
        ));
    }
    let kvs: Vec<_> = (0..total).map(|_| kv_pair(&m)).collect();

    // Entry 0: full 13-layer prefill with all head weights bound.
    let mut pre_ports = Vec::with_capacity(5 + n_res);
    pre_ports.push(port(Role::Taps, [Rows, Hidden], DType::F32));
    pre_ports.push(port(Role::Ple, [Rows, Hidden], DType::F32));
    pre_ports.push(port(Role::Taps, vec![Rows.into(), 1u64.into()], DType::F32));
    pre_ports.push(port(Role::Positions, [Rows], DType::U32));
    pre_ports.push(port(Role::Slots, [Rows], DType::U32));
    for _ in 0..n_res {
        pre_ports.push(port(Role::Tokens, [Rows], DType::U32));
    }
    let pre_in = m.entry_many(EntryKind::Step, &pre_ports);
    let (h_in, unseen, is_sem, pos, slots) =
        (&pre_in[0], &pre_in[1], &pre_in[2], &pre_in[3], &pre_in[4]);
    let pre_codes = &pre_in[5..];
    let mut pre_logits = Vec::with_capacity(n_res);
    let mut pre_h = h_in.clone();
    for i in 0..n_sh {
        let extra = (i == 0).then_some(unseen);
        pre_h = layers[i].apply(
            &m,
            c,
            &pre_h,
            &pre_codes[0],
            Some(is_sem),
            extra,
            pos,
            slots,
            (&kvs[i].0, &kvs[i].1),
        );
    }
    for r in 0..n_res {
        let idx = n_sh + r;
        pre_h = layers[idx].apply(
            &m,
            c,
            &pre_h,
            &pre_codes[r],
            Some(is_sem),
            None,
            pos,
            slots,
            (&kvs[idx].0, &kvs[idx].1),
        );
        pre_logits.push(pre_h.unembed(&heads[r]));
    }
    let mut pre_outs: Vec<(Role, &Tensor)> = Vec::with_capacity(1 + n_res);
    pre_outs.push((Role::Taps, &pre_h));
    for l in &pre_logits {
        pre_outs.push((Role::Logits, l));
    }
    let _ = m.finish_many(&pre_outs);

    // Entry 1: fused shared enrichment plus residual layer 0 decode.
    let dec0_ports = [
        port(Role::Taps, [Rows, Hidden], DType::F32),
        port(Role::Tokens, [Rows], DType::U32),
        port(Role::Ple, [Rows, Hidden], DType::F32),
        port(Role::Positions, [Rows], DType::U32),
        port(Role::Slots, [Rows], DType::U32),
    ];
    let [d0_h, d0_c0, d0_unseen, d0_pos, d0_sl] = m.entry(EntryKind::Step, dec0_ports);
    let [d0_out, d0_logits] = m.composite(Composite::Model, || {
        let mut h = d0_h;
        for i in 0..n_sh {
            let extra = (i == 0).then_some(&d0_unseen);
            h = layers[i].apply(
                &m,
                c,
                &h,
                &d0_c0,
                None,
                extra,
                &d0_pos,
                &d0_sl,
                (&kvs[i].0, &kvs[i].1),
            );
        }
        h = layers[n_sh].apply(
            &m,
            c,
            &h,
            &d0_c0,
            None,
            None,
            &d0_pos,
            &d0_sl,
            (&kvs[n_sh].0, &kvs[n_sh].1),
        );
        let logits = h.unembed(&heads[0]);
        [h, logits]
    });
    if n_res == 1 {
        return m.finish([(Role::Logits, &d0_logits)]);
    }
    let _ = m.finish([(Role::Taps, &d0_out), (Role::Logits, &d0_logits)]);

    // Entries 2..=R: residual layers 1..R decode steps.
    let mut graph = None;
    for (r, head) in heads.iter().enumerate().skip(1) {
        let idx = n_sh + r;
        let ports = [
            port(Role::Taps, [Rows, Hidden], DType::F32),
            port(Role::Tokens, [Rows], DType::U32),
            port(Role::Positions, [Rows], DType::U32),
            port(Role::Slots, [Rows], DType::U32),
        ];
        let [rh, rc, rpos, rsl] = m.entry(EntryKind::Step, ports);
        let [out_h, logits] = m.composite(Composite::Model, || {
            let h = layers[idx].apply(
                &m,
                c,
                &rh,
                &rc,
                None,
                None,
                &rpos,
                &rsl,
                (&kvs[idx].0, &kvs[idx].1),
            );
            let logits = h.unembed(head);
            [h, logits]
        });
        if r + 1 < n_res {
            let _ = m.finish([(Role::Taps, &out_h), (Role::Logits, &logits)]);
        } else {
            graph = Some(m.finish([(Role::Logits, &logits)]));
        }
    }
    graph.expect("at least two residual layers")
}
