//! Hy4-flash built-in 0.85B DFly2 speculative drafter (`model.dfly_layers.*`).

use crate::dflash_shard::shard_topk;
use crate::hy4::Config as TargetConfig;
use crate::keys::{At, Keys};
use crate::shared::{NOPE, ROPE, Swiglu, join_rows, part};
use tessera_graph::{
    Graph, MoeShard, Parts, Placement, Sharded, Shares, VerifyError, shard_mode, verify,
};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Kept, Linear, Mask, Model,
    Norm, Pairs, PathSeg, Port, Role, Shape, Tensor, TensorType, Vector, Weights, each,
};

const Q_LORA: DimName = DimName::named("QLora");
const LATENT: DimName = DimName::named("Latent");
const HC_FFN: DimName = DimName::named("HcFfn");
const BLOCK: DimName = DimName::named("Block");
const CTX_KV: DimName = DimName::named("CtxKv");

/// Built-in Hy4-flash DFly2 drafter geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct DflyConfig {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub heads: u64,
    pub q_lora: u64,
    pub kv_lora: u64,
    pub nope: u64,
    pub rope: u64,
    pub v_head: u64,
    pub intermediate: u64,
    pub hc_intermediate: u64,
    pub rope_theta: f32,
    pub eps: f32,
    pub mask_token: u32,
    pub target_kv_layers: Vec<u64>,
    pub draft_k: u64,
    pub slots: u64,
    pub max_context: u64,
}

impl DflyConfig {
    /// Parses DFly2 fields from a Hy4-flash `config.json`.
    pub fn read(k: &mut Keys, target: &TargetConfig, draft_k: u64) -> Option<Self> {
        let top = At::top();
        let layers: u64 = k.read_or(&top, "dfly_num_hidden_layers", 0);
        if layers == 0 {
            return None;
        }
        let mask_token: u32 = k.read_or(&top, "dfly_mask_token_id", 120_009u64) as u32;
        let target_kv_layers: Vec<u64> =
            k.read_or(&top, "dfly_target_kv_layers", vec![25u64, 29, 33, 37, 41]);
        if target_kv_layers.len() != layers as usize {
            return None;
        }
        Some(Self {
            layers,
            vocab: target.stack.vocab,
            hidden: target.stack.hidden,
            heads: target.stack.heads,
            q_lora: target.q_latent,
            kv_lora: target.latent,
            nope: target.nope,
            rope: target.rope,
            v_head: target.stack.head_dim,
            intermediate: k.read_or(&top, "dfly_intermediate_size", 9_216u64),
            hc_intermediate: k.read_or(&top, "dfly_hc_intermediate_size", target.stack.hidden),
            rope_theta: target.rope_theta_dsa,
            eps: target.eps,
            mask_token,
            target_kv_layers,
            draft_k: draft_k.max(1),
            slots: target.stack.max_seqs,
            max_context: target.stack.max_context,
        })
    }

    /// Small test configuration for interpreter and TP sharding parity.
    pub fn small() -> Self {
        Self {
            layers: 2,
            vocab: 64,
            hidden: 32,
            heads: 4,
            q_lora: 16,
            kv_lora: 16,
            nope: 8,
            rope: 8,
            v_head: 8,
            intermediate: 48,
            hc_intermediate: 32,
            rope_theta: 1e7,
            eps: 1e-5,
            mask_token: 63,
            target_kv_layers: vec![0, 1],
            draft_k: 3,
            slots: 2,
            max_context: 32,
        }
    }

    /// Width of one layer's compressed MLA KV entry (`kv_lora + rope`).
    pub fn kv_dim(&self) -> u64 {
        self.kv_lora + self.rope
    }

    /// Target tap indices: KV layers then final hidden.
    pub fn target_taps(&self, target_layers: u64) -> Vec<u64> {
        let mut out: Vec<u64> = self
            .target_kv_layers
            .iter()
            .map(|&l| target_layers + 2 + l)
            .collect();
        out.push(target_layers + 1);
        out
    }

    fn dims(&self) -> Vec<Dim> {
        let fixed = [
            (Vocab, self.vocab),
            (Hidden, self.hidden),
            (Heads, self.heads),
            (HeadDim, self.v_head),
            (Q_LORA, self.q_lora),
            (LATENT, self.kv_lora),
            (NOPE, self.nope),
            (ROPE, self.rope),
            (Ffn, self.intermediate),
            (HC_FFN, self.hc_intermediate),
            (Layers, self.layers),
            (BLOCK, self.draft_k + 1),
            (CTX_KV, self.layers * self.kv_dim()),
            (Seqs, self.slots),
        ];
        let mut dims: Vec<Dim> = fixed.into_iter().map(|(n, v)| Dim::fixed(n, v)).collect();
        dims.push(Dim::bounded(Context, self.max_context));
        dims.push(Dim::bounded(Rows, self.max_context));
        dims
    }
}

struct DflyLayer {
    attn: super::GatedMla<super::Dsa>,
    post_attn_norm: Norm,
    mlp: Swiglu,
}

impl Weights for DflyLayer {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, _: &[DimExpr]) -> Self {
        let hid: DimExpr = Hidden.into();
        Self {
            attn: super::GatedMla::declare_with(m, p, Q_LORA.into()),
            post_attn_norm: part(m, p, "post_attn_norm", std::slice::from_ref(&hid)),
            mlp: part(m, p, "mlp", &[]),
        }
    }
}

struct DflyWeights {
    embed: Embed,
    mtp_enorm: Norm,
    mtp_hnorm: Norm,
    mtp_eh_proj: Linear,
    mtp_gate: Vector,
    layers: Vec<DflyLayer>,
    final_norm: Norm,
    hc_hidden_norm: Norm,
    hc_embed_norm: Norm,
    hc_gate: Linear,
    hc_up: Linear,
    hc_down: Linear,
    head: Linear,
}

impl DflyWeights {
    fn declare(m: &Model) -> Self {
        let mut p = Vec::new();
        let hid: DimExpr = Hidden.into();
        let hid2: DimExpr = Hidden * 2u64;
        let hc: DimExpr = HC_FFN.into();
        Self {
            embed: part(m, &mut p, "embed", &[Vocab.into(), hid.clone()]),
            mtp_enorm: part(m, &mut p, "mtp_enorm", std::slice::from_ref(&hid)),
            mtp_hnorm: part(m, &mut p, "mtp_hnorm", std::slice::from_ref(&hid)),
            mtp_eh_proj: part(m, &mut p, "mtp_eh_proj", &[hid2.clone(), hid.clone()]),
            mtp_gate: part(m, &mut p, "mtp_gate", std::slice::from_ref(&hid)),
            layers: each(m, "layers", Layers, |_| Vec::new()),
            final_norm: part(m, &mut p, "final_norm", std::slice::from_ref(&hid)),
            hc_hidden_norm: part(m, &mut p, "hc_hidden_norm", std::slice::from_ref(&hid)),
            hc_embed_norm: part(m, &mut p, "hc_embed_norm", std::slice::from_ref(&hid)),
            hc_gate: part(m, &mut p, "hc_gate", &[hid2.clone(), hc.clone()]),
            hc_up: part(m, &mut p, "hc_up", &[hid2, hc.clone()]),
            hc_down: part(m, &mut p, "hc_down", &[hc, hid.clone()]),
            head: part(m, &mut p, "head", &[hid, Vocab.into()]),
        }
    }
}

fn port(role: Role, shape: Vec<DimExpr>, dt: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(Shape(shape), dt),
    }
}

/// Builds the DFly2 commit-and-draft step graph producing `draft_k` tokens.
pub fn stepper(c: &DflyConfig) -> Graph {
    let m = Model::new(c.dims());
    let w = DflyWeights::declare(&m);
    let kv_rows: DimExpr = DimExpr::Dim(Rows) + DimExpr::Dim(BLOCK);
    let [
        block_tokens,
        block_pos,
        rope_pos,
        block_slots,
        ctx_kv,
        target_hid,
        kv_pos,
        kv_slots,
        slot0_mask,
    ] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, vec![BLOCK.into()], DType::U32),
            port(Role::Positions, vec![BLOCK.into()], DType::U32),
            port(Role::Positions, vec![BLOCK.into()], DType::U32),
            port(Role::Slots, vec![BLOCK.into()], DType::U32),
            port(Role::Taps, vec![Rows.into(), CTX_KV.into()], DType::F32),
            port(Role::Taps, vec![1u64.into(), Hidden.into()], DType::F32),
            port(Role::Positions, vec![kv_rows.clone()], DType::U32),
            port(Role::Slots, vec![kv_rows], DType::U32),
            port(Role::Taps, vec![BLOCK.into(), 1u64.into()], DType::F32),
        ],
    );

    let kv_ty = TensorType::new(
        Shape(vec![
            Seqs.into(),
            Context.into(),
            1u64.into(),
            LATENT + ROPE,
        ]),
        DType::F32,
    );
    let kv_caches: Vec<Kept> = (0..c.layers).map(|_| m.kept(kv_ty.clone())).collect();

    let scale = 1.0 / ((c.nope + c.rope) as f32).sqrt();
    let kv_dim = c.kv_dim();

    let [h_draft] = m.composite(Composite::Model, || {
        let emb = m.embed(&block_tokens, &w.embed);
        let e0 = emb.slice(0, 0u64, 1u64).rms_norm(&w.mtp_enorm, c.eps);
        let h0 = target_hid.rms_norm(&w.mtp_hnorm, c.eps);
        let fused0 = e0
            .concat(&h0)
            .matmul(&w.mtp_eh_proj)
            .mul_vector(&w.mtp_gate);
        let mut h = emb.add(&fused0.expand(0, BLOCK).mul(&slot0_mask.expand(1, Hidden)));

        for (l, layer) in w.layers.iter().enumerate() {
            let [a_out] = m.composite(Composite::Attention, || {
                let x = h.rms_norm(&layer.attn.input_norm, c.eps);
                let qr = x
                    .matmul(&layer.attn.q_a)
                    .rms_norm(&layer.attn.q_norm, c.eps);
                let q = qr.matmul(&layer.attn.q_b).reshape(vec![
                    BLOCK.into(),
                    Heads.into(),
                    NOPE + ROPE,
                ]);
                let q_nope = q.slice(2, 0u64, NOPE);
                let q_rope = q
                    .slice(2, NOPE, ROPE)
                    .rope(&rope_pos, c.rope_theta, Pairs::Adjacent);
                let kv = x.matmul(&layer.attn.kv_a);
                let latent = kv
                    .slice(1, 0u64, LATENT)
                    .rms_norm(&layer.attn.kv_norm, c.eps);
                let k_pe = kv
                    .slice(1, LATENT, ROPE)
                    .rope(&rope_pos, c.rope_theta, Pairs::Adjacent);
                let kv_draft = latent.concat(&k_pe);
                let kv_hist = ctx_kv.slice(1, l as u64 * kv_dim, kv_dim);
                let kv_both = join_rows(&kv_hist, &kv_draft).reshape(vec![
                    DimExpr::Dim(Rows) + DimExpr::Dim(BLOCK),
                    1u64.into(),
                    LATENT + ROPE,
                ]);
                let k_all = kv_both.append(&kv_caches[l], [&kv_slots, &kv_pos]);

                let set = || {
                    layer.attn.kv_b.stored().reshape(vec![
                        Heads.into(),
                        NOPE + HeadDim,
                        LATENT.into(),
                    ])
                };
                let swap = [1, 0, 2];
                let to_lat = set().slice(1, 0u64, NOPE).permute(&[0, 2, 1]);
                let q_abs = q_nope
                    .permute(&swap)
                    .matmul_rows(&to_lat)
                    .permute(&swap)
                    .concat(&q_rope);
                let raw = m.attend_rows_sinks(
                    Mask::Causal,
                    scale,
                    [&q_abs, &k_all, &k_all],
                    [&block_slots, &block_pos],
                    None,
                    layer.attn.sinks.stored(),
                );
                let to_val = set().slice(1, NOPE, HeadDim);
                let attn = raw
                    .slice(2, 0u64, LATENT)
                    .permute(&swap)
                    .matmul_rows(&to_val)
                    .permute(&swap);
                let gate = x.matmul(&layer.attn.linear_gate).act(Act::Sigmoid);
                let o_in = attn.reshape(vec![BLOCK.into(), Heads * HeadDim]).mul(&gate);
                [o_in
                    .matmul(&layer.attn.o)
                    .rms_norm(&layer.attn.post_proj_norm, c.eps)]
            });
            h = h.add(&a_out);

            let [m_out] = m.composite(Composite::Mlp, || {
                let x = h.rms_norm(&layer.post_attn_norm, c.eps);
                [layer.mlp.eval(&x)]
            });
            h = h.add(&m_out);
        }

        [h.rms_norm(&w.final_norm, c.eps)]
    });

    let mut prev_tok = block_tokens.slice(0, 0u64, 1u64);
    let mut drafted: Vec<Tensor> = Vec::with_capacity(c.draft_k as usize);
    for s in 0..c.draft_k {
        let h_s = h_draft.slice(0, s + 1, 1u64);
        let e_prev = m.embed(&prev_tok, &w.embed);
        let comb = h_s
            .rms_norm(&w.hc_hidden_norm, c.eps)
            .concat(&e_prev.rms_norm(&w.hc_embed_norm, c.eps));
        let gated = comb
            .matmul(&w.hc_gate)
            .act(Act::Silu)
            .mul(&comb.matmul(&w.hc_up));
        let h_corr = h_s.add(&gated.matmul(&w.hc_down));
        let logits = h_corr.matmul(&w.head);
        let tok = logits.top_k(1u64).reshape(vec![1u64.into()]);
        prev_tok = tok.clone();
        drafted.push(tok);
    }
    let out_ports: Vec<(Role, &Tensor)> = drafted.iter().map(|t| (Role::Tokens, t)).collect();
    m.finish_many(&out_ports)
}

/// Shards a DFly2 stepper graph across ranks.
pub fn shard(
    g: &Graph,
    parts: &Parts,
    shares: &Shares,
    moe: impl Into<MoeShard>,
) -> Result<Sharded, VerifyError> {
    let mut sharded = shard_mode(g, parts, shares, moe)?;
    shard_topk(&mut sharded.graph, parts, shares);
    sharded
        .whole
        .retain(|w| sharded.graph.weights[w.weight as usize].ty.placement == Placement::Replicated);
    verify(&sharded.graph)?;
    Ok(sharded)
}
