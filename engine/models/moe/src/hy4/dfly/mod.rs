//! Hy4-flash built-in DFly2 / DFly v2.1 speculative drafter (`model.dfly_layers.*`).

mod config;
mod shard;

pub use config::{DflyConfidence, DflyConfig, DflyCorrection, DflyFusion};
pub use shard::shard;

use config::{
    BLOCK, CONF_IN, CTX_KV, HC_FFN, KFLY_HID_FFN, KFLY_KV_FFN, LATENT, LC_FFN, LC_RANK, LC_SLOTS,
    Q_LORA,
};
use tessera_graph::Graph;
use tessera_models_core::shared::{NOPE, ROPE, Swiglu, join_rows, part};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, DimExpr, Embed, EntryKind, Kept, Linear, Mask, Model, Norm, Pairs,
    PathSeg, Port, Role, Shape, Tensor, TensorType, Vector, Weights, each,
};

struct DflyLayer {
    attn: super::GatedMla<super::Dsa>,
    post_attn_norm: Norm,
    mlp: Swiglu,
}

impl DflyLayer {
    fn declare_mode(m: &Model, p: &mut Vec<PathSeg>, post_norm: bool) -> Self {
        let hid: DimExpr = Hidden.into();
        Self {
            attn: super::GatedMla::declare_with(m, p, Q_LORA.into(), post_norm),
            post_attn_norm: part(m, p, "post_attn_norm", std::slice::from_ref(&hid)),
            mlp: part(m, p, "mlp", &[]),
        }
    }
}

struct KflyKvAdapter {
    norm: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Weights for KflyKvAdapter {
    fn declare(m: &Model, p: &mut Vec<PathSeg>, _: &[DimExpr]) -> Self {
        let lat: DimExpr = LATENT.into();
        let ffn: DimExpr = KFLY_KV_FFN.into();
        Self {
            norm: part(m, p, "norm", std::slice::from_ref(&lat)),
            gate: part(m, p, "gate", &[lat.clone(), ffn.clone()]),
            up: part(m, p, "up", &[lat.clone(), ffn.clone()]),
            down: part(m, p, "down", &[ffn, lat]),
        }
    }
}

struct KflyAdapter {
    hid_norm: Norm,
    hid_gate: Linear,
    hid_up: Linear,
    hid_down: Linear,
    kv: Vec<KflyKvAdapter>,
}

impl KflyAdapter {
    fn declare(m: &Model) -> Self {
        let mut p = vec![PathSeg::Field("kfly_ad".into())];
        let hid: DimExpr = Hidden.into();
        let hffn: DimExpr = KFLY_HID_FFN.into();
        let hid_norm = part(m, &mut p, "hid_norm", std::slice::from_ref(&hid));
        let hid_gate = part(m, &mut p, "hid_gate", &[hid.clone(), hffn.clone()]);
        let hid_up = part(m, &mut p, "hid_up", &[hid.clone(), hffn.clone()]);
        let hid_down = part(m, &mut p, "hid_down", &[hffn, hid]);
        let kv = each(m, "kfly_ad_kv", Layers, |_| Vec::new());
        Self {
            hid_norm,
            hid_gate,
            hid_up,
            hid_down,
            kv,
        }
    }
}

struct HiddenCorrectionWeights {
    hidden_norm: Norm,
    embed_norm: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

struct LogitCorrectionWeights {
    hidden_norm: Norm,
    embed_norm: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
    out_proj: Linear,
    slot_scale: Option<Vector>,
}

enum CorrectionWeights {
    None,
    Hidden(HiddenCorrectionWeights),
    Logit(LogitCorrectionWeights),
}

struct ConfidenceWeights {
    proj: Linear,
    bias: Vector,
    with_lc: bool,
}

struct DflyWeights {
    embed: Embed,
    mtp_enorm: Norm,
    mtp_hnorm: Norm,
    mtp_eh_proj: Linear,
    mtp_gate: Vector,
    mtp_gate1: Option<Vector>,
    mtp_gate2: Option<Vector>,
    layers: Vec<DflyLayer>,
    final_norm: Norm,
    correction: CorrectionWeights,
    confidence: Option<ConfidenceWeights>,
    head: Linear,
    kfly_ad: Option<KflyAdapter>,
}

impl DflyWeights {
    fn declare(m: &Model, c: &DflyConfig, has_kfly_ad: bool) -> Self {
        let mut p = Vec::new();
        let [hid, hid2] = [Hidden.into(), Hidden * 2u64];
        let norm = |p: &mut Vec<PathSeg>, n| part(m, p, n, std::slice::from_ref(&hid));
        let layers =
            tessera_models_core::shared::each_part(&mut p, "layers", c.layers as usize, |p| {
                DflyLayer::declare_mode(m, p, c.post_proj_norm)
            });
        let block_w = c.block_width();
        let fuse012 = c.fusion == DflyFusion::Fuse012;
        let embed = part(m, &mut p, "embed", &[Vocab.into(), hid.clone()]);
        let mtp_enorm = norm(&mut p, "mtp_enorm");
        let mtp_hnorm = norm(&mut p, "mtp_hnorm");
        let mtp_eh_proj = part(m, &mut p, "mtp_eh_proj", &[hid2.clone(), hid.clone()]);
        let mtp_gate = part(m, &mut p, "mtp_gate", std::slice::from_ref(&hid));
        let mtp_gate1 = (fuse012 && block_w > 1)
            .then(|| part(m, &mut p, "mtp_gate1", std::slice::from_ref(&hid)));
        let mtp_gate2 = (fuse012 && block_w > 2)
            .then(|| part(m, &mut p, "mtp_gate2", std::slice::from_ref(&hid)));
        let final_norm = norm(&mut p, "final_norm");
        let correction = match c.correction {
            DflyCorrection::None => CorrectionWeights::None,
            DflyCorrection::Hidden { .. } => {
                let hc: DimExpr = HC_FFN.into();
                CorrectionWeights::Hidden(HiddenCorrectionWeights {
                    hidden_norm: norm(&mut p, "hc_hidden_norm"),
                    embed_norm: norm(&mut p, "hc_embed_norm"),
                    gate: part(m, &mut p, "hc_gate", &[hid2.clone(), hc.clone()]),
                    up: part(m, &mut p, "hc_up", &[hid2, hc.clone()]),
                    down: part(m, &mut p, "hc_down", &[hc, hid.clone()]),
                })
            }
            DflyCorrection::Logit { num_slots, .. } => {
                let (lc, rank): (DimExpr, DimExpr) = (LC_FFN.into(), LC_RANK.into());
                CorrectionWeights::Logit(LogitCorrectionWeights {
                    hidden_norm: norm(&mut p, "lc_hidden_norm"),
                    embed_norm: norm(&mut p, "lc_embed_norm"),
                    gate: part(m, &mut p, "lc_gate", &[hid2.clone(), lc.clone()]),
                    up: part(m, &mut p, "lc_up", &[hid2, lc.clone()]),
                    down: part(m, &mut p, "lc_down", &[lc, rank.clone()]),
                    out_proj: part(m, &mut p, "lc_out_proj", &[rank, Vocab.into()]),
                    slot_scale: num_slots
                        .map(|_| part(m, &mut p, "lc_slot_scale", &[LC_SLOTS.into()])),
                })
            }
        };
        let confidence = c.confidence.map(|cf| ConfidenceWeights {
            proj: part(m, &mut p, "conf_proj", &[CONF_IN.into(), 1u64.into()]),
            bias: part(m, &mut p, "conf_bias", &[1u64.into()]),
            with_lc: cf.with_lc && matches!(c.correction, DflyCorrection::Logit { .. }),
        });
        Self {
            embed,
            mtp_enorm,
            mtp_hnorm,
            mtp_eh_proj,
            mtp_gate,
            mtp_gate1,
            mtp_gate2,
            layers,
            final_norm,
            correction,
            confidence,
            head: part(m, &mut p, "head", &[hid, Vocab.into()]),
            kfly_ad: has_kfly_ad.then(|| KflyAdapter::declare(m)),
        }
    }
}

fn eval_confidence(conf: &ConfidenceWeights, h_s: &Tensor, lc_low: Option<&Tensor>) -> Tensor {
    let x = match (conf.with_lc, lc_low) {
        (true, Some(low)) => h_s.concat(low),
        _ => h_s.clone(),
    };
    x.matmul(&conf.proj)
        .add_vector(&conf.bias)
        .act(Act::Sigmoid)
}

fn join1(a: &Tensor, b: &Tensor) -> Tensor {
    const SWAP: [u32; 3] = [0, 2, 1];
    a.permute(&SWAP).concat(&b.permute(&SWAP)).permute(&SWAP)
}

fn stack_steps(mut xs: Vec<Tensor>, width: DimExpr) -> Tensor {
    let n = xs.len() as u64;
    let mut iter = xs
        .drain(..)
        .map(|t| t.reshape(vec![Picks.into(), 1u64.into(), width.clone()]));
    let mut acc = iter.next().expect("at least one draft step");
    for x in iter {
        acc = join1(&acc, &x);
    }
    acc.reshape(vec![Picks * n, width])
}

/// Builds the DFly commit-and-draft step graph.
pub fn stepper(c: &DflyConfig) -> Graph {
    let m = Model::new(c.dims());
    let has_kfly_ad = c.kfly_hid_ffn > 0 && c.kfly_kv_ffn > 0;
    let w = DflyWeights::declare(&m, c, has_kfly_ad);
    let block_w = c.block_width();
    let queries: DimExpr = DimExpr::Dim(Picks) * DimExpr::Dim(BLOCK);
    let kv_rows: DimExpr = DimExpr::Dim(Rows) + queries.clone();
    let p = |role, s: Vec<DimExpr>, dt| Port {
        role,
        ty: TensorType::new(Shape(s), dt),
    };
    let qv = || vec![queries.clone()];
    let [
        block_tokens,
        block_pos,
        rope_pos,
        block_slots,
        ctx_kv,
        target_hid,
        kv_pos,
        kv_slots,
    ] = m.entry(
        EntryKind::Step,
        [
            p(Role::Tokens, qv(), DType::U32),
            p(Role::Positions, qv(), DType::U32),
            p(Role::Positions, qv(), DType::U32),
            p(Role::Slots, qv(), DType::U32),
            p(Role::Taps, vec![Rows.into(), CTX_KV.into()], DType::F32),
            p(Role::Taps, vec![Picks.into(), Hidden.into()], DType::F32),
            p(Role::Positions, vec![kv_rows.clone()], DType::U32),
            p(Role::Slots, vec![kv_rows], DType::U32),
        ],
    );
    let kv_sh = vec![Seqs.into(), Context.into(), 1u64.into(), LATENT + ROPE];
    let kv_ty = TensorType::new(kv_sh, DType::F32);
    let kv_caches: Vec<Kept> = (0..c.layers).map(|_| m.kept(kv_ty.clone())).collect();
    let (scale, kv_dim) = (1.0 / ((c.nope + c.rope) as f32).sqrt(), c.kv_dim());
    let mask = if c.window > 0 && c.window < c.max_context {
        Mask::Back(c.window - 1)
    } else {
        Mask::Causal
    };
    let ph = || vec![Picks.into(), Hidden.into()];
    let p1h = || vec![Picks.into(), 1u64.into(), Hidden.into()];
    let pbh = || vec![Picks.into(), BLOCK.into(), Hidden.into()];

    let [h_draft, e0_emb] = m.composite(Composite::Model, || {
        let emb = m.embed(&block_tokens, &w.embed);
        let emb_3d = emb.reshape(pbh());
        let e0_raw = emb_3d.slice(1, 0u64, 1u64).reshape(ph());
        let target_hid = if let Some(ad) = &w.kfly_ad {
            let xn = target_hid.clone().rms_norm(&ad.hid_norm, c.eps);
            let g = xn
                .matmul(&ad.hid_gate)
                .act(Act::Silu)
                .mul(&target_hid.matmul(&ad.hid_up));
            target_hid.add(&g.matmul(&ad.hid_down))
        } else {
            target_hid
        };
        let fused = e0_raw
            .clone()
            .rms_norm(&w.mtp_enorm, c.eps)
            .concat(&target_hid.rms_norm(&w.mtp_hnorm, c.eps))
            .matmul(&w.mtp_eh_proj);
        let s0 = emb_3d
            .slice(1, 0u64, 1u64)
            .add(&fused.mul_vector(&w.mtp_gate).reshape(p1h()));
        let mut pieces = vec![s0];
        if let Some(g1) = &w.mtp_gate1 {
            pieces.push(
                emb_3d
                    .slice(1, 1u64, 1u64)
                    .add(&fused.mul_vector(g1).reshape(p1h())),
            );
        }
        if let Some(g2) = &w.mtp_gate2 {
            pieces.push(
                emb_3d
                    .slice(1, 2u64, 1u64)
                    .add(&fused.mul_vector(g2).reshape(p1h())),
            );
        }
        let fused_n = pieces.len() as u64;
        if block_w > fused_n {
            pieces.push(emb_3d.slice(1, fused_n, block_w - fused_n));
        }
        let mut h = if pieces.len() == 1 {
            pieces
                .into_iter()
                .next()
                .expect("at least one fused block slot")
                .reshape(vec![queries.clone(), Hidden.into()])
        } else {
            let swap = [0, 2, 1];
            let mut iter = pieces.into_iter();
            let mut joined = iter
                .next()
                .expect("at least one fused block slot")
                .permute(&swap);
            for piece in iter {
                joined = joined.concat(&piece.permute(&swap));
            }
            joined
                .permute(&swap)
                .reshape(vec![queries.clone(), Hidden.into()])
        };

        for (l, layer) in w.layers.iter().enumerate() {
            let [a_out] = m.composite(Composite::Attention, || {
                let x = h.rms_norm(&layer.attn.input_norm, c.eps);
                let (qa, kv, gate_raw) = (
                    x.matmul(&layer.attn.q_a),
                    x.matmul(&layer.attn.kv_a),
                    x.matmul(&layer.attn.linear_gate),
                );
                let q = qa
                    .rms_norm(&layer.attn.q_norm, c.eps)
                    .matmul(&layer.attn.q_b)
                    .reshape(vec![queries.clone(), Heads.into(), NOPE + ROPE]);
                let q_rope = q
                    .slice(2, NOPE, ROPE)
                    .rope(&rope_pos, c.rope_theta, Pairs::Adjacent);
                let (la, pe) = (kv.slice(1, 0u64, LATENT), kv.slice(1, LATENT, ROPE));
                let latent = la.rms_norm(&layer.attn.kv_norm, c.eps);
                let k_pe = pe.rope(&rope_pos, c.rope_theta, Pairs::Adjacent);
                let kv_hist = if let Some(ad) = &w.kfly_ad {
                    let ka = &ad.kv[l];
                    let off = l as u64 * kv_dim;
                    let lat = ctx_kv.slice(1, off, LATENT);
                    let pe = ctx_kv.slice(1, off + c.kv_lora, ROPE);
                    let ln = lat.clone().rms_norm(&ka.norm, c.eps);
                    let g = ln.matmul(&ka.gate).act(Act::Silu).mul(&lat.matmul(&ka.up));
                    lat.add(&g.matmul(&ka.down)).concat(&pe)
                } else {
                    ctx_kv.slice(1, l as u64 * kv_dim, kv_dim)
                };
                let kv_both = join_rows(&kv_hist, &latent.concat(&k_pe)).reshape(vec![
                    DimExpr::Dim(Rows) + queries.clone(),
                    1u64.into(),
                    LATENT + ROPE,
                ]);
                let k_all = kv_both.append(&kv_caches[l], [&kv_slots, &kv_pos]);
                let set = || {
                    let sh = vec![Heads.into(), NOPE + HeadDim, LATENT.into()];
                    layer.attn.kv_b.stored().reshape(sh)
                };
                let swap = [1, 0, 2];
                let to_lat = set().slice(1, 0u64, NOPE).permute(&[0, 2, 1]);
                let q_abs = q
                    .slice(2, 0u64, NOPE)
                    .permute(&swap)
                    .matmul_rows(&to_lat)
                    .permute(&swap)
                    .concat(&q_rope);
                let raw = m.attend_rows_sinks(
                    mask,
                    scale,
                    [&q_abs, &k_all, &k_all],
                    [&block_slots, &block_pos],
                    None,
                    layer.attn.sinks.stored(),
                );
                let attn = raw
                    .slice(2, 0u64, LATENT)
                    .permute(&swap)
                    .matmul_rows(&set().slice(1, NOPE, HeadDim))
                    .permute(&swap);
                let gate = gate_raw.act(Act::Sigmoid);
                let proj = attn
                    .reshape(vec![queries.clone(), Heads * HeadDim])
                    .mul(&gate)
                    .matmul(&layer.attn.o);
                [match &layer.attn.post_proj_norm {
                    Some(norm) => proj.rms_norm(norm, c.eps),
                    None => proj,
                }]
            });
            h = h.add(&a_out);
            let [m_out] = m.composite(Composite::Mlp, || {
                [layer.mlp.eval(&h.rms_norm(&layer.post_attn_norm, c.eps))]
            });
            h = h.add(&m_out);
        }
        [h.rms_norm(&w.final_norm, c.eps), e0_raw]
    });

    let h_draft_3d = h_draft.reshape(pbh());
    let offset = c.slot_offset();
    let mut prev_emb = e0_emb;
    let mut drafted: Vec<Tensor> = Vec::with_capacity(c.draft_k as usize);

    let conf_all = match &w.correction {
        CorrectionWeights::Hidden(hc) => {
            let mut corr_hs: Vec<Tensor> = Vec::with_capacity(c.draft_k as usize);
            for s in 0..c.draft_k {
                let h_s = h_draft_3d.slice(1, offset + s, 1u64).reshape(ph());
                let comb = h_s
                    .rms_norm(&hc.hidden_norm, c.eps)
                    .concat(&prev_emb.rms_norm(&hc.embed_norm, c.eps));
                let (g_raw, u_raw) = (comb.matmul(&hc.gate), comb.matmul(&hc.up));
                let corrected = h_s.add(&g_raw.act(Act::Silu).mul(&u_raw).matmul(&hc.down));
                if w.confidence.is_some() {
                    corr_hs.push(corrected.clone());
                }
                let tok = corrected
                    .matmul(&w.head)
                    .top_k(1u64)
                    .reshape(vec![Picks.into()]);
                if s + 1 < c.draft_k {
                    prev_emb = m.embed(&tok, &w.embed);
                }
                drafted.push(tok);
            }
            w.confidence.as_ref().map(|cf| {
                eval_confidence(cf, &stack_steps(corr_hs, Hidden.into()), None)
                    .reshape(vec![Picks.into(), c.draft_k.into()])
            })
        }
        CorrectionWeights::Logit(lc) => {
            let step_h = if offset == 0 && c.draft_k == block_w {
                h_draft
            } else {
                h_draft_3d
                    .slice(1, offset, c.draft_k)
                    .reshape(vec![Picks * c.draft_k, Hidden.into()])
            };
            let base_logits =
                step_h
                    .matmul(&w.head)
                    .reshape(vec![Picks.into(), c.draft_k.into(), Vocab.into()]);
            let h_lc_norm = step_h.rms_norm(&lc.hidden_norm, c.eps).reshape(vec![
                Picks.into(),
                c.draft_k.into(),
                Hidden.into(),
            ]);
            let mut lc_lows: Vec<Tensor> = Vec::with_capacity(c.draft_k as usize);
            for s in 0..c.draft_k {
                let h_s_norm = h_lc_norm.slice(1, s, 1u64).reshape(ph());
                let comb = h_s_norm.concat(&prev_emb.rms_norm(&lc.embed_norm, c.eps));
                let (g_raw, u_raw) = (comb.matmul(&lc.gate), comb.matmul(&lc.up));
                let mut low = g_raw.act(Act::Silu).mul(&u_raw).matmul(&lc.down);
                if let Some(slot_scale) = &lc.slot_scale {
                    let sc = slot_scale
                        .stored()
                        .reshape(vec![1u64.into(), LC_SLOTS.into()])
                        .slice(1, s, 1u64)
                        .expand(0, Picks)
                        .expand(1, LC_RANK);
                    low = low.mul(&sc);
                }
                let delta = low.matmul(&lc.out_proj);
                let base_s = base_logits
                    .slice(1, s, 1u64)
                    .reshape(vec![Picks.into(), Vocab.into()]);
                let tok = base_s.add(&delta).top_k(1u64).reshape(vec![Picks.into()]);
                if w.confidence.as_ref().is_some_and(|cf| cf.with_lc) {
                    lc_lows.push(low);
                }
                if s + 1 < c.draft_k {
                    prev_emb = m.embed(&tok, &w.embed);
                }
                drafted.push(tok);
            }
            w.confidence.as_ref().map(|cf| {
                let stacked = cf.with_lc.then(|| stack_steps(lc_lows, LC_RANK.into()));
                eval_confidence(cf, &step_h, stacked.as_ref())
                    .reshape(vec![Picks.into(), c.draft_k.into()])
            })
        }
        CorrectionWeights::None => {
            let step_h = if offset == 0 && c.draft_k == block_w {
                h_draft
            } else {
                h_draft_3d
                    .slice(1, offset, c.draft_k)
                    .reshape(vec![Picks * c.draft_k, Hidden.into()])
            };
            let base_logits =
                step_h
                    .matmul(&w.head)
                    .reshape(vec![Picks.into(), c.draft_k.into(), Vocab.into()]);
            for s in 0..c.draft_k {
                let tok = base_logits
                    .slice(1, s, 1u64)
                    .reshape(vec![Picks.into(), Vocab.into()])
                    .top_k(1u64)
                    .reshape(vec![Picks.into()]);
                drafted.push(tok);
            }
            w.confidence.as_ref().map(|cf| {
                eval_confidence(cf, &step_h, None).reshape(vec![Picks.into(), c.draft_k.into()])
            })
        }
    };

    let mut out: Vec<(Role, &Tensor)> = drafted.iter().map(|t| (Role::Tokens, t)).collect();
    if let Some(ref c_t) = conf_all {
        out.push((Role::Taps, c_t));
    }
    m.finish_many(&out)
}
