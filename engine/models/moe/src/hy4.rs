//! Tencent Hy4: 4-stream iHC, gated MLA with sinks, MoE.

use engram::EngramBlock;
use indexer::{CompressedIndexer, pick_standard};
use moe::LatentMoe;
use tessera_models_core::shared::{
    CalibTaps, HyperWeights, Indexer, NOPE, ROPE, Steps, Swiglu, cat, declare_parts, each_part,
    hc_post, part, port, push_visual, rows, step_ports_vis,
};

mod config;
pub mod dfly;
mod engram;
mod indexer;
pub mod kfly;
mod moe;
pub mod vision;
pub use config::{Config, Engram};
pub use engram::{parse_engram_plan, pcg64_odd_multipliers};
pub use indexer::IndexKind;
pub use kfly::{KflyMeldConfig, KflyMeldMode};
pub use moe::{LatentExperts, PlainLatent, RotatedLatent};
use std::marker::PhantomData;
use tessera_trace::DimName::*;
use tessera_trace::pick;
use tessera_trace::{
    Act, CalibTap, Composite, DType, Dim, DimExpr, DimName, Embed, EntryKind, Graph, Kept, Linear,
    Mask, Model, Norm, Pairs, PathSeg, Role, Size, Tensor, TensorType, Vector,
};
pub use vision::{VisionConfig, vision_program};

pub(super) const Q_LATENT: DimName = DimName::named("QLatent");
pub(super) const LATENT: DimName = DimName::named("Latent");
pub(super) const SWA_HEADS: DimName = DimName::named("SwaHeads");
pub(super) const DENSE_FFN: DimName = DimName::named("DenseFfn");
pub(super) const ROUTED_HIDDEN: DimName = DimName::named("RoutedHidden");
pub(super) const HC: DimName = DimName::named("Hc");
pub(super) const HC_MIX: DimName = DimName::named("HcMix");
pub(super) const HC_SCALE: DimName = DimName::named("HcScale");
pub(super) const DSA_LAYERS: DimName = DimName::named("DsaLayers");
pub(super) const SWA_LAYERS: DimName = DimName::named("SwaLayers");
pub(super) const DENSE_LAYERS: DimName = DimName::named("DenseLayers");
pub(super) const MOE_LAYERS: DimName = DimName::named("MoeLayers");
pub(super) const ENGRAM_LAYERS: DimName = DimName::named("EngramLayers");
pub(super) const ENGRAM_HEADS: DimName = DimName::named("EngramHeads");
pub(super) const ENGRAM_HEAD_DIM: DimName = DimName::named("EngramHeadDim");
pub(super) const ENGRAM_DIM: DimName = DimName::named("EngramDim");
pub(super) const IDX_HEADS: DimName = DimName::named("IdxHeads");
pub(super) const IDX_DIM: DimName = DimName::named("IdxDim");
pub(super) const IDX_NOPE: DimName = DimName::named("IdxNope");
pub(super) const IDX_RATIO: DimName = DimName::named("IdxRatio");
pub(super) const INDEX_KEEP: DimName = DimName::named("IndexKeep");
pub(super) const IDX_RAW_DIM: DimName = DimName::named("IdxRawDim");
pub(super) const IDX_GRP_DIM: DimName = DimName::named("IdxGrpDim");

/// Epsilon for Engram RMSNorm layers.
pub(super) const ENGRAM_EPS: f32 = f32::EPSILON;

fn hc_pre(w: &HyperWeights, hyper: &Tensor, lead: &[DimExpr], c: &Config) -> [Tensor; 2] {
    let axis = lead.len() as u32;
    let flat = hyper.reshape(cat(lead, [HC * Hidden]));
    let mixes = flat.rms(c.eps).matmul(&w.fn_w);
    let swap: Vec<u32> = (0..axis).chain([axis + 1, axis]).collect();
    let scaled = mixes
        .reshape(cat(lead, [HC_SCALE.into(), HC.into()]))
        .permute(&swap)
        .mul_vector(&w.scale)
        .permute(&swap)
        .reshape(cat(lead, [HC_MIX.into()]))
        .add_vector(&w.base);
    let pre = scaled
        .slice(axis, 0u64, HC)
        .act(Act::Sigmoid)
        .shift(c.hc_eps);
    let post = scaled
        .slice(axis, HC, HC)
        .act(Act::Sigmoid)
        .scale(c.hc_magnitude)
        .shift(c.hc_eps);
    [hyper.mix(axis, &pre), post]
}

fn hc_collapse(w: &HyperWeights, hyper: &Tensor, lead: &[DimExpr], c: &Config) -> Tensor {
    let axis = lead.len() as u32;
    let flat = hyper.reshape(cat(lead, [HC * Hidden]));
    let mixes = flat
        .rms(c.eps)
        .matmul(&w.fn_w)
        .reshape(cat(lead, [HC.into(), 1u64.into()]))
        .mul_vector(&w.scale)
        .reshape(cat(lead, [HC.into()]));
    let pre = mixes.add_vector(&w.base).act(Act::Sigmoid).shift(c.hc_eps);
    hyper.mix(axis, &pre)
}

pub(super) struct Dsa;
struct Swa;

pub(super) trait HeadCount {
    const DIM: DimName;
}

impl HeadCount for Dsa {
    const DIM: DimName = Heads;
}

impl HeadCount for Swa {
    const DIM: DimName = SWA_HEADS;
}

/// Indexer input for one attention block.
enum IdxInput<'a> {
    None,
    Compressed(&'a CompressedIndexer, Option<(&'a Kept, &'a Kept)>),
    Standard(&'a Indexer, Option<&'a Kept>),
    Given(Tensor),
}

/// Gated absorbed MLA block with per-head sinks.
pub(super) struct GatedMla<H: HeadCount> {
    pub(super) input_norm: Norm,
    pub(super) q_a: Linear,
    pub(super) q_norm: Norm,
    pub(super) q_b: Linear,
    pub(super) kv_a: Linear,
    pub(super) kv_norm: Norm,
    pub(super) kv_b: Linear,
    pub(super) linear_gate: Linear,
    pub(super) o: Linear,
    pub(super) post_proj_norm: Option<Norm>,
    pub(super) sinks: Vector,
    _heads: PhantomData<H>,
}

impl<H: HeadCount> GatedMla<H> {
    pub(super) fn declare_with(
        m: &Model,
        path: &mut Vec<PathSeg>,
        q_lat: DimExpr,
        post_norm: bool,
    ) -> Self {
        let nh: DimExpr = H::DIM.into();
        let hid: DimExpr = Hidden.into();
        let lat: DimExpr = LATENT.into();
        let qk = nh.clone() * (NOPE + ROPE);
        let kvb = nh.clone() * (NOPE + HeadDim);
        let vo = nh.clone() * HeadDim;
        Self {
            input_norm: part(m, path, "input_norm", std::slice::from_ref(&hid)),
            q_a: part(m, path, "q_a", &[hid.clone(), q_lat.clone()]),
            q_norm: part(m, path, "q_norm", std::slice::from_ref(&q_lat)),
            q_b: part(m, path, "q_b", &[q_lat, qk]),
            kv_a: part(m, path, "kv_a", &[hid.clone(), LATENT + ROPE]),
            kv_norm: part(m, path, "kv_norm", std::slice::from_ref(&lat)),
            kv_b: part(m, path, "kv_b", &[lat, kvb]),
            linear_gate: part(m, path, "linear_gate", &[hid.clone(), vo.clone()]),
            o: part(m, path, "o", &[vo, hid.clone()]),
            post_proj_norm: post_norm
                .then(|| part(m, path, "post_proj_norm", std::slice::from_ref(&hid))),
            sinks: part(m, path, "sinks", &[nh]),
            _heads: PhantomData,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply(
        &self,
        m: &Model,
        c: &Config,
        h_in: &Tensor,
        positions: &Tensor,
        mrope: Option<&Tensor>,
        lead: &[DimExpr],
        mask: Mask,
        theta: f32,
        step: Option<(&Kept, &Tensor)>,
        idx: IdxInput<'_>,
        tap_kv: bool,
        taps: &CalibTaps,
    ) -> (Tensor, Option<Tensor>, Option<Tensor>) {
        let nh = H::DIM;
        let feat = lead.len() as u32;
        let head_ax = feat + 1;
        let h = h_in.rms_norm(&self.input_norm, c.eps);
        let idx_k = match &idx {
            IdxInput::Standard(ix, _) => Some(h.matmul(&ix.wk)),
            _ => None,
        };
        let qr = h.matmul(&self.q_a).rms_norm(&self.q_norm, c.eps);
        taps.note(CalibTap::QResid, &qr);
        let (picked, share_picked) = match idx {
            IdxInput::None => (None, None),
            IdxInput::Compressed(ix, caches) => {
                let p = ix.pick(
                    m,
                    c,
                    &h,
                    &qr,
                    positions,
                    mrope,
                    lead,
                    step.map(|(_, s)| s),
                    caches,
                );
                (Some(p), None)
            }
            IdxInput::Standard(ix, cache) => {
                let st = step.and_then(|(_, s)| cache.map(|k| (s, k)));
                let p = pick_standard(
                    ix,
                    c,
                    [&qr, &h, positions],
                    idx_k.expect("index k"),
                    mrope,
                    lead,
                    st,
                );
                (Some(p.clone()), Some(p))
            }
            IdxInput::Given(k) => (Some(k), None),
        };
        let turn = |t: Tensor| match mrope {
            Some(mr) => t.mrope_pairs(mr, theta, c.mrope_section, true, Pairs::Adjacent),
            None => t.rope(positions, theta, Pairs::Adjacent),
        };
        let q = qr
            .matmul(&self.q_b)
            .reshape(cat(lead, [nh.into(), NOPE + ROPE]));
        let q_nope = q.slice(head_ax, 0u64, NOPE);
        let q_rope = turn(q.slice(head_ax, NOPE, ROPE));
        let kv = h.matmul(&self.kv_a);
        let latent = kv.slice(feat, 0u64, LATENT).rms_norm(&self.kv_norm, c.eps);
        taps.note(CalibTap::KvLatent, &latent);
        let shared = turn(kv.slice(feat, LATENT, ROPE));
        let scale = 1.0 / ((c.nope + c.rope) as f32).sqrt();
        let sinks = self.sinks.stored();
        let mut tapped_kv = None;
        let out = match step {
            None => {
                let q_cat = q_nope.concat(&q_rope);
                let per_head = latent
                    .matmul(&self.kv_b)
                    .reshape(cat(lead, [nh.into(), NOPE + HeadDim]));
                let sh_exp = shared
                    .reshape(cat(lead, [1u64.into(), ROPE.into()]))
                    .expand(feat, nh);
                let k = per_head.slice(head_ax, 0u64, NOPE).concat(&sh_exp);
                let v = per_head.slice(head_ax, NOPE, HeadDim);
                m.attend_sinks(mask, scale, [&q_cat, &k, &v], picked.as_ref(), sinks)
            }
            Some((kv_cache, slots)) => {
                let by = [slots, positions];
                let kv_flat = latent.concat(&shared);
                let kv_row = kv_flat.reshape(cat(lead, [1u64.into(), LATENT + ROPE]));
                let k_all = kv_row.append(kv_cache, by);
                if tap_kv {
                    tapped_kv = Some(kv_flat);
                }
                let set = || {
                    self.kv_b
                        .stored()
                        .reshape(vec![nh.into(), NOPE + HeadDim, LATENT.into()])
                };
                let swap = [1, 0, 2];
                let to_lat = set().slice(1, 0u64, NOPE).permute(&[0, 2, 1]);
                let q_abs = q_nope
                    .permute(&swap)
                    .matmul_rows(&to_lat)
                    .permute(&swap)
                    .concat(&q_rope);
                let raw = m.attend_rows_sinks(
                    mask,
                    scale,
                    [&q_abs, &k_all, &k_all],
                    by,
                    picked.as_ref(),
                    sinks,
                );
                let to_val = set().slice(1, NOPE, HeadDim);
                raw.slice(2, 0u64, LATENT)
                    .permute(&swap)
                    .matmul_rows(&to_val)
                    .permute(&swap)
            }
        };
        let gate = h.matmul(&self.linear_gate).act(Act::Sigmoid);
        let o_in = out.reshape(cat(lead, [nh * HeadDim])).mul(&gate);
        taps.note(CalibTap::OIn, &o_in);
        let proj = o_in.matmul(&self.o);
        let out = match &self.post_proj_norm {
            Some(norm) => proj.rms_norm(norm, c.eps),
            None => proj,
        };
        (out, tapped_kv, share_picked)
    }
}

/// Layer-0 dense SwiGLU MLP with optional post-FC2 norm.
struct DenseMlp {
    post_attn_norm: Norm,
    mlp: Swiglu,
    post_fc2_norm: Option<Norm>,
}

impl DenseMlp {
    fn declare_mode(m: &Model, path: &mut Vec<PathSeg>, post_norm: bool) -> Self {
        let hid: DimExpr = Hidden.into();
        Self {
            post_attn_norm: part(m, path, "post_attn_norm", std::slice::from_ref(&hid)),
            mlp: part(m, path, "mlp", &[hid.clone(), DENSE_FFN.into()]),
            post_fc2_norm: post_norm
                .then(|| part(m, path, "post_fc2_norm", std::slice::from_ref(&hid))),
        }
    }
}

enum Indexers {
    None,
    Compressed(Vec<CompressedIndexer>),
    Standard(Vec<Indexer>),
}

struct Hy4<E: LatentExperts> {
    embed: Embed,
    engram: Vec<EngramBlock>,
    attn_hc: Vec<HyperWeights>,
    mlp_hc: Vec<HyperWeights>,
    dsa: Vec<GatedMla<Dsa>>,
    indexers: Indexers,
    swa: Vec<GatedMla<Swa>>,
    dense: Vec<DenseMlp>,
    moe: Vec<LatentMoe<E>>,
    hc_head: HyperWeights,
    norm: Norm,
    head: Option<Linear>,
    kfly: Option<kfly::KflyMeldWeights>,
}

impl<E: LatentExperts> Hy4<E> {
    fn declare(m: &Model, c: &Config) -> Self {
        let mut p = Vec::new();
        let hid: DimExpr = Hidden.into();
        let layers = c.stack.layers as usize;
        let eng_n = c.engram.as_ref().map_or(0, |e| e.layers.len());
        let moe_n = c.stack.layers.saturating_sub(c.dense_layers) as usize;
        let indexers = match &c.index {
            None => Indexers::None,
            Some(IndexKind::Compressed(_)) => {
                Indexers::Compressed(each_part(&mut p, "indexers", c.dsa_count() as usize, |p| {
                    CompressedIndexer::declare(m, p)
                }))
            }
            Some(IndexKind::Standard(ix)) => {
                let shape = [Q_LATENT.into(), IDX_HEADS.into(), IDX_DIM.into()];
                let n = ix.full_layers.iter().filter(|&&f| f).count();
                Indexers::Standard(declare_parts(m, &mut p, "indexers", n, &shape))
            }
        };
        Self {
            embed: part(m, &mut p, "embed", &[Vocab.into(), hid.clone()]),
            engram: each_part(&mut p, "engram", eng_n, |p| EngramBlock::declare(m, p, c)),
            attn_hc: declare_parts(
                m,
                &mut p,
                "attn_hc",
                layers,
                &[HC * Hidden, HC_MIX.into(), HC_SCALE.into()],
            ),
            mlp_hc: declare_parts(
                m,
                &mut p,
                "mlp_hc",
                layers,
                &[HC * Hidden, HC_MIX.into(), HC_SCALE.into()],
            ),
            dsa: each_part(&mut p, "dsa", c.dsa_count() as usize, |p| {
                GatedMla::declare_with(m, p, Q_LATENT.into(), c.post_proj_norm)
            }),
            indexers,
            swa: each_part(&mut p, "swa", c.swa_count() as usize, |p| {
                GatedMla::declare_with(m, p, Q_LATENT.into(), c.post_proj_norm)
            }),
            dense: each_part(&mut p, "dense", c.dense_layers as usize, |p| {
                DenseMlp::declare_mode(m, p, c.post_fc2_norm)
            }),
            moe: each_part(&mut p, "moe", moe_n, |p| {
                LatentMoe::declare_mode(m, p, c.latent_moe)
            }),
            hc_head: part(m, &mut p, "hc_head", &[HC * Hidden, HC.into(), 1u64.into()]),
            norm: part(m, &mut p, "norm", std::slice::from_ref(&hid)),
            head: (!c.tied).then(|| part(m, &mut p, "head", &[hid, Vocab.into()])),
            kfly: c.kfly_meld.as_ref().map(|kc| {
                p.push(PathSeg::Field("kfly".into()));
                let kw = kfly::KflyMeldWeights::declare(m, &mut p, c, kc);
                p.pop();
                kw
            }),
        }
    }
}

struct StepState<'a> {
    slots: &'a Tensor,
    taps: &'a [u64],
    kv: Vec<Kept>,
    idx_raw: Vec<Kept>,
    idx_grp: Vec<Kept>,
    idx_std: Vec<Kept>,
}

struct VisInputs<'a> {
    mrope: &'a Tensor,
    embeds: &'a Tensor,
    mask: &'a Tensor,
}

fn wrap_region(
    m: &Model,
    kind: Composite,
    flags: [bool; 3],
    body: impl FnOnce() -> (Tensor, Option<Tensor>, Option<Tensor>, Option<Tensor>),
) -> (Tensor, Option<Tensor>, Option<Tensor>, Option<Tensor>) {
    let take = |o: Option<Tensor>| o.expect("region output");
    match flags {
        [false, false, false] => {
            let [a] = m.composite(kind, || [body().0]);
            (a, None, None, None)
        }
        [true, false, false] => {
            let [a, b] = m.composite(kind, || {
                let (x, y, _, _) = body();
                [x, take(y)]
            });
            (a, Some(b), None, None)
        }
        [false, true, false] => {
            let [a, c] = m.composite(kind, || {
                let (x, _, z, _) = body();
                [x, take(z)]
            });
            (a, None, Some(c), None)
        }
        [false, false, true] => {
            let [a, d] = m.composite(kind, || {
                let (x, _, _, w) = body();
                [x, take(w)]
            });
            (a, None, None, Some(d))
        }
        [true, true, false] => {
            let [a, b, c] = m.composite(kind, || {
                let (x, y, z, _) = body();
                [x, take(y), take(z)]
            });
            (a, Some(b), Some(c), None)
        }
        [true, false, true] => {
            let [a, b, d] = m.composite(kind, || {
                let (x, y, _, w) = body();
                [x, take(y), take(w)]
            });
            (a, Some(b), None, Some(d))
        }
        [false, true, true] => {
            let [a, c, d] = m.composite(kind, || {
                let (x, _, z, w) = body();
                [x, take(z), take(w)]
            });
            (a, None, Some(c), Some(d))
        }
        [true, true, true] => {
            let [a, b, c, d] = m.composite(kind, || {
                let (x, y, z, w) = body();
                [x, take(y), take(z), take(w)]
            });
            (a, Some(b), Some(c), Some(d))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run<E: LatentExperts>(
    m: &Model,
    c: &Config,
    w: &Hy4<E>,
    [tokens, positions]: [&Tensor; 2],
    ple: Option<&Tensor>,
    vis: Option<VisInputs<'_>>,
    step: Option<&StepState>,
    calib: &CalibTaps,
) -> (Tensor, Option<Tensor>) {
    let lead: Vec<DimExpr> = match step {
        Some(_) => vec![Rows.into()],
        None => rows([]),
    };
    let axis = lead.len() as u32;
    let base_emb = m.embed(tokens, &w.embed);
    let vis_mask = vis.as_ref().map(|v| v.mask.expand(axis, Hidden));
    let mrope = vis.as_ref().map(|v| v.mrope);
    let emb = match (&vis, &vis_mask) {
        (Some(v), Some(mask)) => base_emb.mul(mask).add(v.embeds),
        _ => base_emb,
    };
    let mut hyper = emb
        .reshape(cat(&lead, [1u64.into(), Hidden.into()]))
        .expand(axis, HC);
    let swa_mask = Mask::Back(c.swa_window.saturating_sub(1));
    let (mut di, mut si, mut mi, mut ii) = (0usize, 0usize, 0usize, 0usize);
    let mut tapped = Vec::new();
    let mut last_picked: Option<Tensor> = None;
    let mut kfly_hid_top1: Option<Tensor> = None;

    let body = || {
        for l in 0..c.stack.layers as usize {
            let want_kv = step.is_some_and(|st| st.taps.contains(&(c.stack.layers + 2 + l as u64)));
            let want_router = step
                .is_some_and(|st| st.taps.contains(&(2 * c.stack.layers + 2 + l as u64)))
                && (l as u64) >= c.dense_layers;
            let kfly_kv_ti = if step.is_some() && want_kv {
                c.kfly_meld.as_ref().and_then(|kc| kc.kv_tap_index(l))
            } else {
                None
            };
            let kfly_need_hid_r1 = step.is_some()
                && c.kfly_meld.as_ref().is_some_and(|kc| {
                    kc.mode.uses_hid_router() && kc.hid_router_layer() == l as u64
                })
                && (l as u64) >= c.dense_layers;
            let kfly_need_kv_r1 = kfly_kv_ti.is_some()
                && c.kfly_meld
                    .as_ref()
                    .is_some_and(|kc| kc.mode.uses_kv_router());
            let need_kfly_r1 = kfly_need_kv_r1 || kfly_need_hid_r1;
            let want_layer_tap = want_kv || want_router;
            let std_full = matches!(&c.index, Some(IndexKind::Standard(s)) if s.full_layers[l]);
            let layer_body = || {
                let mut h = hyper.clone();
                if let (Some(slot), Some(ple_t)) = (c.engram_slot(l), ple) {
                    let off = slot as u64 * c.engram.as_ref().expect("engram configured").dim();
                    h = w.engram[slot].apply(
                        c,
                        &h,
                        &ple_t.slice(axis, off, ENGRAM_DIM),
                        &lead,
                        vis_mask.as_ref(),
                    );
                }
                let [a_in, a_post] = hc_pre(&w.attn_hc[l], &h, &lead, c);
                let cache = step.map(|st| (&st.kv[l], st.slots));
                let (a_out, kv_tap, _, picked_out) =
                    wrap_region(m, Composite::Attention, [want_kv, false, std_full], || {
                        let (ao, kt, pk) = if c.swa_pattern[l] {
                            let block = &w.swa[si];
                            si += 1;
                            block.apply(
                                m,
                                c,
                                &a_in,
                                positions,
                                mrope,
                                &lead,
                                swa_mask,
                                c.rope_theta_swa,
                                cache,
                                IdxInput::None,
                                want_kv,
                                calib,
                            )
                        } else {
                            let block = &w.dsa[di];
                            let idx = match &w.indexers {
                                Indexers::None => IdxInput::None,
                                Indexers::Compressed(list) => IdxInput::Compressed(
                                    &list[di],
                                    step.map(|st| (&st.idx_raw[di], &st.idx_grp[di])),
                                ),
                                Indexers::Standard(list) if std_full => {
                                    let slot = ii;
                                    ii += 1;
                                    IdxInput::Standard(
                                        &list[slot],
                                        step.map(|st| &st.idx_std[slot]),
                                    )
                                }
                                Indexers::Standard(_) => {
                                    IdxInput::Given(last_picked.clone().expect("shared indexer"))
                                }
                            };
                            di += 1;
                            block.apply(
                                m,
                                c,
                                &a_in,
                                positions,
                                mrope,
                                &lead,
                                Mask::Causal,
                                c.rope_theta_dsa,
                                cache,
                                idx,
                                want_kv,
                                calib,
                            )
                        };
                        (ao, kt, None, pk)
                    });
                h = hc_post(&h, &a_out, &a_post, &lead, HC);
                let [m_in, m_post] = hc_pre(&w.mlp_hc[l], &h, &lead, c);
                let (m_out, router_tap, top1_u32) = if (l as u64) < c.dense_layers {
                    let d = &w.dense[l];
                    let [mo] = m.composite(Composite::Mlp, || {
                        let normed = m_in.rms_norm(&d.post_attn_norm, c.eps);
                        let raw = d.mlp.eval(&normed);
                        [match &d.post_fc2_norm {
                            Some(norm) => raw.rms_norm(norm, c.eps),
                            None => raw,
                        }]
                    });
                    (mo, None, None)
                } else {
                    let moe = &w.moe[mi];
                    mi += 1;
                    if need_kfly_r1 || want_router {
                        let [mo, r_u32] = m.composite(Composite::Moe, || {
                            let (mo, r_u32) = moe.apply_with_top_ids(m, c, &m_in, calib);
                            [mo, r_u32]
                        });
                        let rt = want_router.then(|| r_u32.cast(DType::F32).slice(1, 0u64, 1u64));
                        (mo, rt, need_kfly_r1.then_some(r_u32))
                    } else {
                        let [mo] = m.composite(Composite::Moe, || [moe.apply(m, c, &m_in, calib)]);
                        (mo, None, None)
                    }
                };
                let kv_tap = match (kv_tap, kfly_kv_ti, &w.kfly, &c.kfly_meld) {
                    (Some(kt), Some(ti), Some(kw), Some(kc)) => {
                        Some(kw.apply_kv(m, c, kc.mode, &kt, top1_u32.as_ref(), ti))
                    }
                    (kt, _, _, _) => kt,
                };
                let merged_tap = match (kv_tap, router_tap) {
                    (Some(kt), Some(rt)) => Some(kt.concat(&rt)),
                    (Some(kt), None) => Some(kt),
                    (None, Some(rt)) => Some(rt),
                    (None, None) => None,
                };
                (
                    hc_post(&h, &m_out, &m_post, &lead, HC),
                    merged_tap,
                    top1_u32,
                    picked_out,
                )
            };
            let (next, kv_tap, top1_out, picked) = wrap_region(
                m,
                Composite::Layer,
                [want_layer_tap, kfly_need_hid_r1, std_full],
                layer_body,
            );
            if let Some(pk) = picked {
                last_picked = Some(pk);
            }
            if let Some(r_u32) = top1_out {
                kfly_hid_top1 = Some(r_u32);
            }
            if let Some(kt) = kv_tap {
                tapped.push(kt);
            }
            hyper = next;
            if let Some(st) = step
                && st.taps.contains(&(l as u64 + 1))
            {
                tapped.push(hc_collapse(&w.hc_head, &hyper, &lead, c));
            }
        }
        let hidden = hc_collapse(&w.hc_head, &hyper, &lead, c).rms_norm(&w.norm, c.eps);
        if let Some(st) = step
            && st.taps.contains(&(c.stack.layers + 1))
        {
            let h_tap = match (&w.kfly, &c.kfly_meld) {
                (Some(kw), Some(kc)) => {
                    kw.apply_hid(m, c, kc.mode, &hidden, kfly_hid_top1.as_ref())
                }
                _ => hidden.clone(),
            };
            tapped.push(h_tap);
        }
        let logits = match &w.head {
            Some(head) => hidden.matmul(head),
            None => hidden.unembed(&w.embed),
        };
        (logits, tapped.into_iter().reduce(|a, b| a.concat(&b)))
    };
    let has_taps = step.is_some_and(|st| !st.taps.is_empty());
    if has_taps {
        let [logits, taps] = m.composite(Composite::Model, || {
            let (l, t) = body();
            [l, t.expect("requested taps")]
        });
        (logits, Some(taps))
    } else {
        let [logits] = m.composite(Composite::Model, || [body().0]);
        (logits, None)
    }
}

/// Whole-sequence forward graph.
pub fn program<E: LatentExperts>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w = Hy4::<E>::declare(&m, c);
    let mut ports = vec![
        port(Role::Tokens, [Seqs, Context], DType::U32),
        port(Role::Positions, [Seqs, Context], DType::U32),
    ];
    if c.engram.is_some() {
        let s = vec![Seqs.into(), Context.into(), ENGRAM_LAYERS * ENGRAM_DIM];
        ports.push(port(Role::Ple, s, DType::F32));
    }
    if c.multimodal {
        push_visual(&mut ports, &rows([]), true);
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let mut at = 2usize;
    let ple = c.engram.is_some().then(|| {
        let t = &ins[at];
        at += 1;
        t
    });
    let vis = c.multimodal.then(|| VisInputs {
        mrope: &ins[at],
        embeds: &ins[at + 1],
        mask: &ins[at + 2],
    });
    let calib = CalibTaps::default();
    let (logits, _) = run(&m, c, &w, [&ins[0], &ins[1]], ple, vis, None, &calib);
    calib.finish(&m, &logits)
}

/// Ragged step graph with kept MLA latent caches.
pub fn stepper<E: LatentExperts>(c: &Config) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim {
        name: Rows,
        size: Size::Bounded(c.stack.max_context),
    });
    let m = Model::new(dims);
    let w = Hy4::<E>::declare(&m, c);
    let masked = c.stack.steps == Steps::Masked;
    let ple = c.engram.as_ref().map(|_| {
        port(
            Role::Ple,
            vec![Rows.into(), ENGRAM_LAYERS * ENGRAM_DIM],
            DType::F32,
        )
    });
    let ([tokens, positions, slots], ple_in, vis_raw, allowed) =
        step_ports_vis(&m, masked, ple, c.multimodal, true);
    let vis = vis_raw.as_ref().map(|(mr, embeds, mask)| VisInputs {
        mrope: mr.as_ref().expect("mrope"),
        embeds,
        mask,
    });
    let (tokens, positions, slots) = (&tokens, &positions, &slots);
    let (ple_in, allowed) = (ple_in.as_ref(), allowed.as_ref());
    let kv_ty = TensorType::new(rows([DimExpr::Const(1), LATENT + ROPE]), DType::F32);
    let kv = (0..c.stack.layers).map(|_| m.kept(kv_ty.clone())).collect();
    let (idx_raw, idx_grp, idx_std) = match &c.index {
        Some(IndexKind::Compressed(_)) => {
            let dsa_n = c.dsa_count() as usize;
            let raw_ty = TensorType::new([Seqs, IDX_RATIO, IDX_RAW_DIM], DType::F32);
            let grp_ty = TensorType::new([Seqs, Context, IDX_GRP_DIM], DType::F32);
            (
                (0..dsa_n).map(|_| m.kept(raw_ty.clone())).collect(),
                (0..dsa_n).map(|_| m.kept(grp_ty.clone())).collect(),
                Vec::new(),
            )
        }
        Some(IndexKind::Standard(ix)) => {
            let n = ix.full_layers.iter().filter(|&&f| f).count();
            let std_ty = TensorType::new(rows([IDX_DIM.into()]), DType::F32);
            (
                Vec::new(),
                Vec::new(),
                (0..n).map(|_| m.kept(std_ty.clone())).collect(),
            )
        }
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    let state = StepState {
        slots,
        taps: &c.stack.taps,
        kv,
        idx_raw,
        idx_grp,
        idx_std,
    };
    let (logits, taps) = run(
        &m,
        c,
        &w,
        [tokens, positions],
        ple_in,
        vis,
        Some(&state),
        &CalibTaps::default(),
    );
    pick(&m, &logits, allowed, taps.as_ref())
}

tessera_models_core::traced!("hy4", Config::hy4_small, Config::hy4_flash, [PlainLatent]);
