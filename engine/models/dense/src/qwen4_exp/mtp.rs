//! Native Qwen4 headless MTP drafter step graphs.

use super::config::{HC, INDEX_BLOCK_DIM, INDEX_DIM};
use super::{Config, FinalMixer, FullAttn, HyperConn, Pass, Routed};
use crate::qwen35::{Full, norm};
use tessera_models_core::shared::{CalibTaps, base_step_ports, hc_post, part, port, rows};
use tessera_trace::DimName::*;
use tessera_trace::{
    Composite, DType, Dim, DimExpr, Embed, EntryKind, Graph, Linear, Model, PathSeg, Role,
    TensorType, Vector, Weights,
};

#[derive(Weights)]
struct MtpEmbed {
    #[shape(Vocab, Hidden)]
    embed: Embed,
}

struct MtpBody<R: Routed> {
    enorm: Vector,
    hnorm: Vector,
    fc_embedding: Linear,
    fc_hidden: Linear,
    attn_hc: HyperConn,
    attn: FullAttn,
    mlp_hc: HyperConn,
    ffn: R,
    final_hc: FinalMixer,
}

impl<R: Routed> MtpBody<R> {
    fn declare(m: &Model, c: &Config) -> Self {
        let mut root = Vec::new();
        let enorm = part(m, &mut root, "enorm", &[Hidden.into()]);
        let hnorm = part(m, &mut root, "hnorm", &[HC * Hidden]);
        let sq = [Hidden.into(), Hidden.into()];
        let fc_embedding = part(m, &mut root, "fc_embedding", &sq);
        let fc_hidden = part(m, &mut root, "fc_hidden", &sq);
        let attn_hc = part(m, &mut root, "attn_hc", &[]);
        root.push(PathSeg::Field("attn".into()));
        let full = Full::declare(m, &mut root, &[]);
        let indexer = c.qsa.map(|_| part(m, &mut root, "indexer", &[]));
        root.pop();
        let attn = FullAttn { full, indexer };
        let mlp_hc = part(m, &mut root, "mlp_hc", &[]);
        let ffn = part(m, &mut root, R::FIELD, &[]);
        let final_hc = part(m, &mut root, "final_hc", &[]);
        Self {
            enorm,
            hnorm,
            fc_embedding,
            fc_hidden,
            attn_hc,
            attn,
            mlp_hc,
            ffn,
            final_hc,
        }
    }
}

/// Native Qwen4 headless MTP drafter step graph.
pub fn mtp_stepper<R: Routed>(c: &Config) -> Graph {
    mtp_stepper_of::<R>(c, false)
}

/// Native Qwen4 headless MTP drafter with host `Role::Ple`.
pub fn mtp_stepper_host_embed<R: Routed>(c: &Config) -> Graph {
    mtp_stepper_of::<R>(c, true)
}

fn mtp_stepper_of<R: Routed>(c: &Config, host_embed: bool) -> Graph {
    assert_eq!(c.stack.layers, 1, "qwen4 mtp graph expects one layer");
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.stack.max_context));
    let m = Model::new(dims);
    let embed_w = (!host_embed).then(|| tessera_trace::declare::<MtpEmbed>(&m).embed);
    let w = MtpBody::<R>::declare(&m, c);
    let mut ports = base_step_ports();
    ports.push(port(Role::Taps, vec![Rows.into(), HC * Hidden], DType::F32));
    ports.push(port(Role::Taps, vec![Rows.into(), 1u64.into()], DType::F32));
    if host_embed {
        ports.push(port(Role::Ple, [Rows, Hidden], DType::F32));
    }
    let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
    let mut next = || ins.next().expect("mtp step port");
    let ([tokens, positions, slots, hidden, scale], ple_in) =
        ([next(), next(), next(), next(), next()], ins.next());
    let kept = |shape: Vec<DimExpr>| m.kept(TensorType::new(shape, DType::F32));
    let kv_shape = rows([KvHeads.into(), HeadDim.into()]);
    let (k_kept, v_kept) = (kept(kv_shape.clone()), kept(kv_shape));
    let idx_kept = c.qsa.map(|_| kept(rows([INDEX_DIM.into()])));
    let blk_kept = c
        .qsa
        .filter(|q| q.head_dim.is_multiple_of(q.compress))
        .map(|_| kept(rows([INDEX_BLOCK_DIM.into()])));
    let lead = [Rows.into()];
    let pass = Pass {
        m: &m,
        c,
        pos: &positions,
        mrope: None,
        lead: &lead,
    };
    let [sample_hidden, multi_hidden] = m.composite(Composite::Model, || {
        let emb_raw = ple_in.unwrap_or_else(|| m.embed(&tokens, embed_w.as_ref().expect("embed")));
        let e_n = norm(&emb_raw, &w.enorm, c.eps).mul(&scale.expand(1, Hidden));
        let h_n = norm(&hidden, &w.hnorm, c.eps);
        let e_proj = e_n
            .matmul(&w.fc_embedding)
            .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
            .expand(1, HC);
        let h_proj = h_n
            .reshape(vec![Rows.into(), HC.into(), Hidden.into()])
            .matmul(&w.fc_hidden);
        let hyper = h_proj.add(&e_proj);
        let [out] = m.composite(Composite::Layer, || {
            let [mixed, inj] = w.attn_hc.pre(&hyper, &lead, c.hc_count, c.eps);
            let [attn_out] = m.composite(Composite::Attention, || {
                let step = (
                    &k_kept,
                    &v_kept,
                    idx_kept.as_ref(),
                    blk_kept.as_ref(),
                    &slots,
                );
                [pass.full(&w.attn, &mixed, Some(step))]
            });
            let mid = hc_post(&hyper, &attn_out, &inj, &lead, HC);
            let [mlp_in, mlp_inj] = w.mlp_hc.pre(&mid, &lead, c.hc_count, c.eps);
            let calib = CalibTaps::default();
            let [mlp_out] = m.composite(R::KIND, || [w.ffn.apply_calib(&m, c, &mlp_in, &calib)]);
            [hc_post(&mid, &mlp_out, &mlp_inj, &lead, HC)]
        });
        let sample = w.final_hc.apply(&out, &lead, c.hc_count, c.eps);
        let multi = out.reshape(vec![Rows.into(), HC * Hidden]);
        [sample, multi]
    });
    m.finish([(Role::Taps, &sample_hidden), (Role::Taps, &multi_hidden)])
}
