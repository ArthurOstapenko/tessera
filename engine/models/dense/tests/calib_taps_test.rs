//! Checks per-layer calibration Gram taps against the CPU interpreter.

use tessera_graph::{CalibTap, Composite, Graph, Op, Role, cut, cut_region};
use tessera_interp::{Tensor, run};
use tessera_models_core::shared::Stack;
use tessera_models_dense::{qwen4_exp, qwen35};
use tessera_models_moe::mla;
use tessera_testkit::{Noise, weights};

fn cut_weights(full: &Graph, sub: &Graph, all: &[Tensor]) -> Vec<Tensor> {
    sub.weights
        .iter()
        .map(|w| {
            all[full
                .weights
                .iter()
                .position(|fw| fw.path == w.path)
                .unwrap()]
            .clone()
        })
        .collect()
}

fn toy_tokens(seqs: usize, ctx: usize, vocab: u64) -> (Tensor, Tensor) {
    let ids = (0..seqs * ctx)
        .map(|i| ((i * 7 + 3) as u64 % vocab) as u32)
        .collect();
    let pos = (0..seqs).flat_map(|_| 0..ctx as u32).collect();
    (
        Tensor::u32(vec![seqs, ctx], ids),
        Tensor::u32(vec![seqs, ctx], pos),
    )
}

fn tap_roles(lg: &Graph) -> Vec<CalibTap> {
    lg.entries[0].outputs[1..]
        .iter()
        .map(|o| match o.role {
            Role::Calib(t) => t,
            other => panic!("unexpected role {other:?}"),
        })
        .collect()
}

#[test]
fn mla_calib_taps() {
    let mut cfg = mla::Config::deepseek_small();
    (cfg.stack.layers, cfg.dense_layers) = (2, 1);
    let g = mla::calib_program::<mla::Moe>(&cfg);
    let w = weights(&g, &mut Noise(7));
    let (tok, pos) = toy_tokens(2, 4, cfg.stack.vocab);
    let full_outs = run(&g, &w, 0, &[tok.clone(), pos.clone()]).unwrap();
    let embed_id = g
        .nodes
        .iter()
        .enumerate()
        .find_map(|(i, n)| matches!(n.op, Op::Select(_)).then_some(tessera_graph::NodeId(i as u32)))
        .unwrap();
    let mut hidden = run(&cut(&g, &[embed_id]), &[], 0, &[w[0].clone(), tok]).unwrap()[0].clone();
    let layers: Vec<_> = g
        .regions
        .iter()
        .filter(|r| r.kind == Composite::Layer)
        .collect();
    assert_eq!(layers.len(), 2);
    let want_roles: [&[CalibTap]; 2] = [
        &[
            CalibTap::AttnIn,
            CalibTap::QResid,
            CalibTap::KvLatent,
            CalibTap::OIn,
            CalibTap::MlpIn,
            CalibTap::DenseDownIn,
        ],
        &[
            CalibTap::AttnIn,
            CalibTap::QResid,
            CalibTap::KvLatent,
            CalibTap::OIn,
            CalibTap::MlpIn,
            CalibTap::RouterIds,
            CalibTap::RouterGates,
            CalibTap::RoutedInner,
            CalibTap::SharedDownIn,
        ],
    ];
    let mut cursor = 1usize;
    for (l, region) in layers.iter().enumerate() {
        let lg = cut_region(&g, region);
        let feeds: Vec<_> = lg.entries[0]
            .inputs
            .iter()
            .map(|p| {
                if p.role == Role::Positions {
                    pos.clone()
                } else {
                    hidden.clone()
                }
            })
            .collect();
        let l_outs = run(&lg, &cut_weights(&g, &lg, &w), 0, &feeds).unwrap();
        hidden = l_outs[0].clone();
        assert_eq!(tap_roles(&lg), want_roles[l]);
        for (k, out) in l_outs[1..].iter().enumerate() {
            assert_eq!(
                g.entries[0].outputs[cursor + k].role,
                lg.entries[0].outputs[1 + k].role
            );
            assert_eq!(out.bytes(), full_outs[cursor + k].bytes());
        }
        cursor += want_roles[l].len();
    }
    assert_eq!(cursor, full_outs.len());
}

#[test]
fn qwen4_calib_taps() {
    let cfg = qwen4_exp::Config {
        stack: Stack::sized([64, 32, 2, 2, 16, 16], 2, 8),
        kv_heads: 2,
        rotary: 8,
        rope_theta: 1e4,
        eps: 1e-6,
        hc_count: 2,
        hc_rank: 4,
        experts: 4,
        top_k: 2,
        norm_topk_prob: true,
        shared_ffn: 16,
        linear: qwen35::Recurrent {
            key_heads: 2,
            value_heads: 2,
            key_dim: 8,
            value_dim: 8,
            window: 4,
        },
        layers: vec![qwen35::Mixing::Linear, qwen35::Mixing::Full],
        gate_act: tessera_graph::Act::Sigmoid,
        qsa: None,
        ple: None,
        eos_token: 0,
        tied: false,
        mrope_section: [2, 1, 1],
        mrope_interleaved: true,
        multimodal: false,
        kfly_meld: None,
    };
    let g = qwen4_exp::calib_program::<qwen4_exp::Moe>(&cfg);
    let w = weights(&g, &mut Noise(11));
    let (tok, pos) = toy_tokens(1, 4, cfg.stack.vocab);
    let full_outs = run(&g, &w, 0, &[tok, pos]).unwrap();
    let layers: Vec<_> = g
        .regions
        .iter()
        .filter(|r| r.kind == Composite::Layer)
        .collect();
    assert_eq!(layers.len(), cfg.layers.len());
    let want = [
        CalibTap::MlpIn,
        CalibTap::RouterIds,
        CalibTap::RouterGates,
        CalibTap::RoutedInner,
        CalibTap::SharedDownIn,
    ];
    let mut cursor = 1usize;
    for region in layers {
        let lg = cut_region(&g, region);
        assert_eq!(tap_roles(&lg), want);
        for k in 0..want.len() {
            assert_eq!(g.entries[0].outputs[cursor + k].role, Role::Calib(want[k]));
            assert!(!full_outs[cursor + k].bytes().is_empty());
        }
        cursor += want.len();
    }
    assert_eq!(cursor, full_outs.len());
}
