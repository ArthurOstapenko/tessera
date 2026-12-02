//! TP=2 sharding regressions for Qwen 3.8 and rotated DFlash.

use tessera_graph::{
    Act, MoeShard, NodeId, Op, Parts, PathSeg, Placement, Sharded, Stage, shard_mode,
};
use tessera_models::Stack;
use tessera_models::dflash;
use tessera_models::qwen4_exp::{self, Index, Ple, RotatedMoe};
use tessera_models::qwen35::{Mixing, Recurrent};
use tessera_trace::Norm;

/// Asserts no whole placements and the expected live `AllReduce` count.
fn assert_clean_shard(sh: &Sharded, want_ar: usize, label: &str) {
    assert!(
        sh.whole.is_empty(),
        "{label}: {:?}",
        &sh.whole[..sh.whole.len().min(5)]
    );
    let g = &sh.graph;
    let mut live = vec![false; g.nodes.len()];
    let mut stack: Vec<NodeId> = g.entries[0].outputs.iter().map(|o| o.node).collect();
    while let Some(id) = stack.pop() {
        if !std::mem::replace(&mut live[id.0 as usize], true) {
            stack.extend(g.node(id).args.iter().copied());
        }
    }
    let ar = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(i, n)| live[*i] && matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::AllReduce)))
        .count();
    assert_eq!(ar, want_ar, "{label}");
}

fn qwen38_cfg() -> qwen4_exp::Config {
    let layers = (0..48)
        .map(|l| match (l + 1) % 4 {
            0 => Mixing::Full,
            _ => Mixing::Linear,
        })
        .collect();
    qwen4_exp::Config {
        stack: Stack::sized([248_320, 2560, 48, 16, 256, 512], 1, 2048),
        kv_heads: 2,
        rotary: 64,
        rope_theta: 1e7,
        eps: 1e-6,
        hc_count: 4,
        hc_rank: 320,
        experts: 512,
        top_k: 10,
        shared_ffn: 512,
        linear: Recurrent {
            key_heads: 16,
            value_heads: 32,
            key_dim: 128,
            value_dim: 128,
            window: 4,
        },
        gate_act: Act::Sigmoid,
        layers,
        qsa: Some(Index {
            heads: 4,
            head_dim: 128,
            budget: 2048,
            compress: 4,
        }),
        ple: Some(Ple {
            layer: 1,
            dim: 256,
            window: 4,
            dilation: 3,
            heads: 16,
        }),
        eos_token: 151_645,
        tied: false,
    }
}

#[test]
fn qwen38_tp2_shard_clean() {
    let g = qwen4_exp::stepper::<RotatedMoe>(&qwen38_cfg());
    for (mode, want_split) in [(MoeShard::Ep, 769usize), (MoeShard::Tp, 913)] {
        let sh = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, mode).unwrap();
        assert_clean_shard(&sh, 96, &format!("{mode:?}"));
        let split_w = sh
            .graph
            .weights
            .iter()
            .filter(|w| w.ty.placement != Placement::Replicated)
            .count();
        assert_eq!(split_w, want_split, "{mode:?}");
    }

    let dg = qwen4_exp::stepper::<qwen4_exp::DenseMlp>(&qwen4_exp::Config::qwen4_27b(1, 2048));
    let dsh = shard_mode(&dg, &Parts::even(2), &|_, _, _, _| true, MoeShard::Ep).unwrap();
    assert!(
        dsh.whole.is_empty(),
        "27b: {:?}",
        &dsh.whole[..dsh.whole.len().min(5)]
    );
    let embed = dsh
        .graph
        .weights
        .iter()
        .find(|w| PathSeg::dotted(&w.path) == "embed")
        .unwrap();
    assert_eq!(embed.ty.placement, Placement::Replicated);
}

#[test]
fn dflash_rotated_tp2_clean() {
    let target = dflash::TargetSpec {
        vocab: 248_320,
        hidden: 2560,
        layers: 48,
        tied: false,
    };
    let mut cfg = dflash::Config::toy(&target, 16, 0, 1, 2048);
    cfg.stack.layers = 5;
    cfg.stack.hidden = 2560;
    cfg.stack.heads = 16;
    cfg.kv_heads = 2;
    cfg.stack.head_dim = 128;
    cfg.stack.ffn = 512;
    cfg.target_layers = vec![1, 12, 24, 36, 47];
    let g = dflash::stepper_rotated::<Norm>(&cfg);
    let sh = dflash::shard(&g, &Parts::even(2), &|_, _, _, _| true).unwrap();
    assert_clean_shard(&sh, 10, "dflash");
    for suffix in [
        "q.w", "q.svh", "k.w", "k.svh", "v.w", "v.svh", "o.w", "o.suh",
    ] {
        let count = sh
            .graph
            .weights
            .iter()
            .filter(|w| {
                PathSeg::dotted(&w.path).ends_with(suffix)
                    && w.ty.placement != Placement::Replicated
            })
            .count();
        assert_eq!(count, 5, "{suffix}");
    }
}
