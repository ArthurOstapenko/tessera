//! TP=4 sharding parity regressions for causal Markov DSpark drafters.

use tessera_graph::DimName::Embedding;
use tessera_graph::{DType, Parts};
use tessera_interp::{Tensor, run, run_ranks};
use tessera_models::dflash;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// DSpark drafter config: causal sliding block, Markov + confidence heads.
fn dspark_cfg(
    target: &dflash::TargetSpec,
    (heads, kv_heads, head_dim, ffn): (u64, u64, u64, u64),
    rank: u64,
) -> dflash::Config {
    let mut cfg = dflash::Config::toy(target, 8, 4, 1, 64);
    cfg.target_layers = vec![0, 1];
    cfg.stack.heads = heads;
    cfg.kv_heads = kv_heads;
    cfg.stack.head_dim = head_dim;
    cfg.stack.ffn = ffn;
    cfg.sliding_window = Some(32);
    cfg.causal = true;
    cfg.sample_from_anchor = true;
    cfg.markov = Some(dflash::MarkovConfig {
        rank,
        confidence: Some(true),
    });
    cfg
}

/// Feeds for one slot: context rows plus causal 8-token block.
fn dspark_feeds(tap_w: usize, ctx: usize, noise: &mut Noise) -> Vec<Tensor> {
    let block = 8usize;
    let mut tokens = vec![17u32];
    tokens.extend(std::iter::repeat_n(4u32, block - 1));
    let block_pos: Vec<u32> = (ctx..ctx + block).map(|p| p as u32).collect();
    let taps: Vec<f32> = (0..ctx * tap_w).map(|_| noise.draw()).collect();
    let kv_pos: Vec<u32> = (0..ctx + block).map(|p| p as u32).collect();
    vec![
        Tensor::u32(vec![block], tokens),
        Tensor::u32(vec![block], block_pos.clone()),
        Tensor::u32(vec![block], vec![0; block]),
        Tensor::u32(vec![block], block_pos),
        Tensor::f32(vec![ctx, tap_w], taps),
        Tensor::u32(vec![ctx + block], kv_pos),
        Tensor::u32(vec![ctx + block], vec![0; ctx + block]),
    ]
}

/// TP=`ranks` sharded DSpark drafter matches the unsharded graph.
fn dspark_tp_parity(label: &str, cfg: &dflash::Config, ranks: usize, seed: u64) {
    let g = dflash::stepper::<Norm>(cfg);
    let sh =
        tessera_models::dflash_shard::shard(&g, &Parts::even(ranks), &|_, _, _, _| true).unwrap();
    let sharded = sh.graph.wired(DType::F32);
    let tap_w = g
        .dims
        .iter()
        .find(|d| d.name == Embedding)
        .unwrap()
        .size
        .max() as usize;
    let mut noise = Noise(seed);
    let w = weights(&g, &mut noise);
    let feeds = dspark_feeds(tap_w, 8, &mut noise);
    let want = run(&g, &w, 0, &feeds).unwrap();
    let got = run_ranks(&sharded, &w, 0, &feeds, ranks).unwrap();
    let ids = |t: &Tensor| t.indices().unwrap().to_vec();
    let close = |what: &str, a: &Tensor, b: &Tensor| {
        let (a, b) = (a.floats().unwrap(), b.floats().unwrap());
        assert_eq!(a.len(), b.len(), "{label}: {what} len");
        let mut worst = 0.0f32;
        for (&x, &y) in a.iter().zip(b) {
            assert!(
                x.is_finite() && y.is_finite(),
                "{label}: {what} non-finite ({x}, {y})"
            );
            worst = worst.max((x - y).abs() / y.abs().max(1.0));
        }
        assert!(worst < 1e-3, "{label}: {what} max rel err {worst}");
    };
    close("confidence", &got[1], &want[1]);
    close("corrected logits", &got[2], &want[2]);
    assert_eq!(ids(&got[0]), ids(&want[0]), "{label}: draft ids");
}

#[test]
fn dspark_tp4_parity_toy() {
    let target = dflash::TargetSpec {
        vocab: 4096,
        hidden: 64,
        layers: 2,
        tied: false,
    };
    let cfg = dspark_cfg(&target, (8, 4, 8, 128), 16);
    dspark_tp_parity("toy", &cfg, 4, 101);
}

#[test]
fn dspark_tp4_ergo_heads() {
    let target = dflash::TargetSpec {
        vocab: 262_144,
        hidden: 128,
        layers: 2,
        tied: false,
    };
    let cfg = dspark_cfg(&target, (64, 8, 16, 256), 256);
    dspark_tp_parity("ergo", &cfg, 4, 103);
}
