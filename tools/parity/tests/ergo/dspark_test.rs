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

/// Feeds for one slot: context rows plus causal block.
fn dspark_feeds(cfg: &dflash::Config, tap_w: usize, ctx: usize, noise: &mut Noise) -> Vec<Tensor> {
    let block = cfg.block_size as usize;
    let mut tokens = vec![17u32];
    tokens.extend(std::iter::repeat_n(cfg.mask_token, block - 1));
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

/// TP=`ranks` sharded DSpark drafter matches unsharded and host-embed graphs.
fn dspark_tp_parity(label: &str, cfg: &dflash::Config, ranks: usize, seed: u64) {
    let g = dflash::stepper::<Norm>(cfg);
    let gh = dflash::stepper_host_embed::<Norm>(cfg);
    let shard = |gr: &tessera_graph::Graph| {
        tessera_models::dflash_shard::shard(gr, &Parts::even(ranks), &|_, _, _, _| true)
            .unwrap()
            .graph
            .wired(DType::F32)
    };
    let (sharded, sharded_h) = (shard(&g), shard(&gh));
    let tap_w = g
        .dims
        .iter()
        .find(|d| d.name == Embedding)
        .unwrap()
        .size
        .max() as usize;
    let mut noise = Noise(seed);
    let w = weights(&g, &mut noise);
    let mut feeds = dspark_feeds(cfg, tap_w, 8, &mut noise);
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
    // Host Role::Ple matches GPU embed on all ranks.
    let (h, emb) = (cfg.stack.hidden as usize, w[0].floats().unwrap());
    let toks = feeds[0].indices().unwrap();
    let ple: Vec<f32> = toks
        .iter()
        .flat_map(|&t| &emb[t * h..(t + 1) * h])
        .copied()
        .collect();
    feeds.push(Tensor::f32(vec![toks.len(), h], ple));
    let want_h = run(&gh, &w[1..], 0, &feeds).unwrap();
    let got_h = run_ranks(&sharded_h, &w[1..], 0, &feeds, ranks).unwrap();
    assert!(
        want_h
            .iter()
            .zip(&want)
            .all(|(a, b)| a.bytes() == b.bytes())
    );
    assert!(got_h.iter().zip(&got).all(|(a, b)| a.bytes() == b.bytes()));
}

fn spec(vocab: u64, hidden: u64) -> dflash::TargetSpec {
    dflash::TargetSpec {
        vocab,
        hidden,
        layers: 2,
        tied: false,
    }
}

#[test]
fn dspark_tp4_parity_toy() {
    dspark_tp_parity(
        "toy",
        &dspark_cfg(&spec(4096, 64), (8, 4, 8, 128), 16),
        4,
        101,
    );
}

#[test]
fn dspark_tp4_ergo_heads() {
    dspark_tp_parity(
        "ergo",
        &dspark_cfg(&spec(262_144, 128), (64, 8, 16, 256), 256),
        4,
        103,
    );
}

#[test]
fn dspark_tp6_kimi() {
    let mut c = dspark_cfg(&spec(192, 96), (12, 6, 8, 192), 24);
    (c.block_size, c.mask_token, c.sliding_window) = (7, 191, Some(4));
    dspark_tp_parity("kimi", &c, 6, 109);
    let g = dflash::markov::branch_graph(16, 4, 8, 2, true, 1.0, None);
    let cs: Vec<u32> = (0..8).collect();
    let s = dflash::markov::score_branch(&cs, &[1.0; 8], &[0.1; 32], &[0.1; 4], 16, 1.0, None);
    assert!(g.nodes.len() > 2 && dflash::markov::top_children(&cs, &s, 16, 2).len() == 2);
}
