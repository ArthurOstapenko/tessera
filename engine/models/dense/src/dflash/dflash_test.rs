use super::{
    BridgeConfig, Config, ConvConfig, MarkovConfig, SelectorConfig, TargetSpec, TieredHeadConfig,
    stepper, stepper_host_embed, stepper_rotated, stepper_rotated_host_embed,
};
use tessera_graph::Role;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_trace::Norm;

/// An untied two-layer drafter target.
fn target(vocab: u64, hidden: u64) -> TargetSpec {
    TargetSpec {
        vocab,
        hidden,
        layers: 2,
        tied: false,
    }
}

#[test]
fn host_embed_parity() {
    let spec = target(32, 16);
    let mut dspark = Config::toy(&spec, 7, 31, 1, 32);
    (dspark.causal, dspark.sample_from_anchor) = (true, true);
    dspark.markov = Some(MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let mut df2 = Config::toy(&spec, 4, 31, 1, 32);
    df2.embed_norm = true;
    df2.conv = Some(ConvConfig {
        taps: 2,
        group_size: 4,
    });
    df2.selector = Some(SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    let plain = Config::toy(&spec, 4, 31, 1, 32);
    let mut bridged = Config::toy(&spec, 4, 31, 1, 32);
    bridged.bridge = Some(BridgeConfig {
        code_size: 4,
        rank: 8,
        top_k: 4,
        eps: 1e-5,
    });
    let mut tiered = Config::toy(&spec, 4, 31, 1, 32);
    tiered.tiered_head = Some(TieredHeadConfig {
        hi_dim: 8,
        lo_dim: 8,
    });
    let mut rot = Config::toy(&target(32, 128), 4, 31, 1, 32);
    (rot.stack.heads, rot.kv_heads) = (4, 4);
    (rot.stack.head_dim, rot.stack.ffn) = (32, 256);
    let normed = |c| (c, stepper::<Norm>(c), stepper_host_embed::<Norm>(c));
    let bare = (stepper::<()>(&plain), stepper_host_embed::<()>(&plain));
    let rotated = stepper_rotated_host_embed::<Norm>(&rot);
    for (c, gd, gh) in [
        normed(&dspark),
        (&plain, bare.0, bare.1),
        normed(&df2),
        normed(&bridged),
        normed(&tiered),
        (&rot, stepper_rotated::<Norm>(&rot), rotated),
    ] {
        assert!(tessera_graph::verify(&gh).is_ok());
        assert_eq!(gh.weights.len() + 1, gd.weights.len());
        assert_eq!(gh.entries[0].inputs.last().unwrap().role, Role::Ple);
        let ws = tessera_testkit::weights(&gd, &mut tessera_testkit::Noise(5));
        let mut st = [Store::default(), Store::default()];
        let (emb, n) = (ws[0].floats().unwrap(), |v: u64| v as usize);
        let (b, h, tw) = (n(c.block_size), n(c.stack.hidden), n(c.tap_width()));
        let mut toks = vec![5u32];
        toks.extend(std::iter::repeat_n(c.mask_token, b - 1));
        let ple_v: Vec<f32> = toks
            .iter()
            .flat_map(|&t| &emb[t as usize * h..(t as usize + 1) * h])
            .copied()
            .collect();
        let bp: Vec<u32> = (4..4 + b).map(|x| x as u32).collect();
        let kp: Vec<u32> = (0..4 + b).map(|x| x as u32).collect();
        let taps = (0..4 * tw).map(|i| (i as f32 * 0.03).sin()).collect();
        let mut feeds = vec![
            Tensor::u32(vec![b], toks),
            Tensor::u32(vec![b], bp.clone()),
            Tensor::u32(vec![b], vec![0; b]),
            Tensor::u32(vec![b], bp),
            Tensor::f32(vec![4, tw], taps),
            Tensor::u32(vec![4 + b], kp),
            Tensor::u32(vec![4 + b], vec![0; 4 + b]),
        ];
        let od = run_kept(&gd, &ws, &mut st[0], 0, &feeds).unwrap();
        feeds.push(Tensor::f32(vec![b, h], ple_v));
        let oh = run_kept(&gh, &ws[1..], &mut st[1], 0, &feeds).unwrap();
        assert_eq!(oh.len(), od.len());
        assert!(oh.iter().zip(&od).all(|(a, b)| a.bytes() == b.bytes()));
    }
}

#[test]
fn d2t_stepper_runs() {
    let mut cfg = Config::toy(&target(64, 128), 4, 63, 1, 32);
    cfg.stack.head_dim = 32;
    cfg.kv_heads = 4;
    cfg.stack.ffn = 128;
    cfg.tied = false;
    cfg.draft_vocab = Some(16);
    let gd = stepper::<Norm>(&cfg);
    let gh = stepper_host_embed::<Norm>(&cfg);
    let gr = stepper_rotated::<Norm>(&cfg);
    for g in [&gd, &gh, &gr] {
        assert!(tessera_graph::verify(g).is_ok());
        assert!(
            g.dims.iter().any(
                |d| d.name == tessera_graph::DimName::named("DraftVocab") && d.size.max() == 16
            )
        );
    }
    let ws = tessera_testkit::weights(&gd, &mut tessera_testkit::Noise(7));
    let mut st = Store::default();
    let bp: Vec<u32> = (4..8).collect();
    let kp: Vec<u32> = (0..8).collect();
    let taps = (0..4 * cfg.tap_width() as usize)
        .map(|i| (i as f32 * 0.02).sin())
        .collect();
    let feeds = vec![
        Tensor::u32(vec![4], vec![5, 63, 63, 63]),
        Tensor::u32(vec![4], bp.clone()),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], bp),
        Tensor::f32(vec![4, cfg.tap_width() as usize], taps),
        Tensor::u32(vec![8], kp),
        Tensor::u32(vec![8], vec![0; 8]),
    ];
    let out = run_kept(&gd, &ws, &mut st, 0, &feeds).unwrap();
    let ids = out[0].indices().unwrap();
    assert_eq!(ids.len(), 3);
    assert!(ids.iter().all(|&id| id < 16));
    cfg.selector = Some(SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    let (gs, gsh) = (stepper::<Norm>(&cfg), stepper_host_embed::<Norm>(&cfg));
    assert!(tessera_graph::verify(&gs).is_ok() && tessera_graph::verify(&gsh).is_ok());
    let parts = tessera_graph::Parts::even(2);
    let sharded = tessera_models_core::shared::dflash_shard::shard(&gs, &parts, &|_, _, _, _| true);
    assert!(sharded.is_ok());
    let w_s = tessera_testkit::weights(&gs, &mut tessera_testkit::Noise(9));
    let mut s_f = feeds.clone();
    s_f.push(Tensor::u32(vec![1], vec![16]));
    let os = run_kept(&gs, &w_s, &mut Store::default(), 0, &s_f).unwrap();
    let cands = os[0].indices().unwrap();
    assert_eq!(cands.len(), 12);
    assert!(cands.iter().all(|&id| id < 16));
}

#[test]
fn mixed_swa_runs() {
    let spec = target(32, 16);
    let taps: Vec<f32> = (0..128).map(|i| (i as f32 * 0.03).sin()).collect();
    let feeds = |att: Tensor| {
        vec![
            Tensor::u32(vec![4], vec![5, 31, 31, 31]),
            Tensor::u32(vec![4], (4..8).collect()),
            Tensor::u32(vec![4], vec![0; 4]),
            att,
            Tensor::f32(vec![4, 32], taps.clone()),
            Tensor::u32(vec![8], (0..8).collect()),
            Tensor::u32(vec![8], vec![0; 8]),
        ]
    };
    for causal in [false, true] {
        let mut cfg = Config::toy(&spec, 4, 31, 1, 32);
        (cfg.stack.layers, cfg.sliding_window, cfg.causal) = (2, Some(4), causal);
        (cfg.layer_sliding, cfg.no_rope_layers) = (vec![true, false], vec![1]);
        let g = stepper::<Norm>(&cfg);
        assert!(tessera_graph::verify(&g).is_ok());
        let ropes = g.nodes.iter().filter(|n| matches!(&n.op, tessera_graph::Op::Row(r) if r.0.iter().any(|s| matches!(s, tessera_graph::Stage::Rope { .. })))).count();
        assert_eq!(ropes, 5);
        let ws = tessera_testkit::weights(&g, &mut tessera_testkit::Noise(11));
        let att = if causal {
            Tensor::u32(vec![4], (4..8).collect())
        } else {
            Tensor::u32(vec![4, 3], [0u32, 0xFF, 0].repeat(4))
        };
        let out = run_kept(&g, &ws, &mut Store::default(), 0, &feeds(att)).unwrap();
        assert_eq!(out[0].bytes().len(), 12);
    }
    let run_theta = |no_rope: bool, theta: f32| {
        let mut c = Config::toy(&spec, 4, 31, 1, 32);
        (c.rope_theta, c.no_rope_layers) = (theta, if no_rope { vec![0] } else { vec![] });
        let g = stepper::<Norm>(&c);
        let ws = tessera_testkit::weights(&g, &mut tessera_testkit::Noise(13));
        let feeds = feeds(Tensor::u32(vec![4], vec![7; 4]));
        let out = run_kept(&g, &ws, &mut Store::default(), 0, &feeds).unwrap();
        out[1].bytes().to_vec()
    };
    assert_eq!(run_theta(true, 10.0), run_theta(true, 1e6));
    assert_ne!(run_theta(false, 10.0), run_theta(false, 1e6));
}
