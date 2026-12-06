use super::{
    BridgeConfig, Config, ConvConfig, MarkovConfig, SelectorConfig, TargetSpec, TieredHeadConfig,
    stepper, stepper_host_embed, stepper_rotated, stepper_rotated_host_embed,
};
use tessera_graph::Role;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_trace::Norm;

#[test]
fn host_embed_parity() {
    let spec = TargetSpec {
        vocab: 32,
        hidden: 16,
        layers: 2,
        tied: false,
    };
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
    let rot_spec = TargetSpec {
        vocab: 32,
        hidden: 128,
        layers: 2,
        tied: false,
    };
    let mut rot = Config::toy(&rot_spec, 4, 31, 1, 32);
    (
        rot.stack.heads,
        rot.kv_heads,
        rot.stack.head_dim,
        rot.stack.ffn,
    ) = (4, 4, 32, 256);
    for (c, gd, gh) in [
        (
            &dspark,
            stepper::<Norm>(&dspark),
            stepper_host_embed::<Norm>(&dspark),
        ),
        (
            &plain,
            stepper::<()>(&plain),
            stepper_host_embed::<()>(&plain),
        ),
        (
            &df2,
            stepper::<Norm>(&df2),
            stepper_host_embed::<Norm>(&df2),
        ),
        (
            &bridged,
            stepper::<Norm>(&bridged),
            stepper_host_embed::<Norm>(&bridged),
        ),
        (
            &tiered,
            stepper::<Norm>(&tiered),
            stepper_host_embed::<Norm>(&tiered),
        ),
        (
            &rot,
            stepper_rotated::<Norm>(&rot),
            stepper_rotated_host_embed::<Norm>(&rot),
        ),
    ] {
        assert!(tessera_graph::verify(&gh).is_ok());
        assert_eq!(gh.weights.len() + 1, gd.weights.len());
        assert_eq!(gh.entries[0].inputs.last().unwrap().role, Role::Ple);
        let ws = tessera_testkit::weights(&gd, &mut tessera_testkit::Noise(5));
        let (mut st, emb) = (
            [Store::default(), Store::default()],
            ws[0].floats().unwrap(),
        );
        let (b, h, tw) = (
            c.block_size as usize,
            c.stack.hidden as usize,
            c.tap_width() as usize,
        );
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
