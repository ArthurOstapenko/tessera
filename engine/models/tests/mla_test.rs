use tessera_graph::{Op, Pairs, Role, Stage};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_models::Stack;
use tessera_models::mla::{Config, Index, Moe, program, stepper};
use tessera_testkit::{Noise, weights};

/// Indexer RoPE distinguishes keys by position.
#[test]
fn indexer_rotates_prefix() {
    let mut cfg = Config {
        stack: Stack::sized([4, 8, 1, 1, 4, 4], 1, 6),
        dense_layers: 1,
        nope: 4,
        rope: 4,
        rope_theta: 10.0,
        q_latent: 4,
        latent: 4,
        dense_ffn: 4,
        experts: 2,
        top_k: 1,
        route_scale: 1.0,
        index: Some(Index {
            heads: 1,
            dim: 8,
            keep: 1,
            every: 1,
            rope_interleave: true,
        }),
        eps: 1e-5,
        multimodal: false,
    };
    let g = program::<Moe>(&cfg);
    let ropes = |g: &tessera_graph::Graph, want: Pairs| {
        g.nodes
            .iter()
            .filter(|n| {
                matches!(
                    &n.op,
                    Op::Row(r) if r.0.iter().any(|s| matches!(s, Stage::Rope { pairs, .. } if *pairs == want))
                )
            })
            .count()
    };
    // Attention and indexer each rotate queries and keys.
    assert_eq!(ropes(&g, Pairs::Adjacent), 4);
    cfg.index.as_mut().unwrap().rope_interleave = false;
    assert_eq!(ropes(&program::<Moe>(&cfg), Pairs::Halves), 2);

    // Every position shares the same unrotated index key.
    let mut ws = Vec::with_capacity(g.weights.len());
    for w in &g.weights {
        let shape: Vec<usize> =
            w.ty.shape
                .0
                .iter()
                .map(|e| e.value(&g.dims, &|_| None).unwrap() as usize)
                .collect();
        let n: usize = shape.iter().product();
        let mut data = vec![0.0f32; n];
        let last = w.path.last().map(|s| format!("{s:?}")).unwrap_or_default();
        let full = format!("{:?}", w.path);
        if full.contains("embed") {
            for t in 0..4 {
                data[t * 8] = 1.0;
                if t == 1 {
                    data[t * 8 + 1] = 1.0;
                }
            }
        } else if full.contains("k_bias") {
            data[0] = 1.0;
        } else if last.contains("norm") && !full.contains("k_norm") {
            data.fill(1.0);
        } else if full.contains("q_a") || full.contains("wq") || full.contains("weights") {
            data[0] = 1.0;
        } else if full.contains("kv_a") {
            data[1] = 1.0;
        } else if full.contains("kv_b") {
            data[4 * 4] = 1.0;
        } else if full.contains("head") {
            data[8 + 2] = 1.0;
        } else if full.contains("\"o\"") {
            data[2 * 4] = 1.0;
        }
        ws.push(Tensor::f32(shape, data));
    }
    let toks = Tensor::u32(vec![1, 6], vec![0, 0, 0, 0, 0, 1]);
    let pos = Tensor::u32(vec![1, 6], vec![0, 1, 2, 3, 4, 5]);
    let out = run(&g, &ws, 0, &[toks, pos]).unwrap();
    let logits = out[0].floats().unwrap();
    // Position 5 must attend to position 5, not position 0.
    let pos5_tok1 = logits[5 * 4 + 1];
    assert!(
        pos5_tok1 > 0.5,
        "expected RoPE indexer to pick pos 5, got logit {pos5_tok1}"
    );
}

/// Multimodal MLA splices visual rows in forward and stepper.
#[test]
fn multimodal_splices_visual() {
    let mut cfg = Config::glm53_small();
    let plain = program::<Moe>(&cfg);
    cfg.multimodal = true;
    let fwd = program::<Moe>(&cfg);
    let step = stepper::<Moe>(&cfg);
    let roles: Vec<Role> = step.entries[0].inputs.iter().map(|p| p.role).collect();
    assert_eq!(
        roles,
        [
            Role::Tokens,
            Role::Positions,
            Role::Slots,
            Role::Visual,
            Role::VisualMask
        ]
    );
    let ws = weights(&fwd, &mut Noise(7));
    let hidden = cfg.stack.hidden as usize;
    let ctx = 4usize;
    let pos: Vec<u32> = (0..ctx as u32).collect();
    let base = run(
        &plain,
        &ws,
        0,
        &[
            Tensor::u32(vec![1, ctx], vec![1, 2, 3, 4]),
            Tensor::u32(vec![1, ctx], pos.clone()),
        ],
    )
    .unwrap();
    let zeros = Tensor::f32(vec![1, ctx, hidden], vec![0.0; ctx * hidden]);
    let ones = Tensor::f32(vec![1, ctx, 1], vec![1.0; ctx]);
    let same = run(
        &fwd,
        &ws,
        0,
        &[
            Tensor::u32(vec![1, ctx], vec![1, 2, 3, 4]),
            Tensor::u32(vec![1, ctx], pos.clone()),
            zeros,
            ones,
        ],
    )
    .unwrap();
    assert_eq!(same[0].floats().unwrap(), base[0].floats().unwrap());

    let mut vis = vec![0.0f32; ctx * hidden];
    vis[hidden..2 * hidden].fill(1.5);
    let mask = vec![1.0f32, 0.0, 1.0, 1.0];
    let a = run(
        &fwd,
        &ws,
        0,
        &[
            Tensor::u32(vec![1, ctx], vec![1, 2, 3, 4]),
            Tensor::u32(vec![1, ctx], pos.clone()),
            Tensor::f32(vec![1, ctx, hidden], vis.clone()),
            Tensor::f32(vec![1, ctx, 1], mask.clone()),
        ],
    )
    .unwrap();
    let b = run(
        &fwd,
        &ws,
        0,
        &[
            Tensor::u32(vec![1, ctx], vec![1, 9, 3, 4]),
            Tensor::u32(vec![1, ctx], pos.clone()),
            Tensor::f32(vec![1, ctx, hidden], vis.clone()),
            Tensor::f32(vec![1, ctx, 1], mask.clone()),
        ],
    )
    .unwrap();
    assert_eq!(a[0].floats().unwrap(), b[0].floats().unwrap());
    assert_ne!(a[0].floats().unwrap(), base[0].floats().unwrap());

    let mut store = Store::default();
    let s = run_kept(
        &step,
        &ws,
        &mut store,
        0,
        &[
            Tensor::u32(vec![ctx], vec![1, 2, 3, 4]),
            Tensor::u32(vec![ctx], pos),
            Tensor::u32(vec![ctx], vec![0; ctx]),
            Tensor::f32(vec![ctx, hidden], vis),
            Tensor::f32(vec![ctx, 1], mask),
        ],
    )
    .unwrap();
    let (fl, sl) = (a[0].floats().unwrap(), s[1].floats().unwrap());
    for (x, y) in fl.iter().zip(sl) {
        assert!((x - y).abs() < 1e-4, "fwd {x} != step {y}");
    }
}

/// DFly2 config parsing and TP=2 sharding.
#[test]
fn dfly_shards() {
    use tessera_graph::{Parts, verify};
    use tessera_models::hy4::Config as Hy4Config;
    use tessera_models::hy4::dfly::{DflyConfig, shard, stepper};
    use tessera_models::keys::{Keys, Offered};

    let target = Hy4Config::hy4_small();
    let empty = [Offered::parse("config.json", "{}").unwrap()];
    let mut keys = Keys::new(&empty);
    assert!(DflyConfig::read(&mut keys, &target, 3).is_none());

    let json = r#"{
        "dfly_num_hidden_layers": 2,
        "dfly_target_kv_layers": [25, 29],
        "dfly_mask_token_id": 120009,
        "dfly_intermediate_size": 64
    }"#;
    let offered = [Offered::parse("config.json", json).unwrap()];
    let mut keys = Keys::new(&offered);
    let parsed = DflyConfig::read(&mut keys, &target, 3).expect("dfly config");
    assert_eq!(parsed.layers, 2);
    assert_eq!(parsed.target_kv_layers, vec![25, 29]);
    assert_eq!(parsed.mask_token, 120_009);
    assert_eq!(parsed.intermediate, 64);

    let c = DflyConfig::small();
    let g = stepper(&c);
    verify(&g).expect("dfly stepper verifies");
    let parts = Parts::even(2);
    let sharded = shard(&g, &parts, &|_, _, _, _| true, false).expect("dfly shards tp=2");
    verify(&sharded.graph).expect("sharded dfly verifies");
}
