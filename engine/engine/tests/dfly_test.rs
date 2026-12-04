//! End-to-end CPU greedy parity test for Hy4-flash + built-in DFly2.

use tessera_engine::testing::{host_settings, loopback_links, two_place};
use tessera_engine::{
    BatchDfly, Engine, Event, Graph, Recipe, Request, Settings, ThinkLimit, Weight,
};
use tessera_interp::Tensor;
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_speculate::{DflyDrafter, DflySpeculate, SpecLen};

fn synth_weights(g: &Graph, mut s: u64) -> Vec<Weight> {
    g.weights
        .iter()
        .map(|w| {
            let shape: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                    .collect();
            let data = (0..shape.iter().product::<usize>())
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (((s >> 40) as f32 / (1u32 << 24) as f32) - 0.5) * 0.2
                })
                .collect();
            Weight::Floats(Tensor::f32(shape, data))
        })
        .collect()
}

fn dfly_pair(cfg: hy4::Config, max_context: u64) -> (Graph, Graph, Graph, dfly::DflyConfig) {
    dfly_pair_win(cfg, max_context, 2048)
}

fn dfly_pair_win(
    mut cfg: hy4::Config,
    max_context: u64,
    window: u64,
) -> (Graph, Graph, Graph, dfly::DflyConfig) {
    cfg.stack.max_seqs = 1;
    cfg.stack.max_context = max_context;
    let dcfg = dfly::DflyConfig {
        layers: 1,
        vocab: cfg.stack.vocab,
        hidden: cfg.stack.hidden,
        heads: cfg.stack.heads,
        q_lora: cfg.q_latent,
        kv_lora: cfg.latent,
        nope: cfg.nope,
        rope: cfg.rope,
        v_head: cfg.stack.head_dim,
        intermediate: 48,
        hc_intermediate: cfg.stack.hidden,
        rope_theta: cfg.rope_theta_dsa,
        eps: cfg.eps,
        mask_token: (cfg.stack.vocab - 1) as u32,
        target_kv_layers: vec![1],
        draft_k: 3,
        slots: 1,
        max_context,
        window,
        kfly_hid_ffn: 0,
        kfly_kv_ffn: 0,
    };
    let mut plain_cfg = cfg.clone();
    plain_cfg.stack.taps.clear();
    let plain_g = hy4::stepper::<PlainLatent>(&plain_cfg);
    cfg.stack.taps = dcfg.target_taps(cfg.stack.layers);
    let tapped_g = hy4::stepper::<PlainLatent>(&cfg);
    let dfly_g = dfly::stepper(&dcfg);
    (plain_g, tapped_g, dfly_g, dcfg)
}

fn small_dfly_pair() -> (Graph, Graph, Graph, dfly::DflyConfig) {
    dfly_pair(hy4::Config::hy4_small(), 32)
}

fn load_drafter(drafter: &mut DflyDrafter, weights: &[Weight]) {
    for (at, w) in weights.iter().enumerate() {
        drafter.load_weight(at as u32, w).unwrap();
    }
}

fn sample_req(max_tokens: usize) -> Request {
    Request {
        tokens: vec![1, 3, 5, 7, 9, 11],
        max_tokens,
        ..Request::default()
    }
}

fn collect_base(
    plain_g: Graph,
    target_w: &[Weight],
    settings: &Settings,
    max_tokens: usize,
) -> Vec<u32> {
    let mut base = Engine::open(plain_g, 32, &Recipe::default(), settings).unwrap();
    base.load(target_w).unwrap();
    let mut out = Vec::new();
    base.generate(sample_req(max_tokens), &mut |ev| {
        if let Event::Token(t) = ev {
            out.push(t);
        }
    })
    .unwrap();
    out
}

fn collect_spec(spec: &mut DflySpeculate<'_>, max_tokens: usize) -> Vec<u32> {
    let mut out = Vec::new();
    spec.generate(sample_req(max_tokens), &mut |ev| {
        if let Event::Token(t) = ev {
            out.push(t);
        }
        true
    })
    .unwrap();
    spec.settle().unwrap();
    out
}

#[test]
fn dfly_matches_target() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let target_w = synth_weights(&plain_g, 7);
    let dfly_w = synth_weights(&dfly_g, 19);
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let ref_toks = collect_base(plain_g, &target_w, &settings, 10);
    let mut target = Engine::open(tapped_g, 32, &recipe, &settings).unwrap();
    target.load(&target_w).unwrap();
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    assert_eq!(drafter.weight_count() as usize, dfly_w.len());
    assert!(drafter.share(0).is_none());
    load_drafter(&mut drafter, &dfly_w);
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(collect_spec(&mut spec, 10), ref_toks);
}

fn with_tp_dfly<R>(
    tapped_g: tessera_graph::Graph,
    dfly_g: tessera_graph::Graph,
    mask: u32,
    recipe: &Recipe,
    settings: &Settings,
    follow_fn: impl FnOnce(&mut Engine, &mut DflyDrafter) + Send + 'static,
    lead_fn: impl FnOnce(&mut Engine, &mut DflyDrafter) -> R,
) -> R {
    let [[ts0, ts1], [tc0, tc1]] = loopback_links();
    let [[ds0, ds1], _] = loopback_links();
    let (tg_f, dg_f, s_f, r_f) = (
        tapped_g.clone(),
        dfly_g.clone(),
        settings.clone(),
        recipe.clone(),
    );
    let follower = std::thread::spawn(move || {
        let mut te = Engine::open_ranked(
            tg_f.clone(),
            32,
            (&r_f, &s_f),
            two_place(false),
            ts1,
            Box::new(tc1),
        )
        .unwrap();
        te.load(&synth_weights(&tg_f, 7)).unwrap();
        let mut dr =
            DflyDrafter::open_ranked(dg_f.clone(), 32, mask, (&r_f, &s_f), two_place(false), ds1)
                .unwrap();
        load_drafter(&mut dr, &synth_weights(&dg_f, 19));
        follow_fn(&mut te, &mut dr);
    });
    let mut target = Engine::open_ranked(
        tapped_g.clone(),
        32,
        (recipe, settings),
        two_place(false),
        ts0,
        Box::new(tc0),
    )
    .unwrap();
    target.load(&synth_weights(&tapped_g, 7)).unwrap();
    let mut drafter = DflyDrafter::open_ranked(
        dfly_g.clone(),
        32,
        mask,
        (recipe, settings),
        two_place(false),
        ds0,
    )
    .unwrap();
    assert!((0..drafter.weight_count()).any(|at| drafter.share(at).is_some()));
    load_drafter(&mut drafter, &synth_weights(&dfly_g, 19));
    let res = lead_fn(&mut target, &mut drafter);
    target.dismiss().unwrap();
    follower.join().unwrap();
    res
}

#[test]
fn dfly_tp_matches_target() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let target_w = synth_weights(&plain_g, 7);
    let (settings, recipe) = (host_settings(), Recipe::default());
    let ref_toks = collect_base(plain_g, &target_w, &settings, 6);
    let spec_toks = with_tp_dfly(
        tapped_g,
        dfly_g,
        dcfg.mask_token,
        &recipe,
        &settings,
        |te, dr| {
            DflySpeculate::new(te, dr).unwrap().follow().unwrap();
        },
        |target, drafter| {
            let mut spec = DflySpeculate::new(target, drafter).unwrap();
            collect_spec(&mut spec, 6)
        },
    );
    assert_eq!(spec_toks, ref_toks);
}
fn check_dfly_ring_parity(cfg: hy4::Config, window: u64, steps: usize) {
    let (plain_g, tapped_g, dfly_g, dcfg) = dfly_pair_win(cfg, 4096, window);
    if window < 1024 {
        assert!(tessera_lower::sliding_ring(&dfly_g, 0).is_some());
    }
    let target_w = synth_weights(&plain_g, 11);
    let dfly_w = synth_weights(&dfly_g, 29);
    let (settings, recipe) = (Settings::default(), Recipe::default());
    let mut base = Engine::open(plain_g, 4096, &recipe, &settings).unwrap();
    base.load(&target_w).unwrap();
    assert!(
        base.stateful(),
        "hy4_small at ctx=4096 must use a sliding ring"
    );
    let mut ref_toks = Vec::new();
    base.generate(sample_req(steps), &mut |ev| {
        if let Event::Token(t) = ev {
            ref_toks.push(t);
        }
    })
    .unwrap();
    let mut target = Engine::open(tapped_g, 4096, &recipe, &settings).unwrap();
    target.load(&target_w).unwrap();
    assert!(target.stateful());
    let mut drafter = DflyDrafter::open(dfly_g, 4096, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    let mut spec = DflySpeculate::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    assert_eq!(collect_spec(&mut spec, steps), ref_toks);
}

#[test]
fn dfly_sliding_ring_parity() {
    check_dfly_ring_parity(hy4::Config::hy4_small(), 2048, 12);
}

#[test]
fn dfly_sparse_ring_parity() {
    check_dfly_ring_parity(hy4::Config::hy4_small_sparse(), 2048, 20);
}

#[test]
fn dfly_self_ring_parity() {
    check_dfly_ring_parity(hy4::Config::hy4_small_sparse(), 8, 20);
}

fn ask(tokens: &[u32], max_tokens: usize, think: Option<ThinkLimit>) -> Request {
    Request {
        tokens: tokens.to_vec(),
        max_tokens,
        think,
        ..Request::default()
    }
}

fn gen_tokens(engine: &mut Engine, request: Request) -> Vec<u32> {
    let mut out = Vec::new();
    engine
        .generate(request, &mut |ev| {
            if let Event::Token(t) = ev {
                out.push(t);
            }
        })
        .unwrap();
    out
}

fn collect_dfly_pair(
    batch: &mut tessera_engine::BatchDfly<'_>,
    requests: [Request; 2],
) -> [Vec<u32>; 2] {
    let (tx0, rx0) = std::sync::mpsc::channel();
    let (tx1, rx1) = std::sync::mpsc::channel();
    for (request, tx) in requests.into_iter().zip([tx0, tx1]) {
        batch.submit(
            request,
            Box::new(move |ev| {
                let _ = tx.send(ev);
                true
            }),
        );
    }
    while batch.step().unwrap() {}
    [rx0, rx1].map(|rx| {
        rx.into_iter()
            .filter_map(|e| match e {
                Event::Token(t) => Some(t),
                _ => None,
            })
            .collect()
    })
}

#[test]
fn dfly_batch_matches_single() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let (target_w, dfly_w) = (synth_weights(&plain_g, 7), synth_weights(&dfly_g, 19));
    let recipe = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let settings = Settings::default();

    let mut base = Engine::open(plain_g, 32, &Recipe::default(), &settings).unwrap();
    base.load(&target_w).unwrap();
    let (p0, p1) = (vec![1, 3, 5, 7, 9, 11], vec![2, 4, 6, 8]);
    let [want0, want1] = [&p0, &p1].map(|p| gen_tokens(&mut base, ask(p, 8, None)));
    // A zero budget bans the first greedy id.
    let think = Some(ThinkLimit {
        open: want0[0],
        close: want0[1],
        budget: 0,
        inside: false,
    });
    let limited = gen_tokens(&mut base, ask(&p0, 8, think));
    assert!(!limited.contains(&want0[0]), "{limited:?}");

    let mut target = Engine::open(tapped_g, 32, &recipe, &settings).unwrap();
    target.load(&target_w).unwrap();
    let mut drafter = DflyDrafter::open(dfly_g, 32, dcfg.mask_token, &recipe, &settings).unwrap();
    load_drafter(&mut drafter, &dfly_w);
    let mut batch = BatchDfly::new(&mut target, &mut drafter)
        .unwrap()
        .with_spec_len(SpecLen::fixed(dcfg.draft_k as usize))
        .with_prefill_chunk(4);
    let got = collect_dfly_pair(&mut batch, [ask(&p0, 8, None), ask(&p1, 8, None)]);
    assert_eq!(got, [want0.clone(), want1.clone()]);
    let got = collect_dfly_pair(&mut batch, [ask(&p0, 8, think), ask(&p1, 8, None)]);
    assert_eq!(got, [limited, want1]);
}

#[test]
fn dfly_batch_tp_matches() {
    let (plain_g, tapped_g, dfly_g, dcfg) = small_dfly_pair();
    let target_w = synth_weights(&plain_g, 7);
    let recipe = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let settings = host_settings();
    let (p0, p1) = (vec![1, 3, 5, 7, 9, 11], vec![2, 4, 6, 8]);
    let mut base = Engine::open(plain_g, 32, &Recipe::default(), &settings).unwrap();
    base.load(&target_w).unwrap();
    let [want0, want1] = [&p0, &p1].map(|p| gen_tokens(&mut base, ask(p, 6, None)));
    let k = dcfg.draft_k as usize;
    let [got0, got1] = with_tp_dfly(
        tapped_g,
        dfly_g,
        dcfg.mask_token,
        &recipe,
        &settings,
        move |te, dr| {
            BatchDfly::new(te, dr)
                .unwrap()
                .with_spec_len(SpecLen::fixed(k))
                .with_prefill_chunk(4)
                .follow()
                .unwrap();
        },
        move |target, drafter| {
            let mut batch = BatchDfly::new(target, drafter)
                .unwrap()
                .with_spec_len(SpecLen::fixed(k))
                .with_prefill_chunk(4);
            collect_dfly_pair(&mut batch, [ask(&p0, 6, None), ask(&p1, 6, None)])
        },
    );
    assert_eq!(got0, want0);
    assert_eq!(got1, want1);
}
