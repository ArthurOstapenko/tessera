//! Batch sampling scoping and RNG parity tests.

use std::sync::mpsc;
use tessera_engine::testing::{collect_ids, host_settings, open_engine, open_target, zero_last};
use tessera_engine::{
    Allowed, Batch, BoundedKvMode, Engine, Event, Fair, Fault, Guide, Pins, Recipe, Request, Role,
    Sampling, Site, Steps, Weight,
};
use tessera_gpukit::backend::Backend;
use tessera_graph::{DimExpr, DimName, Graph, Shape};
use tessera_interp::Tensor;
use tessera_lower::Knobs;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, named};
use tessera_models::decoder::{Config, stepper};
use tessera_models::inkling2::{self, Plain};
use tessera_models::nemotron_h;
use tessera_models::shared::Swiglu;
use tessera_parity_cases::{
    batch_all_nan_parity, batch_bounded_heads_parity, batch_cast_mask_err,
    batch_edit_overflow_parity, batch_empty_mask_parity, batch_exact_parity,
    batch_form_owner_parity, batch_fp8_nan_parity, batch_gpu_dualhead, batch_gpu_heads,
    batch_hold_fast, batch_hold_sparse_tie, batch_mixed_fast, batch_no_logits_guard,
    batch_off_parity, batch_short_bits_parity, batch_stop_oov_parity, batch_stripped_mask_parity,
    frame,
};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn rename_dim(g: &mut Graph, from: DimName, to: DimName) {
    fn map_expr(e: &DimExpr, from: DimName, to: DimName) -> DimExpr {
        match e {
            DimExpr::Const(c) => DimExpr::Const(*c),
            DimExpr::Dim(n) => DimExpr::Dim(if *n == from { to } else { *n }),
            DimExpr::Mul(a, b) => DimExpr::Mul(
                Box::new(map_expr(a, from, to)),
                Box::new(map_expr(b, from, to)),
            ),
            DimExpr::Add(a, b) => DimExpr::Add(
                Box::new(map_expr(a, from, to)),
                Box::new(map_expr(b, from, to)),
            ),
        }
    }
    let map_shape = |s: &mut Shape| {
        s.0 = s.0.iter().map(|e| map_expr(e, from, to)).collect();
    };
    for d in &mut g.dims {
        if d.name == from {
            d.name = to;
        }
    }
    for w in &mut g.weights {
        map_shape(&mut w.ty.shape);
    }
    for k in &mut g.kept {
        map_shape(&mut k.shape);
    }
    for e in &mut g.entries {
        for i in &mut e.inputs {
            map_shape(&mut i.ty.shape);
        }
    }
    for n in &mut g.nodes {
        map_shape(&mut n.ty.shape);
        n.op = n.op.map_dims(|e| map_expr(e, from, to));
    }
}

/// Drops every `Role::Logits` output.
fn strip(g: &mut Graph) {
    for entry in &mut g.entries {
        entry.outputs.retain(|o| o.role != Role::Logits);
    }
}

fn apply_knobs(engine: &mut Engine, knobs: &[&str]) {
    if !knobs.is_empty() {
        let mut set = Knobs::default();
        for k in knobs {
            set.parse(k).unwrap();
        }
        engine.set_knobs(&set);
    }
}

fn open_with(steps: Steps, knobs: &[&str], tied: bool, vocab: u64, strip_logits: bool) -> Engine {
    open_recipe(
        steps,
        knobs,
        vocab,
        strip_logits,
        Pins::default(),
        false,
        |w| {
            if tied {
                zero_last(w);
            }
        },
    )
}

fn open_inkling2(steps: Steps, knobs: &[&str], strip_logits: bool) -> Engine {
    let mut cfg = inkling2::Config::small();
    cfg.stack.steps = steps;
    let mut g = inkling2::stepper::<Plain>(&cfg);
    if strip_logits {
        strip(&mut g);
    }
    tessera_graph::verify(&g).unwrap();
    let w = weights(&g, &mut Noise(41));
    let mut engine = open_target(&g, &w, 16, &host_settings());
    apply_knobs(&mut engine, knobs);
    engine
}

fn open_renamed_31_stripped(steps: Steps, knobs: &[&str]) -> Engine {
    let mut cfg = Config::toy(2, 32);
    cfg.stack.vocab = 31;
    cfg.stack.steps = steps;
    let mut g = stepper::<Norm, Swiglu>(&cfg);
    rename_dim(&mut g, DimName::Vocab, DimName::named("OutputClasses"));
    strip(&mut g);
    assert!(g.dims.iter().all(|d| d.name != DimName::Vocab));
    tessera_graph::verify(&g).unwrap();
    let w = weights(&g, &mut Noise(41));
    let mut engine = open_target(&g, &w, 32, &host_settings());
    apply_knobs(&mut engine, knobs);
    engine
}

fn open(steps: Steps, knobs: &[&str]) -> Engine {
    open_with(steps, knobs, false, 32, false)
}

fn open_tied(steps: Steps, knobs: &[&str]) -> Engine {
    open_with(steps, knobs, true, 32, false)
}

fn open_vocab_31(steps: Steps, knobs: &[&str]) -> Engine {
    open_with(steps, knobs, false, 31, false)
}

fn open_no_logits(steps: Steps, knobs: &[&str]) -> Engine {
    open_with(steps, knobs, false, 32, true)
}

#[test]
fn mixed_fast_path() {
    batch_mixed_fast(&open);
}

#[test]
fn hold_fast_path() {
    batch_hold_fast(&open);
}

#[test]
fn hold_sparse_tie_parity() {
    batch_hold_sparse_tie(&open_tied);
}

#[test]
fn hold_empty_mask_parity() {
    batch_empty_mask_parity(&open, 32);
}

#[test]
fn hold_narrow_empty_mask() {
    batch_empty_mask_parity(&open_vocab_31, 31);
}

#[test]
fn no_logits_sparse_guard() {
    batch_no_logits_guard(&open_no_logits, &open, 32);
}

#[test]
fn exact_sampled_parity() {
    batch_exact_parity(&open);
}

#[test]
fn off_sampled_parity() {
    batch_off_parity(&open);
}

#[test]
fn stripped_inkling2_mask_parity() {
    let masks = [
        ("few_60", Allowed::Few(vec![60])),
        ("except_0_60", Allowed::Except((0..60).collect())),
    ];
    batch_stripped_mask_parity(
        &|s, k| open_inkling2(s, k, true),
        &|s, k| open_inkling2(s, k, false),
        60,
        &masks,
    );
}

#[test]
fn stripped_renamed_mask_parity() {
    let masks = [("few_31", Allowed::Few(vec![31]))];
    batch_stripped_mask_parity(&open_renamed_31_stripped, &open_vocab_31, 31, &masks);
}

#[test]
fn short_bits_owner_parity() {
    batch_short_bits_parity(&|s, k| open_with(s, k, true, 64, false), true);
    batch_short_bits_parity(&|s, k| open_with(s, k, false, 64, false), false);
}

#[test]
fn stop_oov_one_parity() {
    let stop63: Vec<u32> = (32..63).collect();
    batch_stop_oov_parity(
        &|s, k| open_with(s, k, true, 63, false),
        63,
        &Allowed::Bits(vec![0]),
        &stop63,
        true,
    );
    batch_stop_oov_parity(
        &|s, k| open_with(s, k, false, 63, false),
        63,
        &Allowed::Bits(vec![0]),
        &stop63,
        false,
    );
    batch_stop_oov_parity(&open_vocab_31, 31, &Allowed::Few(vec![5, 31]), &[5], false);
}

#[test]
fn edit_overflow_owner_parity() {
    batch_edit_overflow_parity(&open, 32);
}

#[test]
fn all_nan_sentinel_parity() {
    batch_all_nan_parity(
        &|s, k| open_recipe(s, k, 32, false, Pins::default(), false, nan_last),
        32,
    );
}

#[test]
fn bounded_heads_owner_parity() {
    batch_bounded_heads_parity(
        &|s, k| open_recipe(s, k, 32, false, Pins::default(), true, |_| {}),
        &|s, k| open_recipe(s, k, 32, false, Pins::default(), true, nan_last),
        32,
    );
}

/// A toy stepper over 32 rows, or a bounded frame.
fn open_recipe(
    steps: Steps,
    knobs: &[&str],
    vocab: u64,
    strip_logits: bool,
    pins: Pins,
    bounded: bool,
    mutate: impl FnOnce(&mut [Tensor]),
) -> Engine {
    let ctx = if bounded { 512 } else { 32 };
    let mut cfg = Config::toy(2, ctx);
    cfg.stack.vocab = vocab;
    cfg.stack.steps = steps;
    let mut g = stepper::<Norm, Swiglu>(&cfg);
    if strip_logits {
        strip(&mut g);
    }
    let mut w = weights(&g, &mut Noise(41));
    mutate(&mut w);
    let recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    let mut engine = if bounded {
        let stored: Vec<Weight> = w.into_iter().map(Weight::Floats).collect();
        let cfg_b = frame(BoundedKvMode::Streaming);
        let mut e = Engine::open_bounded(g, 512, &recipe, &host_settings(), cfg_b).unwrap();
        e.load(&stored).unwrap();
        e
    } else {
        open_engine(&g, &w, 32, &recipe, &host_settings())
    };
    apply_knobs(&mut engine, knobs);
    engine
}

/// Sets one hidden value of token 8's embedding to `v`.
fn poison_token8(w: &mut [Tensor], v: f32) {
    let mut vals = w[0].floats().unwrap().to_vec();
    let hidden = w[0].shape[1];
    vals[8 * hidden] = v;
    w[0] = Tensor::f32(w[0].shape.clone(), vals);
}

/// Fills the last weight with `NaN`.
fn nan_last(w: &mut [Tensor]) {
    let last = w.last_mut().unwrap();
    *last = Tensor::f32(last.shape.clone(), vec![f32::NAN; last.len()]);
}

#[test]
fn bf16_logits_owner_parity() {
    for pins in [
        Pins::default().site(Site::Logits, BF16_FORM),
        Pins::default().outputs(BF16_FORM),
    ] {
        batch_form_owner_parity(
            &|s, k| open_recipe(s, k, 32, false, pins.clone(), false, |_| {}),
            Some(&|s, k| open_recipe(s, k, 32, false, pins.clone(), true, |_| {})),
            false,
        );
    }
}

#[test]
fn fp8_logits_owner_parity() {
    let pins = Pins::default().site(Site::Logits, FP8_FORM);
    batch_fp8_nan_parity(&|s, k| {
        open_recipe(s, k, 32, false, pins.clone(), false, |w| {
            poison_token8(w, f32::NAN)
        })
    });
}

#[test]
fn bf16_act_f32_fast() {
    let pins = Pins::default().activations(BF16_FORM);
    batch_form_owner_parity(
        &|s, k| open_recipe(s, k, 32, false, pins.clone(), false, |_| {}),
        None,
        true,
    );
}

#[test]
fn mixed_guided_sparse_tie() {
    struct Few(Vec<u32>);
    impl Guide for Few {
        fn allowed(&mut self) -> Result<Allowed, Fault> {
            Ok(Allowed::Few(self.0.clone()))
        }
        fn accept(&mut self, _: u32) -> Result<(), Fault> {
            Ok(())
        }
    }

    let run_one = |knobs: &[&str], budget: usize, greedy_lp: Option<usize>, sampled: &[u32]| {
        let mut engine = open_with(Steps::Masked, knobs, false, 4096, false);
        let mut batch = Batch::new(&mut engine, Box::new(Fair));
        batch.budget(budget);
        let (tx0, rx0) = mpsc::channel();
        batch.submit(
            Request {
                tokens: vec![0],
                max_tokens: 1,
                logprobs: greedy_lp,
                guide: Some(Box::new(Few(vec![523, 3415]))),
                ..Request::default()
            },
            Box::new(move |e| tx0.send(e).is_ok()),
        );
        let (tx1, _rx1) = mpsc::channel();
        batch.submit(
            Request {
                tokens: sampled.to_vec(),
                max_tokens: 1,
                sampling: Sampling {
                    temperature: 1.0,
                    seed: Some(11),
                    ..Sampling::default()
                },
                ..Request::default()
            },
            Box::new(move |e| tx1.send(e).is_ok()),
        );
        assert!(batch.step().unwrap());
        drop(batch);
        let events: Vec<Event> = rx0.try_iter().collect();
        let ids = collect_ids(&events);
        assert_eq!(ids.len(), 1);
        (ids[0], engine.kernels().contains_key("argmax"))
    };

    for knobs in [
        &["batch:prefill_rows=2", "batch:decode_steps=2"][..],
        &[
            "spec:exact_sampled=1",
            "batch:prefill_rows=2",
            "batch:decode_steps=2",
        ][..],
    ] {
        let (unsched, argmax) = run_one(knobs, 1, None, &[1, 2, 3, 4, 5]);
        let (kept_s, _) = run_one(knobs, 1, None, &[1]);
        let (with_lp, _) = run_one(knobs, 1, Some(0), &[1, 2, 3, 4, 5]);
        let (drop_row, _) = run_one(knobs, 3, None, &[1, 2, 3, 4, 5]);
        assert_eq!(kept_s, 523, "kept sampled ({knobs:?})");
        assert_eq!(with_lp, 523, "greedy logprobs ({knobs:?})");
        assert_eq!(drop_row, 523, "dropped prefill row ({knobs:?})");
        assert_eq!(unsched, 523, "unscheduled sampled ({knobs:?})");
        assert!(argmax, "unscheduled sampled left Role::Tokens ({knobs:?})");
    }
}

/// Stripped graphs with cast token outputs reject masked picks.
#[test]
fn cast_mask_err() {
    let mut c = Config::toy(2, 16);
    c.stack.steps = Steps::Masked;
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(41));
    batch_cast_mask_err(g, &w);
}

/// Native-BF16 stateful and bounded-KV models stay on GPU heads.
#[test]
fn cuda_stateful_heads() {
    tessera_gpukit::testing::require_gpu();
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let pins = Pins::default()
        .activations(BF16_FORM)
        .site(Site::Logits, F32_FORM);
    let recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    let mut ncfg = nemotron_h::Config::small();
    ncfg.stack.steps = Steps::Masked;
    let ng = nemotron_h::stepper(&ncfg);
    let mut ne = open_engine(&ng, &weights(&ng, &mut Noise(41)), 16, &recipe, &s);
    assert!(ne.stateful());
    batch_gpu_heads(&mut ne, "nemotron_h_bf16_cuda");
    let mut bcfg = Config::toy(2, 512);
    bcfg.stack.steps = Steps::Masked;
    let bg = stepper::<Norm, Swiglu>(&bcfg);
    let bw: Vec<Weight> = weights(&bg, &mut Noise(41))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let mut be =
        Engine::open_bounded(bg, 512, &recipe, &s, frame(BoundedKvMode::Streaming)).unwrap();
    be.load(&bw).unwrap();
    batch_gpu_heads(&mut be, "bounded_bf16_cuda");
}

/// Mixed greedy and sampled batch keeps CUDA `dualhead` top-1 active.
#[test]
fn cuda_dualhead_parity() {
    tessera_gpukit::testing::require_gpu();
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let mut cfg = Config::toy(2, 32);
    (cfg.stack.layers, cfg.stack.vocab, cfg.stack.hidden) = (1, 8192, 256);
    (cfg.stack.heads, cfg.stack.head_dim, cfg.kv_heads) = (8, 32, 2);
    (cfg.stack.ffn, cfg.stack.steps, cfg.tied) = (256, Steps::Plain, false);
    let g = stepper::<Norm, Swiglu>(&cfg);
    let i4 = named("int4_g32_bf16").unwrap();
    let pins = Pins::default()
        .activations(BF16_FORM)
        .site(Site::Logits, F32_FORM)
        .pin("head", i4);
    let recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    let ws: Vec<Weight> = weights(&g, &mut Noise(77))
        .into_iter()
        .enumerate()
        .map(|(k, t)| match k + 1 == g.weights.len() {
            true => Weight::Packed(i4, i4.pack(t.floats().unwrap())),
            false => Weight::Floats(t),
        })
        .collect();
    let mut e = Engine::open(g, 32, &recipe, &s).unwrap();
    e.load(&ws).unwrap();
    apply_knobs(
        &mut e,
        &[
            "spec:exact_sampled=1",
            "batch:prefill_rows=2",
            "batch:decode_steps=2",
        ],
    );
    batch_gpu_dualhead(&mut e);
}
