//! Speculative decoding on a stateful qwen4_exp target.

mod common;

use common::{open_drafter, open_engine, open_mtp, req, spec_events};
use tessera_engine::qwen4_exp::{
    Config, DenseMlp, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper,
};
use tessera_engine::testing::{collect_ids, gen_ids, open_target, ple_table};
use tessera_engine::{
    Batch, Engine, Event, Fair, Penalties, PleStore, Recipe, Request, Sampling, Settings, Steps,
};
use tessera_models::dflash::{self, TargetSpec};
use tessera_run_device::testing::runs;
use tessera_speculate::{BatchDFlash, BatchMtp, MtpSpeculate, Speculate};
use tessera_testkit::{Noise, weights};

/// A tapped tiny model with its own PLE store.
fn tapped_engine(g: &tessera_engine::Graph, settings: &Settings) -> Engine {
    let mut engine = open_target(g, &weights(g, &mut Noise(3)), 16, settings);
    engine.set_ple(PleStore::open(ple_table().1).unwrap());
    engine
}

/// Guided or not, stateful DFlash decodes as greedy does.
#[test]
fn stateful_dflash_greedy() {
    let mut c = Config::tiny();
    c.stack.steps = Steps::Masked;
    let spec = TargetSpec {
        vocab: c.stack.vocab,
        hidden: c.stack.hidden,
        layers: c.stack.layers,
        tied: c.tied,
    };
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 1, 16);
    c.stack.taps = d_cfg.tap_layers();
    let g = stepper::<Moe>(&c);
    let d_graph = dflash::stepper::<()>(&d_cfg);
    let penalties = Penalties {
        presence: 2.0,
        ..Penalties::default()
    };
    let request = |guided: bool| Request {
        tokens: vec![1, 3, 5, 2],
        max_tokens: 10,
        guide: penalties.guide(&[1, 3, 5, 2]).filter(|_| guided),
        ..Request::default()
    };
    for settings in runs() {
        for guided in [false, true] {
            let mut baseline = tapped_engine(&g, &settings);
            let mut target = tapped_engine(&g, &settings);
            let dw = weights(&d_graph, &mut Noise(23));
            let mut drafter = open_drafter(&d_graph, &dw, 16, 4, 0, &settings);
            let want = gen_ids(&mut baseline, request(guided));
            let mut run = Speculate::new(&mut target, &mut drafter).unwrap();
            let (got, stats) = spec_events(|emit| run.generate(request(guided), emit));
            assert_eq!(collect_ids(&got), want);
            assert!(stats.steps > 0);
        }
    }
}

/// Multi-slot `BatchDFlash` on `qwen4_exp` + PLE matches plain greedy.
#[test]
fn stateful_batch_dflash() {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, 32);
    let spec = TargetSpec {
        vocab: c.stack.vocab,
        hidden: c.stack.hidden,
        layers: c.stack.layers,
        tied: c.tied,
    };
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 4, 32);
    c.stack.taps = d_cfg.tap_layers();
    let (g, d_graph, ple) = (
        stepper::<Moe>(&c),
        dflash::stepper::<()>(&d_cfg),
        ple_table().1,
    );
    let (tw, dw) = (
        weights(&g, &mut Noise(13)),
        weights(&d_graph, &mut Noise(29)),
    );
    let prompts: &[(&[u32], usize)] = &[(&[1, 3, 5, 2], 7), (&[4, 2, 6, 1, 7], 9), (&[7, 5, 3], 6)];
    let sampled = Sampling {
        temperature: 0.7,
        top_k: 4,
        seed: Some(19),
        ..Default::default()
    };
    for settings in runs() {
        let open_ple = |recipe: &Recipe| {
            let mut e = open_engine(&g, &tw, 32, recipe, &settings);
            e.set_ple(PleStore::open(ple.clone()).unwrap());
            e
        };
        let want: Vec<Vec<u32>> = prompts
            .iter()
            .map(|&(p, max)| {
                let mut e = open_ple(&Recipe::default());
                let mut b = Batch::new(&mut e, Box::new(Fair));
                let (tx, rx) = std::sync::mpsc::channel();
                b.submit(req(p, max), Box::new(move |ev| tx.send(ev).is_ok()));
                while b.step().unwrap() {}
                collect_ids(&rx.try_iter().collect::<Vec<_>>())
            })
            .collect();
        for paged in [false, true] {
            let mut recipe = Recipe::default();
            if paged {
                recipe.kept = &tessera_lower::kept::PAGED16;
            }
            for slice in [&prompts[..1], prompts] {
                let mut te = open_ple(&recipe);
                let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
                let mut batch = BatchDFlash::new(&mut te, &mut dr)
                    .unwrap()
                    .with_prefill_chunk(3);
                batch.reuse();
                let rxs: Vec<_> = slice
                    .iter()
                    .map(|&(p, max)| {
                        let (tx, rx) = std::sync::mpsc::channel();
                        batch.submit(req(p, max), Box::new(move |ev| tx.send(ev).is_ok()));
                        rx
                    })
                    .collect();
                while batch.step().unwrap() {}
                let evs: Vec<Vec<Event>> =
                    rxs.into_iter().map(|r| r.try_iter().collect()).collect();
                assert!(
                    evs.iter()
                        .all(|es| !es.iter().any(|e| matches!(e, Event::Kept(_))))
                );
                let got: Vec<Vec<u32>> = evs.iter().map(|es| collect_ids(es)).collect();
                assert_eq!(got, want[..slice.len()], "paged={paged}");
            }
        }
        // Seeded sampling across slots completes deterministically.
        let run_sampled = || {
            let mut te = open_ple(&Recipe::default());
            let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
            let rxs: Vec<_> = prompts
                .iter()
                .map(|&(p, max)| {
                    let (tx, rx) = std::sync::mpsc::channel();
                    let r = Request {
                        sampling: sampled,
                        ..req(p, max)
                    };
                    batch.submit(r, Box::new(move |ev| tx.send(ev).is_ok()));
                    rx
                })
                .collect();
            while batch.step().unwrap() {}
            rxs.into_iter()
                .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
                .collect::<Vec<_>>()
        };
        let a = run_sampled();
        assert_eq!(a, run_sampled());
        assert!(a.iter().zip(prompts).all(|(g, &(_, m))| g.len() == m));
    }
}

/// Solo and batched native Qwen4 MTP match plain greedy decoding.
#[test]
fn stateful_qwen4_mtp_greedy() {
    let mut moe_c = Config::tiny();
    (moe_c.stack.max_seqs, moe_c.stack.max_context) = (2, 24);
    moe_c.stack.taps = vec![mtp_tap_layer(&moe_c)];
    let mut dense_c = Config::dense_tiny();
    (dense_c.stack.max_seqs, dense_c.stack.max_context) = (2, 24);
    dense_c.stack.taps = vec![mtp_tap_layer(&dense_c)];
    let cases = [
        (
            stepper::<Moe>(&moe_c),
            mtp_stepper::<Moe>(&mtp_config(&moe_c)),
            true,
        ),
        (
            stepper::<DenseMlp>(&dense_c),
            mtp_stepper::<DenseMlp>(&mtp_config(&dense_c)),
            false,
        ),
    ];
    let prompts: &[(&[u32], usize)] = &[(&[1, 3, 5, 2], 8), (&[4, 2, 6, 1, 7], 7)];
    for (tg, mg, use_ple) in cases {
        let (tw, mw, ple) = (
            weights(&tg, &mut Noise(31)),
            weights(&mg, &mut Noise(37)),
            ple_table().1,
        );
        for settings in runs() {
            let open_t = || {
                let mut e = open_target(&tg, &tw, 24, &settings);
                if use_ple {
                    e.set_ple(PleStore::open(ple.clone()).unwrap());
                }
                e
            };
            let want: Vec<Vec<u32>> = prompts
                .iter()
                .map(|&(p, max)| gen_ids(&mut open_t(), req(p, max)))
                .collect();
            for depth in [1, 2, 3] {
                let mut target = open_t();
                let mut drafter = open_mtp(&mg, &mw, 24, &settings);
                let mut spec = MtpSpeculate::new(&mut target, &mut drafter, depth).unwrap();
                let (got, stats) =
                    spec_events(|e| spec.generate(req(prompts[0].0, prompts[0].1), e));
                assert_eq!(collect_ids(&got), want[0], "depth={depth}");
                assert!(stats.steps > 0);
            }
            let mut target = open_t();
            let mut drafter = open_mtp(&mg, &mw, 24, &settings);
            let mut batch = BatchMtp::new(&mut target, &mut drafter, 3)
                .unwrap()
                .with_prefill_chunk(3);
            let rxs: Vec<_> = prompts
                .iter()
                .map(|&(p, max)| {
                    let (tx, rx) = std::sync::mpsc::channel();
                    batch.submit(req(p, max), Box::new(move |ev| tx.send(ev).is_ok()));
                    rx
                })
                .collect();
            while batch.step().unwrap() {}
            let got: Vec<Vec<u32>> = rxs
                .into_iter()
                .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
                .collect();
            assert_eq!(got, want);
        }
    }
}
