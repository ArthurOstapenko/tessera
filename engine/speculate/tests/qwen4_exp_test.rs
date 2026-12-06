//! Seeded sampling on a stateful qwen4_exp target.

mod common;

use common::{open_drafter, open_engine, req, target_spec};
use tessera_engine::qwen4_exp::{Config, Moe, stepper};
use tessera_engine::testing::{collect_ids, ple_table};
use tessera_engine::{PleStore, Recipe, Request, Sampling};
use tessera_models::dflash;
use tessera_run_device::testing::runs;
use tessera_speculate::BatchDFlash;
use tessera_testkit::{Noise, weights};

/// Seeded sampling across `BatchDFlash` slots completes deterministically.
#[test]
fn stateful_batch_sampled() {
    let mut c = Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, 32);
    let spec = target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, c.tied);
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
        let run_sampled = || {
            let mut te = open_engine(&g, &tw, 32, &Recipe::default(), &settings);
            te.set_ple(PleStore::open(ple.clone()).unwrap());
            let mut dr = open_drafter(&d_graph, &dw, 32, 4, 0, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
            let mut rxs = Vec::new();
            for &(p, max) in prompts {
                let (tx, rx) = std::sync::mpsc::channel();
                let r = Request {
                    sampling: sampled,
                    ..req(p, max)
                };
                batch.submit(r, Box::new(move |ev| tx.send(ev).is_ok()));
                rxs.push(rx);
            }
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
