//! Speculative decoding on a stateful qwen4_exp target.

mod common;

use common::{open_drafter, spec_events};
use tessera_engine::qwen4_exp::{Config, Moe, stepper};
use tessera_engine::testing::{collect_ids, gen_ids, open_target, ple_table};
use tessera_engine::{Engine, Penalties, PleStore, Request, Settings, Steps};
use tessera_models::dflash::{self, TargetSpec};
use tessera_run_device::testing::runs;
use tessera_speculate::Speculate;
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
