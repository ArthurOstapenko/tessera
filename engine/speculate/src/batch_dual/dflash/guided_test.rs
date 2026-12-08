use super::BatchDFlash;
use crate::spec_len::{CostModel, SpecLen};
use crate::speculate::Drafter;
use tessera_engine::testing::{host_settings, open_target, req};
use tessera_engine::{Penalties, Recipe, Request, Steps};
use tessera_lower::Weight;
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash::{self, TargetSpec};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn run_guided_case(reqs: Vec<Request>) -> (bool, u64) {
    let mut cfg = Config::toy(3, 48);
    (cfg.tied, cfg.stack.steps, cfg.stack.taps) = (false, Steps::Masked, vec![1, 2]);
    let spec = TargetSpec {
        vocab: cfg.stack.vocab,
        hidden: cfg.stack.hidden,
        layers: cfg.stack.layers,
        tied: false,
    };
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 3, 48);
    let (tg, dg) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let tw = weights(&tg, &mut Noise(197));
    let dw: Vec<_> = weights(&dg, &mut Noise(199))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let settings = host_settings();
    let mut te = open_target(&tg, &tw, 48, &settings);
    let mut dr = Drafter::open(dg, 48, 4, 0, &Recipe::default(), &settings).unwrap();
    dr.load(&dw).unwrap();
    let mut batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_spec_len(SpecLen::adaptive(3, CostModel::dual_dflash()));
    for r in reqs {
        batch.submit(r, Box::new(|_| true));
    }
    while batch.step().unwrap() {}
    (
        batch.timing.has_measurements(),
        batch.adaptive.cost_observations(),
    )
}

#[test]
fn guided_records_timing() {
    let p0 = [2u32, 5, 1, 4, 3];
    let p1 = [4u32, 1, 6, 2, 7];
    let pen = Penalties {
        presence: 1.5,
        ..Default::default()
    };

    // Single guided slot populates step timing and batch costs.
    let mut solo = req(&p0, 20);
    (solo.guide, solo.min_tokens) = (pen.guide(&p0), 16);
    let (has_solo, obs_solo) = run_guided_case(vec![solo]);
    assert!(has_solo, "single guided slot must populate StepTiming");
    assert!(obs_solo > 0, "single guided slot must observe step cost");

    // Mixed guided batch populates multi-slot adaptive step costs.
    let mut g0 = req(&p0, 20);
    (g0.guide, g0.min_tokens) = (pen.guide(&p0), 16);
    let (_, obs_mixed) = run_guided_case(vec![g0, req(&p1, 20)]);
    assert!(obs_mixed > 0, "mixed guided batch must observe step cost");
}
