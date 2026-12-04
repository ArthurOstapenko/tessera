//! Sampling, guides and logit edits.

use tessera_engine::testing::{gen_ids, host_settings, open_target, req, zero_last};
use tessera_engine::{Allowed, Edit, Engine, Fault, Guide, Penalties, Request, Sampling, Steps};
use tessera_lower::Settings;
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn request(sampling: Sampling, guide: Option<Box<dyn Guide>>) -> Request {
    Request {
        sampling,
        guide,
        ..req(&[3, 9, 4], 6)
    }
}

fn engine() -> Engine {
    engine_on(Steps::Plain, &Settings::default())
}

fn engine_on(steps: Steps, settings: &Settings) -> Engine {
    let mut c = Config::toy(2, 16);
    c.stack.steps = steps;
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(41));
    open_target(&g, &w, 16, settings)
}

/// Allows any token and makes fixed edits.
struct Edits(Vec<Edit>);

impl Guide for Edits {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        Ok(())
    }

    fn edits(&mut self) -> Vec<Edit> {
        self.0.clone()
    }
}

#[test]
fn sampling_respects_seed() {
    let mut engine = engine();
    let sampling = |seed| Sampling {
        temperature: 0.9,
        top_p: 0.95,
        top_k: 4,
        min_p: 0.05,
        seed: Some(seed),
    };
    let a = gen_ids(&mut engine, request(sampling(42), None));
    let b = gen_ids(&mut engine, request(sampling(42), None));
    assert_eq!(a.len(), 6);
    assert_eq!(a, b);
}

#[test]
fn edits_steer_greedy() {
    let mut engine = engine();
    let greedy = Sampling::default();
    let plain = gen_ids(&mut engine, request(greedy, None));
    let none = Some(Box::new(Edits(Vec::new())) as Box<dyn Guide>);
    assert_eq!(gen_ids(&mut engine, request(greedy, none)), plain);
    let ban = Edit {
        id: plain[0],
        add: -1e9,
        rep: 1.0,
    };
    let banned = gen_ids(
        &mut engine,
        request(greedy, Some(Box::new(Edits(vec![ban])))),
    );
    assert!(!banned.contains(&plain[0]), "{banned:?}");
    let once = Penalties {
        presence: 1e9,
        ..Penalties::default()
    };
    let mut fresh = gen_ids(&mut engine, request(greedy, once.guide(&[])));
    fresh.sort_unstable();
    fresh.dedup();
    assert_eq!(fresh.len(), 6);
}

/// Allows a fixed set and edits fixed ids.
fn add(id: u32, add: f32, rep: f32) -> Edit {
    Edit { id, add, rep }
}

#[test]
fn device_edits_match_host() {
    let greedy = Sampling::default();
    for s in runs() {
        let (mut host, mut device) = (engine_on(Steps::Plain, &s), engine_on(Steps::Masked, &s));
        let plain = gen_ids(&mut host, request(greedy, None));
        let mut ids = plain.clone();
        ids.sort_unstable();
        ids.dedup();
        // Unsorted, with each id twice.
        let each = ids
            .iter()
            .rev()
            .flat_map(|&id| [add(id, -0.5, 1.5), add(id, 0.25, 1.2)]);
        let edits: Vec<Edit> = each.collect();
        let guide = || Some(Box::new(Edits(edits.clone())) as Box<dyn Guide>);
        let want = gen_ids(&mut host, request(greedy, guide()));
        assert_ne!(want, plain);
        assert_eq!(gen_ids(&mut device, request(greedy, guide())), want);
    }
}

/// A prefill report covers one step, within the context.
#[test]
fn prefill_report_fits_context() {
    let mut e = engine();
    let most = e.chunk(None);
    assert_eq!(e.chunk(Some(2)), 2);
    assert_eq!(e.chunk(Some(usize::MAX)), most);
    let r = e.prefill_report(usize::MAX).unwrap();
    assert!(r.label.starts_with("prefill rows="), "{}", r.label);
    assert!(r.total_ops > 0);
    e.warm(4, true).unwrap();
    e.warm(1, false).unwrap();
    e.warm(2, false).unwrap();
}

#[test]
fn min_tokens_holds() {
    let settings = host_settings();
    for steps in [Steps::Plain, Steps::Masked] {
        let mut cfg = Config::toy(1, 16);
        cfg.stack.steps = steps;
        let g = stepper::<Norm, Swiglu>(&cfg);
        let mut w = weights(&g, &mut Noise(19));
        // Zero output head so greedy argmax picks stop token 0.
        zero_last(&mut w);
        let mut engine = open_target(&g, &w, 16, &settings);
        let mut run = |min_tokens| {
            gen_ids(
                &mut engine,
                Request {
                    min_tokens,
                    stop: vec![0],
                    ..req(&[2, 3], 4)
                },
            )
        };
        assert!(run(0).is_empty(), "steps={steps:?}");
        let held = run(3);
        assert_eq!(held.len(), 3, "steps={steps:?}");
        assert!(held.iter().all(|&id| id != 0), "steps={steps:?}");
    }
}
