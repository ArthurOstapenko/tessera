//! Guided draws on the device against the host.
use tessera_engine::{Allowed, Engine, Fault, Guide, Request, Sampling, Steps};
use tessera_lower::Settings;
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn guided_draws_match() {
    use tessera_engine::{Batch, Event, Fair, Recipe, Weight};

    /// Even ids as a bitmask, or a few fixed ids.
    struct Fixed(Option<usize>);
    impl Guide for Fixed {
        fn allowed(&mut self) -> Result<Allowed, Fault> {
            let Some(words) = self.0 else {
                return Ok(Allowed::Few(vec![3, 10, 17]));
            };
            let mut bits = vec![0u32; words];
            for id in (0..32 * words).step_by(2) {
                bits[id / 32] |= 1u32 << (id % 32);
            }
            Ok(Allowed::from_bits(bits))
        }
        fn accept(&mut self, _: u32) -> Result<(), Fault> {
            Ok(())
        }
    }

    let mut base = Config::toy(3, 32);
    let g_plain = stepper::<Norm, Swiglu>(&base);
    base.stack.steps = Steps::Masked;
    let g_masked = stepper::<Norm, Swiglu>(&base);
    let w: Vec<Weight> = weights(&g_plain, &mut Noise(77))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    // Bits, unguided and few-id rows in one batch.
    let run_with = |g: &tessera_graph::Graph, settings: &Settings| -> Vec<Vec<u32>> {
        let mut eng = Engine::open(g.clone(), 32, &Recipe::default(), settings).unwrap();
        for (i, wi) in w.iter().enumerate() {
            eng.load_weight(i as u32, wi).unwrap();
        }
        let words = eng
            .words()
            .unwrap_or((base.stack.vocab as usize).div_ceil(32));
        let mut batch = Batch::new(&mut eng, Box::new(Fair));
        let mut rxs = Vec::new();
        for (seed, guide) in [(42, Some(Some(words))), (7, None), (9, Some(None))] {
            let req = Request {
                tokens: vec![1, 3, 5, 7],
                max_tokens: 12,
                guide: guide.map(|g| Box::new(Fixed(g)) as Box<dyn Guide>),
                sampling: Sampling {
                    temperature: 0.7,
                    top_p: 0.8,
                    top_k: 20,
                    seed: Some(seed),
                    ..Sampling::default()
                },
                ..Request::default()
            };
            let (tx, rx) = std::sync::mpsc::channel();
            batch.submit(req, Box::new(move |e| tx.send(e).is_ok()));
            rxs.push(rx);
        }
        while batch.step().unwrap() {}
        let ids = |rx: &std::sync::mpsc::Receiver<Event>| -> Vec<u32> {
            let tokens = rx.try_iter().filter_map(|e| match e {
                Event::Token(id) => Some(id),
                _ => None,
            });
            tokens.collect()
        };
        let out: Vec<Vec<u32>> = rxs.iter().map(ids).collect();
        assert!(
            out[0].iter().all(|id| id % 2 == 0),
            "odd id leaked: {out:?}"
        );
        assert!(out[2].iter().all(|id| [3, 10, 17].contains(id)), "{out:?}");
        out
    };

    for s in runs() {
        let host_ids = run_with(&g_plain, &s);
        let dev_ids = run_with(&g_masked, &s);
        assert!(host_ids.iter().all(|ids| ids.len() == 12), "{host_ids:?}");
        assert_eq!(dev_ids, host_ids);
    }
}
