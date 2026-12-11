use crate::testing::{collect_ids, open_engine, req};
use crate::{Batch, Fair, Recipe, Steps};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights_with};
use tessera_trace::Norm;

/// Rejected drafts preserve later draws and stop tokens.
#[test]
fn lookup_rejects_draft() {
    let mut cfg = Config::toy(1, 96);
    cfg.stack.steps = Steps::Scored;
    let graph = stepper::<Norm, Swiglu>(&cfg);
    let weights = weights_with(&graph, &mut Noise(7), |_| (0.0, 0.0));
    for settings in runs() {
        let mut engine = open_engine(&graph, &weights, 96, &Recipe::default(), &settings);
        let device = engine.can_sample_rows();
        let mut run = |prompt: &[u32], depth, stop: &[u32]| {
            let mut batch = Batch::new(&mut engine, Box::new(Fair));
            batch.prompt_lookup(depth);
            let mut request = req(prompt, 24);
            request.sampling.temperature = 1.0;
            request.sampling.seed = Some(81);
            request.stop = stop.to_vec();
            let (tx, rx) = std::sync::mpsc::channel();
            batch.submit(request, Box::new(move |e| tx.send(e).is_ok()));
            while batch.step().unwrap() {}
            (
                collect_ids(&rx.try_iter().collect::<Vec<_>>()),
                batch.lookup_stats(),
            )
        };
        let (want, _) = run(&[3], 0, &[]);
        assert_eq!(want.len(), 24);
        let mut prompt = want.clone();
        prompt[8] = (prompt[8] + 1) % 32;
        let (got, [passes, proposed, reused]) = run(&prompt, 8, &[]);
        assert_eq!(got, want);
        if device {
            assert!(passes > 0 && reused > 0 && reused < proposed);
        }
        let stop = [want[15]];
        assert_eq!(run(&prompt, 0, &stop).0, run(&prompt, 8, &stop).0);
    }
}
