use crate::testing::{collect_ids, open_engine, req};
use crate::{Batch, Engine, Fair, Recipe, Steps};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights_with};
use tessera_trace::Norm;

/// The seeded tokens of one request, then the lookup counts.
fn run(engine: &mut Engine, prompt: &[u32], depth: usize, stop: &[u32]) -> (Vec<u32>, [u64; 3]) {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.prompt_lookup(depth);
    let mut request = req(prompt, 24);
    request.sampling.temperature = 1.0;
    request.sampling.seed = Some(81);
    request.stop = stop.to_vec();
    let (tx, rx) = std::sync::mpsc::channel();
    batch.submit(request, Box::new(move |e| tx.send(e).is_ok()));
    while batch.step().unwrap() {}
    let ids = collect_ids(&rx.try_iter().collect::<Vec<_>>());
    (ids, batch.lookup_stats())
}

/// Rejected drafts preserve later draws and stop tokens.
#[test]
fn lookup_rejects_draft() {
    let mut cfg = Config::toy(1, 96);
    cfg.stack.steps = Steps::Scored;
    let graph = stepper::<Norm, Swiglu>(&cfg);
    let zero = weights_with(&graph, &mut Noise(7), |_| (0.0, 0.0));
    let random = weights_with(&graph, &mut Noise(7), |_| (0.0, 0.5));
    for settings in runs() {
        let mut engine = open_engine(&graph, &zero, 96, &Recipe::default(), &settings);
        let device = engine.can_sample_rows();
        let (want, _) = run(&mut engine, &[3], 0, &[]);
        assert_eq!(want.len(), 24);
        let mut prompt = want.clone();
        prompt[8] = (prompt[8] + 1) % 32;
        let (got, [passes, proposed, reused]) = run(&mut engine, &prompt, 8, &[]);
        assert_eq!(got, want);
        if device {
            assert!(passes > 0 && reused > 0 && reused < proposed);
        }
        let stop = [want[15]];
        let stopped = |e: &mut Engine, depth| run(e, &prompt, depth, &stop).0;
        assert_eq!(stopped(&mut engine, 0), stopped(&mut engine, 8));
        // With real logits, drafts leave the sampled tokens unchanged.
        let mut engine = open_engine(&graph, &random, 96, &Recipe::default(), &settings);
        let (seen, _) = run(&mut engine, &[3], 0, &[]);
        let (drafted, [_, proposed, reused]) = run(&mut engine, &seen, 8, &[]);
        assert_eq!(drafted, run(&mut engine, &seen, 0, &[]).0);
        assert!(!device || (reused > 0 && reused < proposed));
    }
}
