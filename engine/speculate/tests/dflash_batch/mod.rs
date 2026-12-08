//! Helpers for multi-slot DFlash batching tests.

mod batch_test;

use super::*;
use tessera_speculate::BatchDFlash;

fn toy_pair(ctx: usize, window: Option<u64>) -> (Graph, Graph) {
    let mut cfg = Config::toy(2, ctx as u64);
    cfg.tied = false;
    cfg.stack.taps = vec![1, 2];
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 2, ctx as u64);
    d_cfg.sliding_window = window;
    (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    )
}

fn paged_recipe(paged: bool) -> Recipe {
    let mut recipe = Recipe::default();
    if paged {
        recipe.kept = &tessera_lower::kept::PAGED16;
    }
    recipe
}

fn run_solo_refs(
    t_graph: &Graph,
    d_graph: &Graph,
    tw: &[Tensor],
    dw: &[Tensor],
    ctx: usize,
    settings: &Settings,
    prompts: &[(&[u32], usize)],
) -> Vec<Vec<u32>> {
    let mut te = open_target(t_graph, tw, ctx, settings);
    let mut dr = open_drafter(d_graph, dw, ctx, 4, 0, settings);
    let mut solo = Speculate::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(3);
    prompts
        .iter()
        .map(|&(p, max)| collect_ids(&spec_events(|e| solo.generate(req(p, max), e)).0))
        .collect()
}

fn run_reuse_seq(
    batch: &mut BatchDFlash<'_>,
    prompts: &[(&[u32], usize)],
) -> (Vec<Vec<u32>>, Vec<usize>) {
    let got = run_each(batch, asks(prompts));
    (
        ids_of(&got),
        got.iter().map(|evs| kept_count(evs)).collect(),
    )
}

/// Runs `lead` on rank 0 with rank 1 following `BatchDFlash`.
fn with_tp_batch<R>(
    (t_graph, d_graph): (&Graph, &Graph),
    ctx: usize,
    seeds: (u64, u64),
    chunk: Option<usize>,
    lead: impl FnOnce(&mut BatchDFlash<'_>) -> R,
) -> R {
    fn setup(batch: BatchDFlash<'_>, chunk: Option<usize>) -> BatchDFlash<'_> {
        match chunk {
            Some(c) => batch.with_prefill_chunk(c),
            None => batch,
        }
    }
    let settings = host_settings();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, s_f) = (t_graph.clone(), d_graph.clone(), settings.clone());
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = open_tp_dflash(
            (&tg_f, seeds.0),
            (&dg_f, seeds.1),
            ctx,
            false,
            &s_f,
            (Box::new(s1), c1),
        );
        let batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
        setup(batch, chunk).follow().unwrap();
    });
    let (mut te, mut dr) = open_tp_dflash(
        (t_graph, seeds.0),
        (d_graph, seeds.1),
        ctx,
        false,
        &settings,
        (Box::new(s0), c0),
    );
    let out = lead(&mut setup(
        BatchDFlash::new(&mut te, &mut dr).unwrap(),
        chunk,
    ));
    te.dismiss().unwrap();
    follower.join().unwrap();
    out
}

/// Runs `prompts` on `batch`. Gives its steps and tokens.
fn stepped(batch: &mut BatchDFlash<'_>, prompts: &[(&[u32], usize)]) -> (usize, Vec<Vec<u32>>) {
    let mut rxs = Vec::new();
    for r in asks(prompts) {
        let (s, rx) = sink();
        batch.submit(r, s);
        rxs.push(rx);
    }
    let mut steps = 1;
    while batch.step().unwrap() {
        steps += 1;
    }
    let ids = rxs.iter().map(|r| r.try_iter().collect::<Vec<_>>());
    (steps, ids_of(&ids.collect::<Vec<_>>()))
}
