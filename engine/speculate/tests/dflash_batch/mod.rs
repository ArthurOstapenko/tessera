//! Helpers for multi-slot DFlash batching tests.

mod batch_test;

use super::*;

fn paged_recipe(paged: bool) -> Recipe {
    let mut recipe = Recipe::default();
    if paged {
        recipe.kept = &tessera_lower::kept::PAGED16;
    }
    recipe
}

/// Runs `f` on a knobbed paged batch with `shape` flags.
fn shaped<R>(toy: &Toy, shape: &[&str], f: impl FnOnce(BatchDFlash<'_>) -> R) -> R {
    let mut recipe = paged_recipe(true);
    for flag in shape {
        recipe.shape.parse(flag).unwrap();
    }
    let (mut te, mut dr) = (toy.engine(&recipe), toy.drafter());
    let knob = te.knob_reader();
    f(BatchDFlash::new(&mut te, &mut dr).unwrap().with_knobs(knob))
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

/// Runs `r`. Gives kept rows and steps.
fn kept_steps(batch: &mut BatchDFlash<'_>, r: Request) -> (usize, usize) {
    let (s, rx) = sink();
    batch.submit(r, s);
    let mut steps = 0;
    while batch.step().unwrap() {
        steps += 1;
    }
    (kept_count(&rx.try_iter().collect::<Vec<_>>()), steps)
}

/// A `BatchDFlash` over one rank's pair.
fn tp_batch(r: &mut (Engine, Drafter), chunk: Option<usize>) -> BatchDFlash<'_> {
    let batch = BatchDFlash::new(&mut r.0, &mut r.1).unwrap();
    match chunk {
        Some(c) => batch.with_prefill_chunk(c),
        None => batch,
    }
}

/// Runs `lead` on rank 0 with rank 1 following `BatchDFlash`.
fn with_tp_batch<R>(
    toy: &Toy,
    chunk: Option<usize>,
    lead: impl FnOnce(&mut BatchDFlash<'_>) -> R,
) -> R {
    let open = |_, s: Sockets, c: Sockets| toy.tp((Box::new(s), c));
    let lead = |r: &mut (Engine, Drafter)| {
        let out = lead(&mut tp_batch(r, chunk));
        r.0.dismiss().unwrap();
        out
    };
    ranks(open, lead, |r| tp_batch(r, chunk).follow().unwrap()).0
}

/// Runs `prompts`. Gives steps, first tokens and tokens.
fn stepped(
    batch: &mut BatchDFlash<'_>,
    prompts: &[(&[u32], usize)],
) -> (usize, Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let rxs = submit_all(batch, asks(prompts));
    let take = || ids_of(&Vec::from_iter(rxs.iter().map(|r| r.try_iter().collect())));
    let (mut more, mut steps) = (batch.step().unwrap(), 1);
    let first = take();
    while more {
        (more, steps) = (batch.step().unwrap(), steps + 1);
    }
    let all = first.iter().zip(take()).map(|(a, b)| [&a[..], &b].concat());
    (steps, first.clone(), all.collect())
}
