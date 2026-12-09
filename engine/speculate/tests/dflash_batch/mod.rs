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

/// Runs `lead` on rank 0 with rank 1 following `BatchDFlash`.
fn with_tp_batch<R>(
    toy: &Toy,
    chunk: Option<usize>,
    lead: impl FnOnce(&mut BatchDFlash<'_>) -> R,
) -> R {
    fn setup(batch: BatchDFlash<'_>, chunk: Option<usize>) -> BatchDFlash<'_> {
        match chunk {
            Some(c) => batch.with_prefill_chunk(c),
            None => batch,
        }
    }
    let [[s0, s1], [c0, c1]] = loopback_links();
    let toy_f = toy.clone();
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = toy_f.tp((Box::new(s1), c1));
        let batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
        setup(batch, chunk).follow().unwrap();
    });
    let (mut te, mut dr) = toy.tp((Box::new(s0), c0));
    let out = lead(&mut setup(
        BatchDFlash::new(&mut te, &mut dr).unwrap(),
        chunk,
    ));
    te.dismiss().unwrap();
    follower.join().unwrap();
    out
}

/// Runs `prompts`. Gives steps, first tokens and tokens.
fn stepped(
    batch: &mut BatchDFlash<'_>,
    prompts: &[(&[u32], usize)],
) -> (usize, Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let mut rxs = Vec::new();
    for r in asks(prompts) {
        let (s, rx) = sink();
        batch.submit(r, s);
        rxs.push(rx);
    }
    let take = || ids_of(&Vec::from_iter(rxs.iter().map(|r| r.try_iter().collect())));
    let (mut more, mut steps) = (batch.step().unwrap(), 1);
    let first = take();
    while more {
        (more, steps) = (batch.step().unwrap(), steps + 1);
    }
    let all = first.iter().zip(take()).map(|(a, b)| [&a[..], &b].concat());
    (steps, first.clone(), all.collect())
}
