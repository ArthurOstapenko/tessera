//! Tests for prefix mark saving and restoration.

use tessera_engine::testing::{
    batch_events, collect_ids, float_weights, host_settings, kept_k, open_engine, req, small_band,
};
use tessera_engine::{BoundedKvConfig, Engine, Event, Graph, Recipe};
use tessera_engine_batch::{Batch, Fair};
use tessera_rules as _;
use tessera_testkit::{Noise, weights};

fn answer(batch: &mut Batch<'_, Engine>, tokens: Vec<u32>) -> Vec<Event> {
    batch_events(batch, &tokens, 3)
}

/// A shared prefix saved on one slot restores on another.
#[test]
fn marks_restore_prefixes() {
    let open = small_inkling(3, 16, 43, "marks:grain=4");
    let head: Vec<u32> = (0..8).map(|i| (i * 7 + 3) % 50 + 1).collect();
    let ask = |tail: [u32; 3]| [&head[..], &tail[..]].concat();
    let mut engine = open();
    let mut batch = marked(&mut engine, Some(1 << 30));
    answer(&mut batch, ask([4, 9, 2]));
    let (tx, rx) = std::sync::mpsc::channel();
    batch.submit(
        req(&ask([5, 1, 7]), 3),
        Box::new(move |e| tx.send(e).is_ok()),
    );
    // Second answer still decodes while the third starts.
    while !rx.try_iter().any(|e| matches!(e, Event::Token(_))) {
        assert!(batch.step().unwrap());
    }
    let events = answer(&mut batch, ask([8, 3, 6]));
    assert_eq!(kept_k(&events), Some(8));
    assert_eq!(collect_ids(&events), fresh(&open, ask([8, 3, 6])));
    // The shorter planned boundary saved too.
    let head = [&head[..4], &[40, 41, 42][..]].concat();
    let events = answer(&mut batch, head.clone());
    assert_eq!(kept_k(&events), Some(4));
    assert_eq!(collect_ids(&events), fresh(&open, head));
}

/// An evicted tail is saved and resumed on another slot.
#[test]
fn marks_keep_tails() {
    let open = small_inkling(2, 32, 47, "");
    let mut engine = open();
    let mut batch = marked(&mut engine, Some(1 << 30));
    let firsts: Vec<Vec<u32>> = (0..3)
        .map(|k| collect_ids(&answer(&mut batch, talk(k))))
        .collect();
    for (k, first) in firsts.iter().take(2).enumerate() {
        let told = talk(k as u32);
        let more = [&told[..], &first[..], &[9]].concat();
        let events = answer(&mut batch, more.clone());
        assert_eq!(kept_k(&events), Some(told.len() + first.len() - 1));
        assert_eq!(collect_ids(&events), fresh(&open, more));
    }
}

/// Restoring a mark comes before keeping the tail it displaces.
#[test]
fn marks_tight_budget() {
    let open = small_inkling(1, 32, 61, "");
    let mut engine = open();
    let mut batch = marked(&mut engine, Some(1 << 30));
    answer(&mut batch, talk(0));
    answer(&mut batch, talk(1));
    // Room for exactly one tail.
    let room = batch.marks_held();
    assert!(room > 0);
    let mut engine = open();
    let mut batch = marked(&mut engine, Some(room));
    let first = collect_ids(&answer(&mut batch, talk(0)));
    answer(&mut batch, talk(1));
    let more = [&talk(0)[..], &first[..], &[9]].concat();
    let events = answer(&mut batch, more.clone());
    assert_eq!(kept_k(&events), Some(8 + first.len() - 1));
    assert_eq!(collect_ids(&events), fresh(&open, more));
    assert_eq!(batch.marks_held(), room);
}

/// The prompt-end boundary saves even when the answer ends.
#[test]
fn marks_save_last() {
    let open = small_inkling(2, 32, 67, "marks:grain=8");
    let head: Vec<u32> = (0..8).map(|i| (i * 3 + 5) % 50 + 1).collect();
    let held = |most| {
        let mut engine = open();
        let mut batch = marked(&mut engine, Some(1 << 30));
        for most in [1, most] {
            batch.submit(req(&head, most), Box::new(|_| true));
            while batch.step().unwrap() {}
        }
        batch.marks_held()
    };
    assert!(held(1) > 0);
    assert_eq!(held(1), held(3));
}

/// Marks of an image prompt stop before its first span.
#[test]
fn marks_skip_images() {
    let open = small_inkling(1, 32, 59, "marks:grain=4");
    let hidden = tessera_models::inkling2::Config::small().stack.hidden as usize;
    let image = || tessera_engine::testing::image(4, [1, 2], vec![0.1; 2 * hidden]);
    let head: Vec<u32> = (0..8).map(|i| (i * 7 + 3) % 50 + 1).collect();
    let ask = |tail: [u32; 3]| [&head[..], &tail[..]].concat();
    let mut engine = open();
    let mut batch = marked(&mut engine, Some(1 << 30));
    for tail in [[4, 9, 2], [5, 1, 7]] {
        let mut r = req(&ask(tail), 3);
        r.visual = Some(image());
        let (tx, rx) = std::sync::mpsc::channel();
        batch.submit(r, Box::new(move |e| tx.send(e).is_ok()));
        while batch.step().unwrap() {}
        assert!(!collect_ids(&rx.try_iter().collect::<Vec<_>>()).is_empty());
    }
    // Same tokens without the image reuse only the text prefix.
    let text = ask([8, 3, 6]);
    let events = answer(&mut batch, text.clone());
    assert_eq!(kept_k(&events), Some(4));
    assert_eq!(collect_ids(&events), fresh(&open, text));
}

/// Small Inkling 2 engines with `seqs` slots of `context` keys.
fn small_inkling(seqs: u64, context: u64, seed: u64, shape: &str) -> impl Fn() -> Engine + use<> {
    use tessera_models::inkling2::{self, Plain};
    let mut c = inkling2::Config::small();
    (c.stack.max_seqs, c.stack.max_context) = (seqs, context);
    let g = inkling2::stepper::<Plain>(&c);
    opener(g, seed, context as usize, shape)
}

/// Host engines of `g` with knobs `shape`.
fn opener(g: Graph, seed: u64, context: usize, shape: &str) -> impl Fn() -> Engine + use<> {
    let w = weights(&g, &mut Noise(seed));
    let mut recipe = Recipe::default();
    if !shape.is_empty() {
        recipe.shape.parse(shape).unwrap();
    }
    move || open_engine(&g, &w, context, &recipe, &host_settings())
}

/// A reusing batch on `engine`, with `budget` mark bytes.
fn marked(engine: &mut Engine, budget: Option<usize>) -> Batch<'_, Engine> {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    if let Some(budget) = budget {
        assert!(batch.mark_prefixes(budget));
    }
    batch
}

/// Ids answered to `tokens` by a new engine from `open`.
fn fresh(open: &impl Fn() -> Engine, tokens: Vec<u32>) -> Vec<u32> {
    let mut engine = open();
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    collect_ids(&answer(&mut batch, tokens))
}

/// The first prompt of conversation `k`.
fn talk(k: u32) -> Vec<u32> {
    (0..8).map(|i| (i * 5 + k * 11) % 50 + 1).collect()
}

/// Host state snapshots wait for room above the memory floor.
#[test]
fn snap_floor_waits() {
    use tessera_models::qwen4_exp::{Config as Q4, Moe, stepper as q4};
    let floor = |f: u32| format!("kv:snap_floor_mib={f}");
    for (f, saved) in [(0, true), (u32::MAX, false)] {
        let mut e = opener(q4::<Moe>(&Q4::tiny()), 3, 16, &floor(f))();
        let got = [
            e.copy_state(0, 4, true),
            e.copy_state(0, 4, false),
            e.copy_state(0, 2, true),
        ];
        assert_eq!(got.map(Result::unwrap), [saved, saved, true]);
    }
    // Zero-byte snapshots pass under any floor.
    let (g, _) = tessera_engine::testing::toy_decoder(4, 64, 5);
    let mut e = opener(g, 5, 16, &floor(u32::MAX))();
    assert!(e.copy_state(0, 4, true).unwrap());
}

/// Bounded engines of `g`, plain when no config.
fn bounded_open(g: Graph, seed: u64, context: usize) -> impl Fn(Option<BoundedKvConfig>) -> Engine {
    let w = float_weights(&g, seed);
    move |bounded| {
        let (rec, s) = (Recipe::default(), host_settings());
        let mut e = match bounded {
            Some(c) => Engine::open_bounded(g.clone(), context, &rec, &s, c),
            None => Engine::open(g.clone(), context, &rec, &s),
        }
        .unwrap();
        e.load(&w).unwrap();
        e
    }
}

/// The third prompt starts on the band, or cold.
fn band_case(open: &impl Fn(Option<BoundedKvConfig>) -> Engine, marks: bool, hit: Option<bool>) {
    let cfg = small_band();
    let ask = |salt: u32| -> Vec<u32> {
        let at = |i: u32| if i < 100 { i * 7 + 3 } else { (i + 5) * salt };
        (0..320).map(|i| at(i) % 14 + 1).collect()
    };
    let mut engine = open(Some(cfg));
    assert!(engine.bounded_plan().is_some());
    let mut batch = marked(&mut engine, marks.then_some(1 << 30));
    answer(&mut batch, ask(3));
    answer(&mut batch, ask(5));
    let events = answer(&mut batch, ask(7));
    if let Some(hit) = hit {
        assert_eq!(kept_k(&events), hit.then_some(cfg.fixed()));
    }
    assert_eq!(collect_ids(&events), fresh(&|| open(Some(cfg)), ask(7)));
}

/// Sliding-window hybrids reuse the band by mark, else cold.
#[test]
fn bounded_band_marks_swa() {
    use tessera_models::inkling2::{self, Plain};
    let mut c = inkling2::Config::small();
    (c.stack.max_seqs, c.stack.max_context) = (2, 512);
    (c.stack.layers, c.loop_passes) = (2, 1);
    c.global.truncate(2);
    let open = bounded_open(inkling2::stepper::<Plain>(&c), 43, 512);
    band_case(&open, true, Some(true));
    band_case(&open, false, None);
}

/// Recurrent hybrids reuse the band by checkpoint.
#[test]
fn bounded_band_snapshot_recurrent() {
    use tessera_models::qwen4_exp::{Config as Q4, Moe, stepper as q4};
    let mut c = Q4::tiny();
    c.ple = None;
    (c.stack.max_seqs, c.stack.max_context) = (2, 512);
    band_case(&bounded_open(q4::<Moe>(&c), 3, 512), false, Some(true));
}
