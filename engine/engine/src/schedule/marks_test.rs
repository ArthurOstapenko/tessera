//! Tests for prefix mark saving and restoration.

use crate::testing::{batch_events, collect_ids, float_weights, host_settings, kept_k, req};
use crate::{Batch, Engine, Event, Fair, Recipe, VisualPrompt, VisualSpan};

fn answer(batch: &mut Batch, tokens: Vec<u32>) -> Vec<Event> {
    batch_events(batch, &tokens, 3)
}

/// A shared prefix saved on one slot restores on another.
#[test]
fn marks_restore_prefixes() {
    marks_case(16, 8, 4, true);
}

/// An evicted tail is saved and resumed on another slot.
#[test]
fn marks_keep_tails() {
    let open = small_inkling(2, 32, 47, "");
    let mut engine = open();
    let mut batch = marked(&mut engine, 1 << 30);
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
    let mut batch = marked(&mut engine, 1 << 30);
    answer(&mut batch, talk(0));
    answer(&mut batch, talk(1));
    // Room for exactly one tail.
    let room = batch.marks_held();
    assert!(room > 0);
    let mut engine = open();
    let mut batch = marked(&mut engine, room);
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
        let mut batch = marked(&mut engine, 1 << 30);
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
    let image = || VisualPrompt {
        spans: vec![VisualSpan {
            pos: 4,
            len: 2,
            embed_off: 0,
            grid_h: 1,
            grid_w: 2,
            row_stride: 2,
        }],
        embeddings: vec![0.1; 2 * hidden],
        hidden,
    };
    let head: Vec<u32> = (0..8).map(|i| (i * 7 + 3) % 50 + 1).collect();
    let ask = |tail: [u32; 3]| [&head[..], &tail[..]].concat();
    let mut engine = open();
    let mut batch = marked(&mut engine, 1 << 30);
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

/// The second prompt's mark restores the third on another slot.
fn marks_case(context: u64, shared: u32, grain: u32, short: bool) {
    let open = small_inkling(3, context, 43, &format!("marks:grain={grain}"));
    let head: Vec<u32> = (0..shared).map(|i| (i * 7 + 3) % 50 + 1).collect();
    let ask = |tail: [u32; 3]| [&head[..], &tail[..]].concat();
    let mut engine = open();
    let mut batch = marked(&mut engine, 1 << 30);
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
    assert_eq!(kept_k(&events), Some(shared as usize));
    assert_eq!(collect_ids(&events), fresh(&open, ask([8, 3, 6])));
    // The shorter planned boundary saved too.
    if short {
        let head = [&head[..grain as usize], &[40, 41, 42][..]].concat();
        let events = answer(&mut batch, head.clone());
        assert_eq!(kept_k(&events), Some(grain as usize));
        assert_eq!(collect_ids(&events), fresh(&open, head));
    }
}

/// Small Inkling 2 engines with `seqs` slots of `context` keys.
fn small_inkling(seqs: u64, context: u64, seed: u64, shape: &str) -> impl Fn() -> Engine + use<> {
    use tessera_models::inkling2::{self, Plain};
    let mut c = inkling2::Config::small();
    (c.stack.max_seqs, c.stack.max_context) = (seqs, context);
    let g = inkling2::stepper::<Plain>(&c);
    let w = float_weights(&g, seed);
    let mut recipe = Recipe::default();
    if !shape.is_empty() {
        recipe.shape.parse(shape).unwrap();
    }
    move || {
        let mut e = Engine::open(g.clone(), context as usize, &recipe, &host_settings()).unwrap();
        e.load(&w).unwrap();
        e
    }
}

/// A reusing batch on `engine` with `budget` bytes of marks.
fn marked(engine: &mut Engine, budget: usize) -> Batch<'_> {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    assert!(batch.mark_prefixes(budget));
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
    let open = |g: &crate::Graph, w: &[crate::Tensor], floor: u32| {
        let mut shape = tessera_lower::Knobs::default();
        shape.parse(&format!("kv:snap_floor_mib={floor}")).unwrap();
        let recipe = Recipe {
            shape,
            ..Recipe::default()
        };
        crate::testing::open_engine(g, w, 16, &recipe, &host_settings())
    };
    let g = q4::<Moe>(&Q4::tiny());
    let w = tessera_testkit::weights(&g, &mut tessera_testkit::Noise(3));
    for (floor, saved) in [(0, true), (u32::MAX, false)] {
        let mut e = open(&g, &w, floor);
        let got = [
            e.copy_state(0, 4, true),
            e.copy_state(0, 4, false),
            e.copy_state(0, 2, true),
        ];
        assert_eq!(got.map(Result::unwrap), [saved, saved, true]);
    }
    // Zero-byte snapshots pass under any floor.
    let (g, w) = crate::testing::toy_decoder(4, 64, 5);
    assert!(open(&g, &w, u32::MAX).copy_state(0, 4, true).unwrap());
}
