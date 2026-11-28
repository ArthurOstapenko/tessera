use crate::{Batch, Engine, Event, Fair, Recipe, Request, Settings, Weight};
use std::sync::{Arc, Mutex};
use tessera_lower::kept as layout;
use tessera_models::decoder::{Config, Swiglu, stepper};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn dynamic_kv_grows_shrinks() {
    let c = Config::toy(4, 64);
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(19));
    let stored: Vec<Weight> = w.iter().cloned().map(Weight::Floats).collect();
    let prompts: [&[u32]; 4] = [
        &[3, 9, 4, 11, 2, 7, 5, 1, 8, 6, 10, 12, 1, 3, 5, 7, 9, 2],
        &[5, 2, 8, 1, 9, 3, 4, 6, 7, 10, 11, 2, 4, 6, 8, 12, 1, 5],
        &[12, 1, 6, 7, 10, 2, 3, 8, 5, 4, 9, 11, 2, 3, 6, 8, 10, 4],
        &[2, 14, 1, 5, 9, 4, 7, 3, 6, 8, 12, 10, 3, 5, 7, 9, 11, 1],
    ];
    let run_all = |engine: &mut Engine| -> (Vec<Vec<u32>>, usize) {
        let mut batch = Batch::new(engine, Box::new(Fair));
        let mut outs = Vec::new();
        for &p in &prompts {
            let buf = Arc::new(Mutex::new(Vec::new()));
            let out = buf.clone();
            batch.submit(
                Request {
                    tokens: p.to_vec(),
                    max_tokens: 18,
                    ..Request::default()
                },
                Box::new(move |e| {
                    if let Event::Token(id) = e {
                        out.lock().unwrap().push(id);
                    }
                    true
                }),
            );
            outs.push(buf);
        }
        while batch.step().unwrap() {}
        let pool_size = batch.totals().map_or(0, |t| t.pool.size);
        let got = outs
            .into_iter()
            .map(|b| b.lock().unwrap().clone())
            .collect();
        (got, pool_size)
    };

    let settings = Settings::default();
    let recipe = Recipe {
        kept: &layout::PAGED16,
        kept_rows: Some(256),
        ..Recipe::default()
    };
    let mut reference = Engine::open(g.clone(), 64, &recipe, &settings).unwrap();
    reference.load(&stored).unwrap();
    let (want, _) = run_all(&mut reference);

    // Start at 2 pages, growing 2 -> 4 -> 8 -> 16.
    let mut dynamic = Engine::open(g, 64, &recipe, &settings).unwrap();
    dynamic.load(&stored).unwrap();
    dynamic.min_pool_pages = 2;
    dynamic.max_pool_pages = 16;
    assert_eq!(dynamic.resize_kv_pool(2).unwrap(), 2);
    assert!(dynamic.bytes() < reference.bytes());
    let (got, end_pool_size) = run_all(&mut dynamic);
    assert_eq!(got, want, "dynamic KV growth must be bit-exact");
    assert_eq!(end_pool_size, 256);
    let peak_bytes = dynamic.bytes();
    // Idle stateful engines shrink back to minimum pages.
    dynamic.stateful = true;
    let (got2, end_pool_size2) = run_all(&mut dynamic);
    assert_eq!(got2, want, "post-shrink growth must be bit-exact");
    assert_eq!(end_pool_size2, 32);
    assert!(dynamic.bytes() < peak_bytes);
}
