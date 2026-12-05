//! Verifies nested `Worker::spawn` inherits offline check scope.

use tessera_engine::check::{self, CheckConfig};
use tessera_engine::decoder::{Config, stepper};
use tessera_engine::shared::Swiglu;
use tessera_engine::{Backend, Engine, Norm, Pick, Recipe, Settings};
use tessera_tasks::Worker;

fn open_small(settings: &Settings) -> Result<Engine, tessera_tasks::Error> {
    let graph = stepper::<Norm, Swiglu>(&Config::qwen3_small());
    let mut engine = Engine::open(graph, 64, &Recipe::default(), settings)?;
    engine.warm(1, false)?;
    Ok(engine)
}

#[test]
fn forwards_check_scope() {
    let session = check::start("sm_121").unwrap();

    // Unrelated threads stay outside the active check session.
    let outside = std::thread::spawn(|| {
        assert!(check::current_scope().is_none());
        let engine = open_small(&Settings::default()).unwrap();
        assert!(!engine.device().contains("offline check"));
    });
    outside.join().unwrap();

    // Nested forwarding (`spawn_all` -> `Worker::spawn`) captures kernels.
    let scope = check::current_scope().expect("active check scope");
    let device = std::thread::spawn(move || {
        scope.run(|| {
            let gpu = Settings {
                backend: Pick::Gpu(Backend::Cuda),
                ..Settings::default()
            };
            let worker = Worker::spawn(move || open_small(&gpu)).unwrap();
            worker.run(|e| e.device().to_string()).unwrap()
        })
    })
    .join()
    .unwrap();
    assert!(device.contains("offline check"), "{device}");

    let cfg = CheckConfig {
        run_ptxas: false,
        ..CheckConfig::default()
    };
    let report = session.finish(&cfg).unwrap();
    assert!(!report.kernels.is_empty());

    // An unrelated thread alone must leave a fresh session empty.
    let quiet = check::start("sm_121").unwrap();
    std::thread::spawn(|| {
        let _ = open_small(&Settings::default()).unwrap();
    })
    .join()
    .unwrap();
    let empty = quiet.finish(&cfg).unwrap();
    assert!(empty.kernels.is_empty() && !empty.ok());
}

#[test]
fn inflight_batch_coalesce() {
    use std::sync::{Arc, Mutex};
    use tessera_engine::{Batch, Event, Fair, Knobs, LAYOUTS, Request, Weight};
    use tessera_testkit::{Noise, weights};

    let paged16 = LAYOUTS
        .iter()
        .copied()
        .find(|l| l.name() == "paged16")
        .unwrap();
    let g = stepper::<Norm, Swiglu>(&Config::toy(4, 1536));
    let stored: Vec<Weight> = weights(&g, &mut Noise(41))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let mut shape = Knobs::default();
    shape.parse("batch:prefill_rows=512").unwrap();
    let recipe = Recipe {
        kept: paged16,
        kept_rows: Some(4096),
        shape,
        ..Recipe::default()
    };
    let shared: Vec<u32> = (0..1100).map(|i| (i % 15) as u32 + 1).collect();
    let p0 = [shared.as_slice(), &vec![3u32; 100]].concat();
    let p1 = [shared.as_slice(), &vec![9u32; 100]].concat();
    let short = vec![2u32, 4, 6, 8];
    let s = Settings::default();

    let req = |tokens: Vec<u32>, max_tokens| Request {
        tokens,
        max_tokens,
        ..Request::default()
    };

    // Cold baseline tokens without prefix reuse.
    let cold: Vec<Vec<u32>> = [&p0, &p1, &short]
        .iter()
        .map(|p| {
            let mut eng = Engine::open(g.clone(), 1536, &recipe, &s).unwrap();
            eng.load(&stored).unwrap();
            let mut b = Batch::new(&mut eng, Box::new(Fair));
            let out = Arc::new(Mutex::new(Vec::new()));
            let o = out.clone();
            b.submit(
                req((*p).clone(), 3),
                Box::new(move |e| {
                    if let Event::Token(id) = e {
                        o.lock().unwrap().push(id);
                    }
                    true
                }),
            );
            while b.step().unwrap() {}
            out.lock().unwrap().clone()
        })
        .collect();

    // Simultaneous cold burst with unrelated short request behind follower.
    let mut eng = Engine::open(g.clone(), 1536, &recipe, &s).unwrap();
    eng.load(&stored).unwrap();
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let kepts = Arc::new(Mutex::new([0usize; 3]));
    let toks = Arc::new(Mutex::new([Vec::new(), Vec::new(), Vec::new()]));
    for (i, p) in [&p0, &p1, &short].iter().enumerate() {
        let (k, t) = (kepts.clone(), toks.clone());
        batch.submit(
            req((*p).clone(), 3),
            Box::new(move |e| {
                match e {
                    Event::Kept(n) => k.lock().unwrap()[i] = n,
                    Event::Token(id) => t.lock().unwrap()[i].push(id),
                    _ => {}
                }
                true
            }),
        );
    }
    // Step 1 admits leader and short, holding follower.
    assert!(batch.step().unwrap());
    assert!(!toks.lock().unwrap()[2].is_empty());
    assert_eq!(kepts.lock().unwrap()[1], 0);
    while batch.step().unwrap() {}
    assert_eq!(kepts.lock().unwrap()[1], 1088);
    assert_eq!(toks.lock().unwrap().to_vec(), cold);

    // Pre-cut leader preemption unblocks held follower cleanly.
    let mut tight = recipe.clone();
    tight.kept_rows = Some(1344);
    let mut eng = Engine::open(g.clone(), 1536, &tight, &s).unwrap();
    eng.load(&stored).unwrap();
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let got_pre = Arc::new(Mutex::new(Vec::new()));
    let gp = got_pre.clone();
    batch.submit(req(p0.clone(), 3), Box::new(|_| true));
    batch.submit(
        req(p1.clone(), 3),
        Box::new(move |e| {
            if let Event::Token(id) = e {
                gp.lock().unwrap().push(id);
            }
            true
        }),
    );
    batch.submit(req(vec![7u32; 700], 1), Box::new(|_| true));
    while batch.step().unwrap() {}
    assert_eq!(*got_pre.lock().unwrap(), cold[1]);

    // Leader abort unblocks held follower cleanly.
    let mut eng = Engine::open(g, 1536, &recipe, &s).unwrap();
    eng.load(&stored).unwrap();
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let got = Arc::new(Mutex::new(Vec::new()));
    let g1 = got.clone();
    batch.submit(req(p0, 4), Box::new(|e| !matches!(e, Event::Token(_))));
    batch.submit(
        req(p1, 3),
        Box::new(move |e| {
            if let Event::Token(id) = e {
                g1.lock().unwrap().push(id);
            }
            true
        }),
    );
    while batch.step().unwrap() {}
    assert_eq!(*got.lock().unwrap(), cold[1]);
}

#[test]
fn inflight_mtp_coalesce() {
    use tessera_engine::qwen4_exp::{
        Config as QCfg, DenseMlp, mtp_config, mtp_stepper, mtp_tap_layer, stepper as qstepper,
    };
    use tessera_engine::testing::{collect_ids, gen_ids};
    use tessera_engine::{BatchMtp, Event, LAYOUTS, MtpDrafter, Request, Weight};
    use tessera_testkit::{Noise, weights};

    let paged16 = LAYOUTS
        .iter()
        .copied()
        .find(|l| l.name() == "paged16")
        .unwrap();
    let mut c = QCfg::dense_tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, 1536);
    c.stack.taps = vec![mtp_tap_layer(&c)];
    let tg = qstepper::<DenseMlp>(&c);
    let mg = mtp_stepper::<DenseMlp>(&mtp_config(&c));
    let st: Vec<Weight> = weights(&tg, &mut Noise(53))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let sm: Vec<Weight> = weights(&mg, &mut Noise(59))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let recipe = Recipe {
        kept: paged16,
        kept_rows: Some(4096),
        ..Recipe::default()
    };
    // Exact page multiple 1104 backs off to 1088 for drop=1.
    let shared: Vec<u32> = (0..1104).map(|i| (i % 7) as u32 + 1).collect();
    let p0 = [shared.as_slice(), &vec![2u32; 96]].concat();
    let p1 = [shared.as_slice(), &vec![6u32; 96]].concat();
    let short = vec![2u32, 4, 6, 1];
    let s = Settings::default();

    let mut want = Vec::new();
    for p in [&p0, &p1, &short] {
        let mut eng = Engine::open(tg.clone(), 1536, &recipe, &s).unwrap();
        eng.load(&st).unwrap();
        let r = Request {
            tokens: p.clone(),
            max_tokens: 4,
            ..Request::default()
        };
        want.push(gen_ids(&mut eng, r));
    }

    let mut eng = Engine::open(tg, 1536, &recipe, &s).unwrap();
    eng.load(&st).unwrap();
    let mut mtp = MtpDrafter::open(mg, 1536, &recipe, &s).unwrap();
    mtp.load(&sm).unwrap();
    let mut batch = BatchMtp::new(&mut eng, &mut mtp, 2)
        .unwrap()
        .with_prefill_chunk(512);
    batch.reuse();

    let rxs: Vec<_> = [&p0, &p1, &short]
        .iter()
        .map(|p| {
            let (tx, rx) = std::sync::mpsc::channel();
            let r = Request {
                tokens: (*p).clone(),
                max_tokens: 4,
                ..Request::default()
            };
            batch.submit(r, Box::new(move |ev| tx.send(ev).is_ok()));
            rx
        })
        .collect();
    assert!(batch.step().unwrap());
    let mut short_first = false;
    let mut evs: Vec<Vec<Event>> = vec![Vec::new(); 3];
    while batch.step().unwrap() {
        for (i, rx) in rxs.iter().enumerate() {
            evs[i].extend(rx.try_iter());
        }
        if evs[2].iter().any(|e| matches!(e, Event::Done(_)))
            && !evs[1].iter().any(|e| matches!(e, Event::Done(_)))
        {
            short_first = true;
        }
    }
    for (i, rx) in rxs.iter().enumerate() {
        evs[i].extend(rx.try_iter());
    }
    assert!(short_first);
    let kept1 = evs[1].iter().find_map(|e| match *e {
        Event::Kept(n) => Some(n),
        _ => None,
    });
    assert_eq!(kept1, Some(1088));
    let got: Vec<Vec<u32>> = evs.iter().map(|e| collect_ids(e)).collect();
    assert_eq!(got, want);
}
