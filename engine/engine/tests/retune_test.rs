//! Recipe retuning and live prefix coalescing tests.

use std::sync::{Arc, Mutex};
use tessera_engine::kv::KvConfig;
use tessera_engine::qwen4_exp::{
    Config as QCfg, DenseMlp, mtp_config, mtp_stepper, mtp_tap_layer, stepper as qstepper,
};
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, open_engine, req, row, run_reuse, toy_decoder,
};
use tessera_engine::{Batch, BatchMtp, Engine, Event, Fair, Knobs, MtpDrafter, Request, Row};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Dtype, Pins, Recipe, Settings, kept};
use tessera_run_device::testing::runs;

#[test]
fn retune_rejects_incompatible() {
    let (graph, w) = toy_decoder(1, 16, 67);
    let base = Recipe {
        pins: Pins::all(F32_FORM),
        ..Recipe::default()
    };
    let bad_weights = Recipe {
        pins: Pins {
            weights: BF16_FORM,
            ..Pins::all(F32_FORM)
        },
        ..base.clone()
    };
    let bad_kept = Recipe {
        dtype: vec![Dtype::parse("@kept=bf16").unwrap()],
        ..base.clone()
    };
    let bad_layout = Recipe {
        kept: Engine::paged_layout(),
        ..base.clone()
    };
    let mut bad_mixed = base.clone();
    bad_mixed.pins.mixed.insert("w0".into(), vec![2, 4]);
    for settings in runs() {
        let mut engine = open_engine(&graph, &w, 16, &base, &settings);
        let want = gen_ids(&mut engine, req(&[3, 9, 4], 5));
        for bad in [&bad_weights, &bad_kept, &bad_layout, &bad_mixed] {
            assert!(!engine.retune(bad).unwrap());
        }
        assert_eq!(gen_ids(&mut engine, req(&[3, 9, 4], 5)), want);
    }
}

fn step_both(engine: &mut Engine) -> Vec<f32> {
    let seq0: Vec<Row> = [1, 2, 3, 4]
        .iter()
        .enumerate()
        .map(|(i, &t)| row(0, t, i as u32))
        .collect();
    let seq1: Vec<Row> = [9, 8, 7, 6]
        .iter()
        .enumerate()
        .map(|(i, &t)| row(1, t, i as u32))
        .collect();
    let _ = engine.step(&seq0).unwrap();
    let _ = engine.step(&seq1).unwrap();
    engine.last_logits(&[row(0, 5, 4), row(1, 5, 4)]).unwrap().0
}

fn alias_slots(engine: &mut Engine, prefix: &[u32]) {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    let submit = |batch: &mut Batch<'_>, tokens: Vec<u32>| {
        batch.submit(
            Request {
                tokens,
                max_tokens: 2,
                ..Request::default()
            },
            Box::new(|_| true),
        );
    };
    submit(&mut batch, [prefix, &[1, 2]].concat());
    while batch.step().unwrap() {}
    submit(&mut batch, [prefix, &[3, 4]].concat());
    submit(&mut batch, [prefix, &[5, 6]].concat());
    while batch.step().unwrap() {}
}

#[test]
fn retune_resets_prefix() {
    let (g, w) = toy_decoder(2, 64, 67);
    let base = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let bf16 = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let prompt: Vec<u32> = (0..35).map(|i| 1 + i % 7).collect();
    let prefix: Vec<u32> = (0..16).map(|i| 1 + i % 7).collect();
    for settings in runs() {
        let mut engine = open_engine(&g, &w, 64, &base, &settings);
        // Alias physical page 0 across slots 0 and 1.
        alias_slots(&mut engine, &prefix);
        let mut clean_base = open_engine(&g, &w, 64, &base, &settings);
        assert_ne!(step_both(&mut engine), step_both(&mut clean_base));
        assert!(engine.retune(&bf16).unwrap());
        // Direct step proves retune unaliased lanes without Batch::new.
        let mut clean = open_engine(&g, &w, 64, &bf16, &settings);
        assert_eq!(step_both(&mut engine), step_both(&mut clean));

        let exact_toks = run_reuse(&mut open_engine(&g, &w, 64, &base, &settings), &prompt, 3);
        assert!(engine.retune(&base).unwrap());
        assert_eq!(run_reuse(&mut engine, &prompt, 3), exact_toks);

        // Attached disk KV falls back to full reload.
        engine
            .set_kv_store(&KvConfig::parse("ram:,size=16M;ram:,size=16M").unwrap())
            .unwrap();
        assert!(!engine.retune(&bf16).unwrap());
        assert_eq!(run_reuse(&mut engine, &prompt, 3), exact_toks);
    }
}

#[test]
fn inflight_batch_coalesce() {
    let (g, w) = toy_decoder(4, 128, 41);
    let mut shape = Knobs::default();
    shape.parse("batch:prefill_rows=32").unwrap();
    shape.parse("coalesce:min_prefix=32").unwrap();
    let recipe = Recipe {
        kept: &kept::PAGED16,
        kept_rows: Some(256),
        shape,
        ..Recipe::default()
    };
    let shared: Vec<u32> = (0..52).map(|i| (i % 15) as u32 + 1).collect();
    let p0 = [shared.as_slice(), &[3u32; 12]].concat();
    let p1 = [shared.as_slice(), &[9u32; 12]].concat();
    let short = vec![2u32, 4, 6, 8];
    let s = Settings::default();

    // Cold baseline tokens without prefix reuse.
    let cold: Vec<Vec<u32>> = [&p0, &p1, &short]
        .iter()
        .map(|p| {
            let mut eng = open_engine(&g, &w, 128, &recipe, &s);
            let mut b = Batch::new(&mut eng, Box::new(Fair));
            let out = Arc::new(Mutex::new(Vec::new()));
            let o = out.clone();
            b.submit(
                req(p, 3),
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
    let mut eng = open_engine(&g, &w, 128, &recipe, &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let kepts = Arc::new(Mutex::new([0usize; 3]));
    let toks = Arc::new(Mutex::new([Vec::new(), Vec::new(), Vec::new()]));
    for (i, p) in [&p0, &p1, &short].iter().enumerate() {
        let (k, t) = (kepts.clone(), toks.clone());
        batch.submit(
            req(p, 3),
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
    assert_eq!(kepts.lock().unwrap()[1], 48);
    assert_eq!(toks.lock().unwrap().to_vec(), cold);

    // Pre-cut leader preemption unblocks held follower cleanly.
    let mut tight = recipe.clone();
    tight.shape.parse("batch:rows=80").unwrap();
    tight.kept_rows = Some(128);
    let mut eng = open_engine(&g, &w, 128, &tight, &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let got_pre = Arc::new(Mutex::new(Vec::new()));
    let dec_done = Arc::new(Mutex::new(false));
    let pre_kept = Arc::new(Mutex::new(0usize));
    let (gp, dd, pk) = (got_pre.clone(), dec_done.clone(), pre_kept.clone());
    batch.submit(
        req(&[7u32; 64], 2),
        Box::new(move |e| {
            if matches!(e, Event::Done(_)) {
                *dd.lock().unwrap() = true;
            }
            true
        }),
    );
    batch.submit(req(&p0, 3), Box::new(|_| true));
    batch.submit(
        req(&p1, 3),
        Box::new(move |e| {
            match e {
                Event::Kept(n) => *pk.lock().unwrap() = n,
                Event::Token(id) => gp.lock().unwrap().push(id),
                _ => {}
            }
            true
        }),
    );
    // Step 2 preempts p0 before the cut.
    assert!(batch.step().unwrap());
    assert!(batch.step().unwrap());
    assert!(*dec_done.lock().unwrap());
    assert_eq!(batch.running(), 1);
    assert_eq!(batch.totals().unwrap().pool.live_runs, 0);
    assert_eq!(*pre_kept.lock().unwrap(), 0);
    while batch.step().unwrap() {}
    assert_eq!(*got_pre.lock().unwrap(), cold[1]);

    // Context retirement re-admits a queued follower.
    let mut ctx_tight = recipe.clone();
    ctx_tight.shape.parse("batch:rows=32").unwrap();
    ctx_tight.kept_rows = Some(128);
    let mut eng = open_engine(&g, &w, 128, &ctx_tight, &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let full0: Vec<u32> = (0..128).map(|i| (i % 15) as u32 + 1).collect();
    let mut full1 = full0.clone();
    full1[100] = 16;
    let ctx_done = Arc::new(Mutex::new(false));
    let cd = ctx_done.clone();
    batch.submit(req(&full0, 2), Box::new(|_| true));
    batch.submit(
        req(&full1, 2),
        Box::new(move |e| {
            if matches!(e, Event::Done(_)) {
                *cd.lock().unwrap() = true;
            }
            true
        }),
    );
    while batch.step().unwrap() {}
    assert!(*ctx_done.lock().unwrap());

    // Leader abort unblocks held follower cleanly.
    let mut eng = open_engine(&g, &w, 128, &recipe, &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let got = Arc::new(Mutex::new(Vec::new()));
    let g1 = got.clone();
    batch.submit(req(&p0, 4), Box::new(|e| !matches!(e, Event::Token(_))));
    batch.submit(
        req(&p1, 3),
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
    let mut c = QCfg::dense_tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, 128);
    c.stack.taps = vec![mtp_tap_layer(&c)];
    let tg = qstepper::<DenseMlp>(&c);
    let mg = mtp_stepper::<DenseMlp>(&mtp_config(&c));
    let st = float_weights(&tg, 53);
    let sm = float_weights(&mg, 59);
    let mut shape = Knobs::default();
    shape.parse("coalesce:min_prefix=32").unwrap();
    let recipe = Recipe {
        kept: &kept::PAGED16,
        kept_rows: Some(256),
        shape,
        ..Recipe::default()
    };
    // Exact page multiple 64 backs off to 48 for drop=1.
    let shared: Vec<u32> = (0..64).map(|i| (i % 7) as u32 + 1).collect();
    let p0 = [shared.as_slice(), &[2u32; 16]].concat();
    let p1 = [shared.as_slice(), &[6u32; 16]].concat();
    let short = vec![2u32, 4, 6, 1];
    let s = Settings::default();

    let mut want = Vec::new();
    for p in [&p0, &p1, &short] {
        let mut eng = Engine::open(tg.clone(), 128, &recipe, &s).unwrap();
        eng.load(&st).unwrap();
        want.push(gen_ids(&mut eng, req(p, 4)));
    }

    let mut eng = Engine::open(tg, 128, &recipe, &s).unwrap();
    eng.load(&st).unwrap();
    let mut mtp = MtpDrafter::open(mg, 128, &recipe, &s).unwrap();
    mtp.load(&sm).unwrap();
    let knob = eng.knob_reader();
    let mut batch = BatchMtp::new(&mut eng, &mut mtp, 2)
        .unwrap()
        .with_knobs(knob)
        .with_admit_headroom(64)
        .with_prefill_chunk(32);
    batch.reuse();

    let rxs: Vec<_> = [&p0, &p1, &short]
        .iter()
        .map(|p| {
            let (tx, rx) = std::sync::mpsc::channel();
            batch.submit(req(p, 4), Box::new(move |ev| tx.send(ev).is_ok()));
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
    assert_eq!(kept1, Some(48));
    let got: Vec<Vec<u32>> = evs.iter().map(|e| collect_ids(e)).collect();
    assert_eq!(got, want);
}
