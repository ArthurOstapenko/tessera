use super::api::{EmbedOptions, finish_vec};
use super::embed::{BatchWorker, Embedder, Limits, embed_recipe, pool, use_padded};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, mpsc};
use tessera_bundle::Overrides;
use tessera_engine::{Backend, Compute, Dtype, Lower, Pick, Pins, Recipe, Settings};
use tessera_testkit::cosine_f32;

/// Each eg2 case through the exlr8 release, against eg2cpu.
#[test]
fn eg2_cases() {
    let dir = tessera_testkit::reference("eg2");
    let Some(dir) = dir.filter(|d| d.join("exlr8/tokenizer.json").is_file()) else {
        return eprintln!("no eg2 reference with its exlr8 release: skipped");
    };
    let mut settings = Settings::default();
    // The host takes minutes on the long case.
    settings.backend = tessera_engine::gpu().map_or(settings.backend, Pick::Gpu);
    let (overrides, progress) = (Overrides::default(), Default::default());
    let mut embedder =
        Embedder::open(&dir.join("exlr8"), &settings, &overrides, &progress).unwrap();
    for entry in std::fs::read_dir(dir.join("cases")).unwrap() {
        let case = entry.unwrap().path();
        let ids = std::fs::read_to_string(case.join("tokens.txt")).unwrap();
        let ids: Vec<u32> = ids.split_whitespace().map(|t| t.parse().unwrap()).collect();
        if let Ok(text) = std::fs::read_to_string(case.join("text.txt")) {
            assert_eq!(embedder.tokens(&text).unwrap(), ids, "{case:?}");
        }
        let bytes = std::fs::read(case.join("embedding.f32")).unwrap();
        let want = bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b));
        let got = embedder.embed_ids(&[ids]).unwrap();
        let cos = cosine_f32(&got[0], &want.collect::<Vec<_>>());
        eprintln!("{case:?} on {}: cos {cos:.5}", embedder.device());
        // The golden test's floor for the exlr8 release.
        assert!(cos > 0.98, "{case:?}: cos {cos}");
    }
}

fn limits(seqs: usize, rows: usize, merged: usize) -> Limits {
    Limits { seqs, rows, merged }
}

/// The vector the stub run makes for job `id`.
fn stub_vec(id: u32, o: EmbedOptions) -> Result<Vec<f32>, crate::Error> {
    finish_vec(
        vec![id as f32 + 1.0, 2.0, 3.0, 4.0],
        o.dimensions,
        o.normalize,
    )
}

#[test]
fn coalesces_concurrent_requests() {
    let lim = limits(4, 10, 2);
    let (entered_tx, entered_rx) = mpsc::channel();
    let gate = Arc::new(Barrier::new(2));
    let (batches, max_batch) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (gate_w, batches_w, max_w) = (gate.clone(), batches.clone(), max_batch.clone());
    let (worker, ()) = BatchWorker::<(u32, usize, usize, EmbedOptions), Vec<f32>>::spawn(
        move || Ok((false, (), lim)),
        move |blocked, batch| {
            let rows: usize = batch.iter().map(|x| x.1).sum();
            let merged: usize = batch.iter().map(|x| x.2).sum();
            assert!(batch.len() <= lim.seqs && rows <= lim.rows && merged <= lim.merged);
            batches_w.fetch_add(1, Ordering::SeqCst);
            max_w.fetch_max(batch.len(), Ordering::SeqCst);
            if !std::mem::replace(blocked, true) {
                let _ = entered_tx.send(());
                gate_w.wait();
            }
            batch.iter().map(|&(id, _, _, o)| stub_vec(id, o)).collect()
        },
    )
    .unwrap();
    let worker = Arc::new(worker);
    let w0 = worker.clone();
    let first = std::thread::spawn(move || {
        w0.submit(1, 3, 0, (0, 3, 0, EmbedOptions::default()))
            .unwrap()
    });
    entered_rx.recv().unwrap();
    let handles: Vec<_> = (1u32..8)
        .map(|i| {
            let w = worker.clone();
            let opts = EmbedOptions {
                dimensions: i.is_multiple_of(2).then_some(2),
                normalize: !i.is_multiple_of(3),
            };
            let merged = usize::from((3..=5).contains(&i));
            std::thread::spawn(move || {
                (
                    i,
                    opts,
                    w.submit(1, 3, merged, (i, 3, merged, opts)).unwrap(),
                )
            })
        })
        .collect();
    while worker.pending() < 7 {
        std::thread::yield_now();
    }
    gate.wait();
    let first = first.join().unwrap();
    assert_eq!(first, stub_vec(0, EmbedOptions::default()).unwrap());
    for h in handles {
        let (i, o, got) = h.join().unwrap();
        assert_eq!(got, stub_vec(i, o).unwrap());
    }
    assert!(batches.load(Ordering::SeqCst) <= 4 && max_batch.load(Ordering::SeqCst) == 3);
}

#[test]
fn run_panic_fails_jobs() {
    let open = || Ok(((), (), limits(1, 1, 0)));
    let (worker, ()) = BatchWorker::<u8, u8>::spawn(open, |_, _| panic!("run failed")).unwrap();
    assert!(worker.submit(1, 1, 0, 0).is_err());
}

#[test]
fn pool_keeps_scale() {
    let rows = [3.0, 4.0, 9.0, 9.0, 1.0, 2.0, 3.0, 6.0];
    assert_eq!(pool(&rows, &[1, 2], 2, true), [[3.0, 4.0], [2.0, 4.0]]);
}

#[test]
fn embed_recipe_defaults() {
    let mut lo = Lower::default();
    lo.recipe.shape.set("tiled:band", 64).unwrap();
    let cpu = embed_recipe(&lo, Pins::default(), false);
    assert_eq!(cpu.compute, Compute::Exact);
    assert_eq!(cpu.shape.get("tiled", "band"), Some(64));
    let gpu = embed_recipe(&lo, Pins::default(), true);
    assert!(gpu.compute == Compute::Bf16 && gpu.pins.is_native());
    assert_eq!(gpu.shape.get("tiled", "band"), Some(64));
    use tessera_engine::form::ActDtype::{Auto, Fp16, Int8};
    let sc = |r: &Recipe, n, c| {
        r.shape
            .for_plan(Some(n), c)
            .get("trellis_turned", "a8_scale")
    };
    assert!((gpu.pins.act_dtypes.dense, cpu.pins.act_dtypes.dense) == (Int8, Auto));
    assert_eq!(sc(&gpu, 128, "sm_121"), Some(1));
    assert!(sc(&gpu, 4096, "sm_121").is_none() && sc(&gpu, 128, "sm_120").is_none());
    assert!(sc(&cpu, 128, "sm_121").is_none());
    lo.recipe.pins.act_dtypes.dense = Fp16;
    let pinned = embed_recipe(&lo, Pins::default(), true).pins;
    assert!(pinned.act_dtypes.dense == Fp16);
    let mut exact = Lower::default();
    exact.recipe.dtype = vec![Dtype::parse(":operand=f32").unwrap()];
    let exact = embed_recipe(&exact, Pins::default(), true).compute;
    assert_eq!(exact, Compute::Exact);
    let mut act = Lower::default();
    act.recipe.dtype = vec![Dtype::parse("@activation=f32").unwrap()];
    assert!(!embed_recipe(&act, Pins::default(), true).pins.is_native());
}

#[test]
fn use_padded_backends() {
    let padded = [Backend::Metal, Backend::Cuda, Backend::Rocm].map(|b| use_padded(Some(b)));
    assert!(use_padded(None) && padded == [true; 3] && !use_padded(Some(Backend::Intel)));
}

#[test]
fn worker_keeps_oom() {
    use crate::api::{OverBudget, Refused};
    let (w, ()) = BatchWorker::<u8, u8>::spawn(
        || Ok(((), (), limits(2, 8, 0))),
        |_, b| match b[0] {
            1 => Err(OverBudget("over budget".into()).into()),
            2 => Err(Refused("bad".into(), "input").into()),
            _ => Err("boom".into()),
        },
    )
    .unwrap();
    let kinds = |job| {
        let e = w.submit(1, 1, 0, job).unwrap_err();
        (e.is::<OverBudget>(), e.is::<Refused>())
    };
    assert_eq!(
        [kinds(1), kinds(2), kinds(3)],
        [(true, false), (false, true), (false, false)]
    );
}
