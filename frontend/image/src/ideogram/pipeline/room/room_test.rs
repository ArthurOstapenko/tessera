use super::{Device, Fit, Free, Rows, corners, escaped, fit_stage, settle};
use crate::http::failure;
use crate::ideogram::pipeline::warm::shaped;
use crate::ideogram::request::check;
use crate::ideogram::request_test::{cat, rules};
use crate::ideogram::vae::{Half, Lru};
use crate::ideogram::vae_test::Sized;
use std::sync::Arc;
use std::time::Duration;
use tessera_engine::ideogram46::{COND_ROWS, Config, IMG_ROWS, step_program};
use tessera_engine::{Model, Recipe, RunError, Settings, sizer};
use tessera_tasks::Error;

/// Admission, unified host growth and the load line agree.
#[test]
fn admits_by_device() {
    let (cells, mib) = (1 << 20, |n: u64| n << 20);
    let per_cell = Fit {
        lo: [0; 2],
        hi: [cells, 0],
        bytes: [0, mib(cells), 0, mib(cells)],
        held: [0; 2],
    };
    let mut device = Device {
        usable: mib(16 << 10),
        stages: vec![Fit::default(); 7],
        vae: [per_cell; 2],
        ..Device::default()
    };
    let mut rows = Rows::new(&[(2048, 1025)], (2048, 2048), 64, [true; 3]);
    rows.vae.push((Half::Encoder, 132, 132));
    let over = device.admit(&rows).unwrap_err();
    assert_eq!(failure(&over).status, 400);
    let msg = "needs 17.0 GiB of device memory, but at most 16.0 GiB is usable";
    assert!(over.to_string().contains(msg), "{over}");
    let line = device.line(2048);
    assert!(line.contains("and up to 1024 reference"), "{line}");
    device.usable = mib(15 << 10);
    let line = device.line(2048);
    assert!(line.contains("not fit 2048x2048 images with 2048 text tokens, 1968x1968 fits"));
    // Unified memory: a 1024x1024 decoder adds host bytes.
    let mut rules = rules();
    device.unified = true;
    rules.device = Some(Arc::new(device));
    assert_eq!(check(&cat(), &rules).unwrap().bytes.device, mib(64 * 64));
}

/// A 100-byte card: weights, two stages' scratch, VAE models.
struct Card {
    lru: Lru<Sized, Sized>,
    scratch: [u64; 2],
    want: [u64; 2],
    other: u64,
}

/// Shortfall, then footprint: the shape of `Ideogram46::shortfall`.
fn room(c: &mut Card) -> Result<[u64; 2], Error> {
    let after = [0, 1].map(|i| c.scratch[i].max(c.want[i]));
    let grow = after[0] + after[1] - c.scratch[0] - c.scratch[1];
    let free = 80 - c.scratch[0] - c.scratch[1] - c.lru.bytes() - c.other;
    Ok([grow.saturating_sub(free), 20 + after[0] + after[1]])
}

/// VAE models go first, then stage scratch, then refusals.
#[test]
fn sheds_then_refuses() {
    let mut lru = Lru::<Sized, Sized>::new(false);
    let budget = lru.budget((Some(100), 0), (100, 0));
    for w in 1..4 {
        lru.get((Half::Decoder, 1, w), budget, |_| Ok(Sized(10)))
            .unwrap();
    }
    let steps: [Free<Card>; 3] = [
        |c, short| {
            c.lru.shed(short, true);
            Ok(())
        },
        |_, _| Ok(()),
        |c, _| {
            c.scratch = [0; 2];
            Ok(())
        },
    ];
    let (scratch, want, other) = ([20, 0], [0, 45], 0);
    let mut card = Card {
        lru,
        scratch,
        want,
        other,
    };
    let limits = (100, Duration::from_secs(3));
    settle(&mut card, room, steps, limits).unwrap();
    assert_eq!((card.lru.bytes(), card.scratch), (10, [20, 0]));
    // An earlier job's scratch makes this one look 110 bytes.
    (card.scratch, card.want) = ([60, 0], [10, 30]);
    settle(&mut card, room, steps, limits).unwrap();
    assert_eq!((card.lru.bytes(), card.scratch), (0, [0, 0]));
    card.other = 50;
    let busy = failure(&settle(&mut card, room, steps, limits).unwrap_err());
    assert_eq!(busy.status, 429);
    assert_eq!(busy.headers, [("Retry-After", "3".to_string())]);
    (card.want, card.other) = ([70, 30], 0);
    let never = settle(&mut card, room, steps, limits).unwrap_err();
    assert_eq!(failure(&never).status, 400);
    let (planned, budget) = (2, 1);
    let over = tessera_engine::Error::Run(RunError::OverBudget { planned, budget });
    let oom = "cuMemAlloc failed: CUDA_ERROR_OUT_OF_MEMORY (2)";
    assert!(escaped(&over.into()) && escaped(&oom.into()) && !escaped(&"bad knob".into()));
}

/// Corner fits never under-estimate a stage's plans.
#[test]
fn fits_bound_plans() {
    let graph = step_program(&Config::small());
    let _sizing = sizer::sizing();
    let mut model = Model::open(graph.clone(), &Recipe::default(), &Settings::default()).unwrap();
    let at = |[c, i]: [u64; 2]| shaped(&graph, &[(COND_ROWS, c), (IMG_ROWS, i)]).unwrap();
    let ends = [[1, 1], [32, 64]];
    let fit = fit_stage(&mut model, ends, 0, &corners(ends).map(at)).unwrap();
    let slack = 2 * sizer::SCRATCH_ROUNDING as u64;
    for rows in [[1, 64], [7, 33], [20, 5], [32, 64]] {
        let [exact, _] = model.bind_bytes(&[(0, &at(rows)[..])]).unwrap();
        assert!(fit.at(rows, slack) >= exact, "{rows:?}");
    }
    assert_eq!(fit.at(ends[1], 0), fit.bytes[3]);
}
