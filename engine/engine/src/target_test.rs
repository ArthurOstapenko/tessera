//! Unit tests for ranked speculative plan selection.

use crate::target::{can_queue_commit, decide_plan};
use crate::{Engine, Error, Hooks, Place, Recipe, Row};
use std::time::Duration;
use tessera_engine_comm::Sockets;
use tessera_graph::{Graph, Parts, Role};
use tessera_lower::{Cache, Cluster, Error as Le, Scoped, Settings, Wants, Weight};
use tessera_models::{mla, mtp};
use tessera_run::Error as Re;
use tessera_testkit::{Noise, tcp_pair, tcp_timeouts, weights};

type P = Result<usize, Error>;
fn socks() -> [Sockets; 2] {
    let (a, b) = tcp_pair().unwrap();
    tcp_timeouts(&a, Duration::from_secs(5)).unwrap();
    tcp_timeouts(&b, Duration::from_secs(5)).unwrap();
    let s0 = Sockets::over(0, vec![None, Some(a)]).unwrap();
    let s1 = Sockets::over(1, vec![Some(b), None]).unwrap();
    [s0, s1]
}
fn vote(r0: (P, P), r1: (P, P)) -> (Result<bool, Error>, Result<bool, Error>) {
    let [mut c0, mut c1] = socks();
    let t = std::thread::spawn(move || decide_plan(Some(&mut c1), r1.0, r1.1));
    (decide_plan(Some(&mut c0), r0.0, r0.1), t.join().unwrap())
}

#[test]
fn ranked_plan_votes() {
    let u = || Err(Error::Lower(Le::Unbound));
    let is_u = |r: Result<bool, Error>| matches!(r, Err(Error::Lower(Le::Unbound)));
    let is_d = |r: Result<bool, Error>| matches!(r, Err(Error::Run(Re::OutputsDisagree)));
    for (r0, r1, w) in [
        ((Ok(10), Ok(15)), (Ok(10), u()), false),
        ((Ok(10), Ok(15)), (u(), Ok(15)), true),
        ((Ok(20), Ok(15)), (Ok(10), u()), false),
        ((Ok(10), Ok(15)), (Ok(20), Ok(15)), true),
    ] {
        let (a, b) = vote(r0, r1);
        assert_eq!((a.unwrap(), b.unwrap()), (w, w));
    }
    let (a, b) = vote((Ok(10), u()), (u(), Ok(15)));
    assert!(is_u(a) && is_u(b));
    let (a, b) = vote((Ok(10), Ok(15)), (u(), u()));
    assert!(is_d(a) && is_u(b));
}

fn open_rank(g: Graph, s: Sockets, c: Sockets) -> Engine {
    let w: Vec<_> = weights(&g, &mut Noise(7))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let (r, cfg) = (Recipe::default(), Settings::default());
    let p = Place::new(Cluster::two("a", "b"), Parts::even(2));
    let mut e = Engine::open_ranked(g, 16, (&r, &cfg), p, Box::new(s), Box::new(c)).unwrap();
    e.load(&w).unwrap();
    e
}

#[test]
fn ranked_taps_plans() {
    let mut cfg = mla::Config::deepseek_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 16);
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    let g = mla::stepper::<mla::Moe>(&cfg);
    let r = |i| Row {
        slot: 0,
        token: i + 1,
        position: i,
    };
    let (rows, [s0, s1], [c0, c1]) = (vec![r(0), r(1), r(2), r(3)], socks(), socks());
    let (g1, r1) = (g.clone(), rows.clone());
    let t = std::thread::spawn(move || {
        let mut e = open_rank(g1, s1, c1);
        let mut sc = Scoped::default();
        (sc.at, sc.barred) = ("tail".into(), vec!["argmax".into()]);
        let mut rec = Recipe::default();
        rec.scoped.push(sc);
        (e.device, e.plans) = (e.device.clone().with(&rec), Cache::default());
        let both = Wants::roles(&e.graph, e.full, &[Role::Tokens, Role::Taps]);
        assert!(e.steps(&r1, &[3], both).is_err());
        let b = e.step_taps_only(&r1).unwrap();
        e.fill_local(&r1).unwrap();
        let out = b.into_host(e.runner.as_ref(), e.taps.unwrap()).unwrap();
        let mut bad = Recipe::default();
        (bad.favor, bad.require_favored) = (Some("x".into()), true);
        (e.device, e.plans) = (e.device.clone().with(&bad), Cache::default());
        (out, e.step_taps_only(&r1).err())
    });
    let mut e0 = open_rank(g, s0, c0);
    let b0 = e0.step_taps_only(&rows).unwrap();
    e0.fill_local(&rows).unwrap();
    let out0 = b0.into_host(e0.runner.as_ref(), e0.taps.unwrap()).unwrap();
    let (err0, (out1, err1)) = (e0.step_taps_only(&rows).err(), t.join().unwrap());
    assert!(out0 == out1 && matches!(err0, Some(Error::Run(Re::OutputsDisagree))));
    assert!(matches!(err1, Some(Error::Lower(Le::FavoredUnused(_)))));
}

#[test]
fn cached_prefill_plans() {
    let mut cfg = mla::Config::deepseek_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 1024);
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    let g = mla::stepper::<mla::Moe>(&cfg);
    let w: Vec<_> = weights(&g, &mut Noise(11))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let mut e = Engine::open(g, 1024, &Recipe::default(), &Settings::default()).unwrap();
    e.load(&w).unwrap();
    e.warm(4, true).unwrap();
    let warmed = e.plans.len();
    let span = |base: u32| -> Vec<Row> {
        (0..4)
            .map(|i| Row {
                slot: 0,
                token: i + 1,
                position: base + i,
            })
            .collect()
    };
    // Warmed Context=256 reuses Taps for fill and taps.
    e.fill_local(&span(0)).unwrap();
    let _ = e.step_taps_only(&span(4)).unwrap();
    assert_eq!(e.plans.len(), warmed);
    // Next Context=512 bucket lowers one plan, not two.
    e.fill_local(&span(256)).unwrap();
    let _ = e.step_taps_only(&span(260)).unwrap();
    assert_eq!(e.plans.len(), warmed + 1);
}

#[test]
fn warm_stateful_verify() {
    use tessera_models::qwen4_exp::{self, Moe};
    let mut cfg = qwen4_exp::Config::tiny();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (10, 64);
    cfg.stack.taps = vec![1];
    let g = qwen4_exp::stepper::<Moe>(&cfg);
    let w: Vec<_> = weights(&g, &mut Noise(17))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let mut e = Engine::open(g, 64, &Recipe::default(), &Settings::default()).unwrap();
    e.load(&w).unwrap();
    e.set_ple(crate::PleStore::open(crate::testing::ple_table().1).unwrap());
    e.warm(9, false).unwrap();
    e.warm(16, false).unwrap();
    let warmed = e.plans.len();
    let row = |s: u32, i: u32| Row {
        slot: i % s,
        token: i + 1,
        position: i / s,
    };
    let batch = |s, n| -> Vec<Row> { (0..n).map(|i| row(s, i)).collect() };
    e.step_taps(&batch(10, 16)).unwrap();
    for (s, n) in [(10, 16), (1, 9), (2, 16), (4, 16), (8, 16)] {
        let rows = batch(s, n);
        e.step_verify_local(&rows, false).unwrap();
        e.step_verify_local(&rows, true).unwrap();
    }
    assert_eq!(e.plans.len(), warmed);
    let hid = vec![0.1f32; cfg.stack.hidden as usize];
    e.pick_hidden_ext(None, Some(&hid), 1, None, false).unwrap();
    let ptr1 = e.kept_plan.as_ref().unwrap().steps.as_ptr();
    e.ensure_kept_plan().unwrap();
    e.pick_hidden_ext(None, Some(&hid), 1, None, false).unwrap();
    assert_eq!(e.kept_plan.as_ref().unwrap().steps.as_ptr(), ptr1);
    e.ensure_kept_plan().unwrap();
    e.kept_plan.as_mut().unwrap().weights.clear();
    e.pick_hidden_ext(None, Some(&hid), 1, None, false).unwrap();
    assert!(!e.kept_plan.as_ref().unwrap().weights.is_empty());
    e.kept_plan.as_mut().unwrap().id = 0;
    e.ensure_kept_plan().unwrap();
    let ptr0 = e.kept_plan.as_ref().unwrap().steps.as_ptr();
    e.pick_hidden_ext(None, Some(&hid), 1, None, false).unwrap();
    assert_ne!(e.kept_plan.as_ref().unwrap().steps.as_ptr(), ptr0);
}

struct PrivateBuf(Vec<u8>, bool);

impl tessera_mem::Backing for PrivateBuf {
    fn bytes(&self) -> usize {
        self.0.len()
    }
    fn mapped(&self) -> Option<&[u8]> {
        self.1.then_some(&self.0)
    }
    fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        self.1.then_some(&mut self.0)
    }
    fn queue_safe(&self) -> bool {
        true
    }
    fn upload(&mut self, at: usize, bytes: &[u8]) -> Result<(), tessera_mem::Error> {
        self.0[at..at + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn download(&self, at: usize, out: &mut [u8]) -> Result<(), tessera_mem::Error> {
        out.copy_from_slice(&self.0[at..at + out.len()]);
        Ok(())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn commit_queue_mapped_tables() {
    use tessera_lower::kernels::Map;
    use tessera_lower::{KernelRef, Plan, Slot, Step};
    use tessera_mem::Buffer;
    use tessera_run::held::{Held, Holds};

    let s = |b| Slot::floats(b, 4);
    let tbl = s(3);
    let mut step = Step {
        kernel: KernelRef::new(Map::plain(Vec::new())),
        rule: "group_pool",
        site: None,
        reads: vec![s(0)],
        write: s(1),
        also: vec![s(2)],
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: Some(tbl),
        index_table: None,
    };
    let plan = Plan {
        buffers: vec![16, 16, 16, 32],
        zones: vec![0; 4],
        table: Some(tbl),
        steps: vec![step.clone()],
        ..Plan::default()
    };
    let bind = |f: fn(u32, usize, Holds) -> Buffer| {
        let mut h = Held::default();
        h.bind(&plan, |z, n, k| Ok(f(z, n, k))).unwrap();
        h
    };
    let priv_h = bind(|z, n, _| Buffer::new(z, PrivateBuf(vec![0; n], false)));
    assert!(can_queue_commit(&plan.steps, &priv_h));
    // Fenced host-mapped control buffers (unified memory) remain queueable.
    let fenced_h = bind(|z, n, k| Buffer::new(z, PrivateBuf(vec![0; n], k == Holds::Control)));
    assert!(fenced_h.get(tbl).backing().mapped().is_some());
    assert!(can_queue_commit(&plan.steps, &fenced_h));
    // Unfenced host-mapped page table or index_table vetoes async queue.
    let host_h = bind(|z, n, k| match k {
        Holds::Control => Buffer::host(z, n),
        _ => Buffer::new(z, PrivateBuf(vec![0; n], false)),
    });
    assert!(!can_queue_commit(&plan.steps, &host_h));
    (step.table, step.index_table) = (None, Some(tbl));
    assert!(!can_queue_commit(&[step], &host_h));
}

#[test]
fn budget_refuses_plan() {
    let g = || {
        tessera_models::decoder::stepper::<tessera_trace::Norm, tessera_models::shared::Swiglu>(
            &tessera_models::decoder::Config::toy(1, 16),
        )
    };
    let open = |memory| {
        let settings = Settings {
            memory,
            ..tessera_run::testing::host()
        };
        Engine::open(g(), 16, &Recipe::default(), &settings)
    };
    let refused = open(crate::Memory::Bytes(1024));
    assert!(matches!(
        refused,
        Err(crate::Error::Run(tessera_run::Error::OverBudget { .. }))
    ));
    assert!(open(crate::Memory::Off).is_ok());
}

#[test]
fn unfilled_port_refuses() {
    let mut g = tessera_models::decoder::stepper::<
        tessera_trace::Norm,
        tessera_models::shared::Swiglu,
    >(&tessera_models::decoder::Config::toy(1, 16));
    g.entries[0].inputs[2].role = Role::Keys;
    let refused = Engine::open(g, 16, &Recipe::default(), &tessera_run::testing::host());
    assert!(matches!(
        refused,
        Err(crate::Error::Port {
            entry: 0,
            role: Role::Keys
        })
    ));
}

/// `Engine::lowering_report` lowers and sets the row label. A probe agrees.
#[test]
fn engine_lowering_report() {
    let g = tessera_models::decoder::stepper::<tessera_trace::Norm, tessera_models::shared::Swiglu>(
        &tessera_models::decoder::Config::toy(1, 16),
    );
    let settings = Settings {
        backend: crate::Pick::Cpu,
        ..Settings::default()
    };
    let mut engine = Engine::open(g, 16, &Recipe::default(), &settings).unwrap();
    let r = engine.lowering_report(1).unwrap();
    assert_eq!(r.label, "rows=1");
    assert!(r.total_ops > 0);
    let probe = engine.probe();
    let lowered = probe
        .explain(&Recipe::default(), crate::Launch::Decode(1))
        .unwrap();
    assert_eq!(
        (lowered.report.label, lowered.report.total_ops),
        (r.label, r.total_ops)
    );
    assert!(!lowered.plan.steps.is_empty());
}

/// MLA with bf16/fp8 KV shrinks buffers and matches f32.
#[test]
fn mla_narrow_kept() {
    use crate::testing::{open_engine, row, step_feeds as feeds};
    use tessera_graph::DimName::{Context, Rows, Seqs};
    use tessera_interp::{Store, run_kept};
    use tessera_lower::form::{BF16_FORM, FP8_FORM};
    use tessera_lower::{Device, Pins, kept, lower};
    use tessera_run_device::testing::runs;
    use tessera_testkit::cosine_f32;
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.taps = vec![1];
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let w = weights(&g, &mut Noise(53));
    let launches = [
        vec![row(1, 5, 0), row(1, 7, 1), row(0, 9, 0), row(0, 3, 1)],
        vec![row(0, 4, 2), row(1, 3, 2)],
        vec![row(1, 8, 3), row(0, 2, 3)],
    ];
    let sizes = [(Seqs, 4), (Rows, 4), (Context, 16)];
    let kept_bytes = |plan: &tessera_lower::Plan| -> usize {
        plan.kept
            .iter()
            .map(|(_, s)| plan.buffers[s.buffer as usize])
            .sum()
    };
    let f32_plan = lower(&g, 0, &sizes, &Device::default()).unwrap();
    let base_bytes = kept_bytes(&f32_plan);
    let mut store = Store::default();
    let want: Vec<Vec<f32>> = launches
        .iter()
        .map(|rows| {
            let out = run_kept(&g, &w, &mut store, 0, &feeds(rows)).unwrap();
            out[1].floats().unwrap().to_vec()
        })
        .collect();
    let layouts: [&'static dyn kept::Layout; 2] = [kept::DENSE, &kept::PAGED16];
    for (form, factor, min_cos) in [(BF16_FORM, 2usize, 0.999f32), (FP8_FORM, 4, 0.95)] {
        let pins = Pins::default().kept(form);
        for &layout in &layouts {
            let mut dev = Device::default().pinned(pins.clone());
            dev.kept = layout;
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            let narrow = ["listed_attend", "mla_metal"];
            assert!(names.iter().any(|n| narrow.contains(n)), "{names:?}");
            assert!(!names.contains(&"widen"), "{names:?}");
            assert_eq!(kept_bytes(&plan) * factor, base_bytes);
            let recipe = Recipe {
                pins: pins.clone(),
                kept: layout,
                ..Recipe::default()
            };
            for settings in runs() {
                let mut engine = open_engine(&g, &w, 16, &recipe, &settings);
                for (step_idx, (rows, ref_logits)) in launches.iter().zip(&want).enumerate() {
                    let (logits, _) = engine.step_logits(rows).unwrap();
                    let cos = cosine_f32(&logits, ref_logits);
                    assert!(
                        cos > min_cos,
                        "{} {layout:?} step {step_idx} on {:?}: cos {cos}",
                        form.name(),
                        settings.backend
                    );
                }
            }
        }
    }
}
